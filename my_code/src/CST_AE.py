
import math
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_eps = 1e-8

#print("cst")

# -----------------------------
# CST utilities
# -----------------------------

def _bernstein_basis(n: int, x: torch.Tensor) -> torch.Tensor:
    """
    Bernstein basis B_i^n(x) for i=0..n at points x.

    Args:
        n: degree
        x: [B, P] values in [0,1]

    Returns:
        basis: [B, n+1, P]
    """
    x = x.clamp(0.0, 1.0)
    B, P = x.shape
    i = torch.arange(0, n + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)  # [1,K,1]
    lg = (
        torch.lgamma(torch.tensor(float(n + 1), device=x.device, dtype=x.dtype))
        - torch.lgamma(i + 1.0)
        - torch.lgamma(torch.tensor(float(n), device=x.device, dtype=x.dtype) - i + 1.0)
    )  # [1,K,1]
    binom = torch.exp(lg)  # [1,K,1]
    return binom * (x.unsqueeze(1) ** i) * ((1.0 - x.unsqueeze(1)) ** (n - i))  # [B,K,P]


def cst_y(
    x: torch.Tensor,
    A: torch.Tensor,
    N1: float = 0.5,
    N2: float = 1.0,
    delta_te: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    CST curve: y(x) = C(x) * S(x) + x * delta_te
    """
    x = x.clamp(0.0, 1.0)
    C = (x ** N1) * ((1.0 - x) ** N2)  # [B,P]
    K = A.shape[1]
    basis = _bernstein_basis(K - 1, x)  # [B,K,P]
    S = (A.unsqueeze(-1) * basis).sum(dim=1)  # [B,P]
    y = C * S
    if delta_te is not None:
        if delta_te.ndim == 1:
            delta_te = delta_te.unsqueeze(-1)
        y = y + x * delta_te
    return y


def stitch_loop_from_surfaces(xg: torch.Tensor, yu: torch.Tensor, yl: torch.Tensor) -> torch.Tensor:
    """
    Build a loop polyline TE->upper->LE->lower->TE.
    """
    # upper in loop direction TE->LE: reverse
    xu_loop = torch.flip(xg, dims=[1])
    yu_loop = torch.flip(yu, dims=[1])

    # lower in loop direction LE->TE: keep (drop LE to avoid duplicate)
    xl_loop = xg[:, 1:]
    yl_loop = yl[:, 1:]

    x = torch.cat([xu_loop, xl_loop], dim=1)
    y = torch.cat([yu_loop, yl_loop], dim=1)
    return torch.stack([x, y], dim=1)


def resample_loop_index(dp: torch.Tensor, P_out: int) -> torch.Tensor:
    """
    Linear resampling along the index parameter.
    dp: [B,2,P]
    """

    print("Warning: resample_loop_index is a simple linear resampling along the index, not arc-length. For better quality, consider implementing arc-length resampling.")
    
    B, D, P = dp.shape
    t_in = torch.linspace(0, 1, P, device=dp.device, dtype=dp.dtype)
    t_out = torch.linspace(0, 1, P_out, device=dp.device, dtype=dp.dtype)

    idx = torch.searchsorted(t_in, t_out).clamp(1, P - 1)  # [P_out]
    idx0 = idx - 1
    idx1 = idx
    t0 = t_in[idx0]
    t1 = t_in[idx1]
    w = (t_out - t0) / (t1 - t0 + _eps)  # [P_out]

    out = torch.empty((B, D, P_out), device=dp.device, dtype=dp.dtype)
    for d in range(D):
        y0 = dp[:, d, idx0]  # [B,P_out]
        y1 = dp[:, d, idx1]
        out[:, d, :] = (1.0 - w) * y0 + w * y1
    return out


# -----------------------------
# CST Autoencoder (Option 1: many coeffs -> compress to 3)
# -----------------------------

class CSTAutoencoder(nn.Module):
    """
    CST-based Airfoil Autoencoder with optional 3D bottleneck for DDM compatibility.

    Option 1 (recommended):
      - choose n_coeff > 1 (e.g. 8) for expressive CST
      - set compress_latent=True to map z_full -> z3
      - UNet sees only 3 geometry channels (latent_channels=4 incl. AoA)

    Shapes:
      x: [B,2,P]
      z_full: [B, z_full_dim] where z_full_dim = 2*n_coeff (+1 if learn_te_thickness)
      z3: [B,3] (geometry latent for diffusion)

    Notes:
      - encode() returns z3 if compress_latent=True, else returns z_full.
      - decode_z() accepts either z3 (if compress_latent=True) or z_full.
      - decode_z() is tolerant to extra kwargs for compatibility with existing code.
    """

    def __init__(
        self,
        n_coeff: int = 8,
        n_data_points: int = 192,
        hidden: Tuple[int, ...] = (256, 128),
        activation: nn.Module = nn.GELU(),
        N1: float = 0.5,
        N2: float = 1.0,
        learn_te_thickness: bool = True,
        compress_latent: bool = True,
        bottleneck_dim: int = 3,
        bottleneck_hidden: int = 32,
    ):
        super().__init__()
        self.n_coeff = int(n_coeff)
        self.n_data_points = int(n_data_points)
        self.N1 = float(N1)
        self.N2 = float(N2)
        self.learn_te_thickness = bool(learn_te_thickness)

        self.compress_latent = bool(compress_latent)
        self.bottleneck_dim = int(bottleneck_dim)

        in_dim = 2 * self.n_data_points
        self.z_full_dim = 2 * self.n_coeff + (1 if self.learn_te_thickness else 0)

        # Encoder to z_full
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, int(h)), activation]
            prev = int(h)
        layers += [nn.Linear(prev, self.z_full_dim)]
        self.encoder = nn.Sequential(*layers)

        # Optional bottleneck z_full -> z3 and z3 -> z_full
        if self.compress_latent:
            self.compress = nn.Sequential(
                nn.Linear(self.z_full_dim, int(bottleneck_hidden)),
                nn.GELU(),
                nn.Linear(int(bottleneck_hidden), self.bottleneck_dim),
            )
            self.expand = nn.Sequential(
                nn.Linear(self.bottleneck_dim, int(bottleneck_hidden)),
                nn.GELU(),
                nn.Linear(int(bottleneck_hidden), self.z_full_dim),
            )
        else:
            self.compress = None
            self.expand = None

        # Cosine-spaced x grid for CST surfaces
        self.P_surf = self.n_data_points // 2 + 1
        x = 0.5 * (1.0 - torch.cos(torch.linspace(0, math.pi, self.P_surf)))
        self.register_buffer("x_surf", x.unsqueeze(0), persistent=False)  # [1,P_surf]

    # ---------- encoding ----------
    def encode_full(self, x: torch.Tensor) -> torch.Tensor:
        """Returns z_full always."""
        B, D, P = x.shape
        assert D == 2, "Expected [B,2,P]"
        assert P == self.n_data_points, f"Expected P={self.n_data_points}, got {P}"
        return self.encoder(x.flatten(start_dim=1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns:
          - z3 if compress_latent=True
          - z_full otherwise
        """
        z_full = self.encode_full(x)
        if self.compress_latent:
            return self.compress(z_full)
        return z_full

    def encode_ddm(self, x: torch.Tensor) -> torch.Tensor:
        """Explicit helper: always returns 3D geometry latent (for DDM)."""
        if not self.compress_latent:
            raise RuntimeError("encode_ddm requires compress_latent=True")
        z3 = self.encode(x)
        assert z3.shape[1] == self.bottleneck_dim, f"Expected z3 dim {self.bottleneck_dim}, got {z3.shape}"
        return z3

    # ---------- decoding ----------
    def decode_z_full(self, z_full: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode from z_full (CST coefficients)."""
        B = z_full.shape[0]
        K = self.n_coeff
        expected = self.z_full_dim
        assert z_full.shape[1] == expected, f"Expected z_full dim {expected}, got {z_full.shape[1]}"

        Au = z_full[:, :K]
        Al = z_full[:, K:2*K]
        delta_te = z_full[:, 2*K:] if self.learn_te_thickness else None

        xg = self.x_surf.repeat(B, 1)  # [B,P_surf]
        yu = cst_y(xg, Au, N1=self.N1, N2=self.N2, delta_te=delta_te)
        yl = -cst_y(xg, Al, N1=self.N1, N2=self.N2, delta_te=delta_te)

        dp = stitch_loop_from_surfaces(xg, yu, yl)  # [B,2,2*P_surf-1]
        if dp.shape[2] != self.n_data_points:
            dp = resample_loop_index(dp, self.n_data_points)

        coeffs = torch.stack([Au, Al], dim=1)  # [B,2,K]
        if delta_te is None:
            delta_te_out = torch.empty((B, 0), device=z_full.device, dtype=z_full.dtype)
        else:
            delta_te_out = delta_te
        return dp, coeffs, delta_te_out

    def decode_z(self, z: torch.Tensor, *args, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Decode from z.
        Accepts either:
          - z3 (if compress_latent=True): will expand -> z_full -> decode
          - z_full: decode directly

        Extra args/kwargs are accepted for compatibility with existing codepaths.
        """
        if self.compress_latent and z.shape[1] == self.bottleneck_dim:
            z_full = self.expand(z)
            return self.decode_z_full(z_full)
        return self.decode_z_full(z)

    # ---------- forward ----------
    def forward(self, x: torch.Tensor):
        """
        Returns tuple similar to BezierAE:
          dp, pv, intvls, cp, w
        """
        z = self.encode(x)
        dp, coeffs, delta_te = self.decode_z(z)
        pv = self.x_surf.repeat(x.shape[0], 1).unsqueeze(1)  # [B,1,P_surf]
        intvls = torch.empty((x.shape[0], 0), device=x.device, dtype=x.dtype)
        cp = coeffs
        w = delta_te
        return dp, pv, intvls, cp, w

    # ---------- pretraining ----------
    @staticmethod
    def train_model(
        model: "CSTAutoencoder",
        train_np,
        val_np=None,
        epochs: int = 80,
        batch_size: int = 64,
        lr: float = 1e-3,
        reg_fac: float = 0.0,
        device: str = "cpu",
        grad_clip: float = 1.0,
        verbose_every: int = 10,
        snapshot_epochs=None,
    ):
        """
        Pretrain AE end-to-end (including bottleneck if enabled).
        Loss = recon MSE + reg_fac * L2(coeffs) (optional)
        """
        import numpy as np
        from torch.utils.data import DataLoader, TensorDataset

        model = model.to(device)
        x_train = torch.from_numpy(np.asarray(train_np)).float()
        train_loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True, drop_last=False)

        if val_np is not None:
            x_val = torch.from_numpy(np.asarray(val_np)).float()
            val_loader = DataLoader(TensorDataset(x_val), batch_size=batch_size, shuffle=False, drop_last=False)
        else:
            val_loader = None

        opt = torch.optim.Adam(model.parameters(), lr=lr)
        hist_train, hist_val = [], []

        best_val = float("inf")
        best_state = None

        snapshots = {}
        for ep in range(1, epochs + 1):
            model.train()
            tr = 0.0
            for (xb,) in train_loader:
                xb = xb.to(device)
                dp, _, _, cp, _ = model(xb)
                recon = F.mse_loss(dp, xb)
                reg = (cp ** 2).mean() if reg_fac and reg_fac > 0 else torch.tensor(0.0, device=device)
                loss = recon + reg_fac * reg

                opt.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                tr += float(recon.detach().cpu().item())
            tr /= max(1, len(train_loader))
            hist_train.append(tr)

            if val_loader is not None:
                model.eval()
                va = 0.0
                with torch.no_grad():
                    for (xb,) in val_loader:
                        xb = xb.to(device)
                        dp, _, _, _, _ = model(xb)
                        va += float(F.mse_loss(dp, xb).detach().cpu().item())
                va /= max(1, len(val_loader))
                hist_val.append(va)

                if va < best_val:
                    best_val = va
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if verbose_every and (ep == 1 or ep % verbose_every == 0):
                if val_loader is None:
                    print(f"Epoch {ep:4d} | train {tr:.6e}")
                else:
                    print(f"Epoch {ep:4d} | train {tr:.6e} | val {hist_val[-1]:.6e}")
            if snapshot_epochs and ep in snapshot_epochs:
                snapshots[ep] = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        return model, {"train": hist_train, "val": hist_val}, snapshots


def loss_reg_fn_cst(y: torch.Tensor, x: torch.Tensor, coeffs: torch.Tensor, reg_fac: float = 1e-3) -> torch.Tensor:
    """MSE + L2(coeffs)."""
    return F.mse_loss(y, x) + reg_fac * (coeffs ** 2).mean()


__all__ = ["CSTAutoencoder", "loss_reg_fn_cst", "cst_y"]

