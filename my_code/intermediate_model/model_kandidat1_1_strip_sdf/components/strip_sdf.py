
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class StripSpec:
    n_strips: int = 128
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = -0.20
    y_max: float = 0.20
    clamp: float | None = None


def split_upper_lower(points_xy: np.ndarray, x_min=0.0, x_max=1.0, tol=1e-4):
    if points_xy is None:
        return None
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] != 2 or pts.shape[1] < 20:
        return None

    x = pts[0]
    y = pts[1]
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None

    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]

    x_unique, y_upper, y_lower = [], [], []
    i, n = 0, len(x)
    while i < n:
        j = i + 1
        while j < n and abs(x[j] - x[i]) < tol:
            j += 1
        xs = x[i:j]
        ys = y[i:j]
        x_unique.append(xs.mean())
        y_upper.append(np.max(ys))
        y_lower.append(np.min(ys))
        i = j

    x_unique = np.asarray(x_unique, dtype=np.float32)
    y_upper = np.asarray(y_upper, dtype=np.float32)
    y_lower = np.asarray(y_lower, dtype=np.float32)

    mask = (x_unique >= x_min) & (x_unique <= x_max)
    x_unique = x_unique[mask]
    y_upper = y_upper[mask]
    y_lower = y_lower[mask]

    if len(x_unique) < 20:
        return None
    return x_unique, y_upper, y_lower


def airfoil_to_strip(airfoil_xy: np.ndarray, spec: StripSpec = StripSpec()) -> np.ndarray:
    split = split_upper_lower(airfoil_xy, x_min=spec.x_min, x_max=spec.x_max)
    if split is None:
        raise ValueError("Could not split airfoil into upper/lower surfaces.")
    x, yu, yl = split
    x_query = np.linspace(spec.x_min, spec.x_max, spec.n_strips, dtype=np.float32)
    yu_i = np.interp(x_query, x, yu).astype(np.float32)
    yl_i = np.interp(x_query, x, yl).astype(np.float32)
    strip = np.stack([yu_i, yl_i], axis=0).astype(np.float32)
    if spec.clamp is not None:
        strip = np.clip(strip, spec.y_min, spec.y_max)
    return strip


def batch_airfoils_to_strip(airfoils: np.ndarray, spec: StripSpec = StripSpec(), verbose: bool = False) -> np.ndarray:
    airfoils = np.asarray(airfoils, dtype=np.float32)
    if airfoils.ndim != 3 or airfoils.shape[1] != 2:
        raise ValueError(f"Expected airfoils with shape [N,2,P], got {airfoils.shape}")
    out = np.empty((airfoils.shape[0], 2, spec.n_strips), dtype=np.float32)
    for i in range(airfoils.shape[0]):
        out[i] = airfoil_to_strip(airfoils[i], spec)
        if verbose and (i == 0 or (i + 1) % 1000 == 0):
            print(f"strip: {i+1}/{airfoils.shape[0]}")
    return out


def strip_to_airfoil_points_xy(strip: np.ndarray, spec: StripSpec) -> np.ndarray | None:
    strip = np.asarray(strip, dtype=np.float32)
    if strip.ndim == 3:
        strip = strip[0]
    if strip.shape[0] != 2:
        return None
    yu = strip[0]
    yl = strip[1]
    if len(yu) < 4 or not np.all(np.isfinite(yu)) or not np.all(np.isfinite(yl)):
        return None
    x = np.linspace(spec.x_min, spec.x_max, strip.shape[1], dtype=np.float32)
    upper = np.vstack([x[::-1], yu[::-1]])
    lower = np.vstack([x[1:], yl[1:]])
    return np.concatenate([upper, lower], axis=1).astype(np.float32)


def strip_validity_rate(strip_batch: torch.Tensor):
    yu = strip_batch[:, 0]
    yl = strip_batch[:, 1]
    valid = torch.all(yu >= yl, dim=1)
    return valid.float().mean().item(), valid


def strip_value_stats(strip_np: np.ndarray):
    strip_np = np.asarray(strip_np, dtype=np.float32)
    return {
        "min": float(np.min(strip_np)),
        "max": float(np.max(strip_np)),
        "mean": float(np.mean(strip_np)),
        "mean_thickness": float(np.mean(strip_np[0] - strip_np[1])),
    }


class SpatialStripAutoencoder(nn.Module):
    def __init__(
        self,
        n_strips: int = 128,
        latent_channels: int = 4,
        latent_w: int = 32,
        channels=(32, 64, 96),
    ):
        super().__init__()
        self.n_strips = int(n_strips)
        self.latent_channels = int(latent_channels)
        self.latent_w = int(latent_w)
        if self.n_strips // 4 != self.latent_w:
            raise ValueError(f"Expected latent_w={self.n_strips // 4} for two 2x downsamplings, got {self.latent_w}")
        c1, c2, c3 = channels

        self.enc = nn.Sequential(
            nn.Conv1d(2, c1, 3, padding=1), nn.GELU(),
            nn.Conv1d(c1, c1, 3, padding=1), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c1, c2, 3, padding=1), nn.GELU(),
            nn.Conv1d(c2, c2, 3, padding=1), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c2, c3, 3, padding=1), nn.GELU(),
            nn.Conv1d(c3, latent_channels, 1),
        )
        self.dec = nn.Sequential(
            nn.Conv1d(latent_channels, c3, 3, padding=1), nn.GELU(),
            nn.Conv1d(c3, c3, 3, padding=1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv1d(c3, c2, 3, padding=1), nn.GELU(),
            nn.Conv1d(c2, c2, 3, padding=1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv1d(c2, c1, 3, padding=1), nn.GELU(),
            nn.Conv1d(c1, c1, 3, padding=1), nn.GELU(),
            nn.Conv1d(c1, 2, 3, padding=1),
        )

    def encode_sdf_full(self, strip: torch.Tensor) -> torch.Tensor:
        if strip.ndim != 3 or strip.shape[1] != 2:
            raise ValueError(f"Expected strip [B,2,W], got {tuple(strip.shape)}")
        return self.enc(strip)

    def encode_sdf(self, strip: torch.Tensor) -> torch.Tensor:
        return self.encode_sdf_full(strip)

    def decode_z(self, z: torch.Tensor, **kwargs):
        if z.ndim != 3:
            raise ValueError(f"z must be [B,C,W], got {tuple(z.shape)}")
        out = self.dec(z)
        aux1 = torch.empty((z.shape[0], 0), device=z.device, dtype=z.dtype)
        aux2 = torch.empty((z.shape[0], 0), device=z.device, dtype=z.dtype)
        return out, aux1, aux2

    def forward(self, strip: torch.Tensor):
        z = self.encode_sdf(strip)
        recon, a, b = self.decode_z(z)
        c = torch.empty((strip.shape[0], 0), device=strip.device, dtype=strip.dtype)
        d = torch.empty((strip.shape[0], 0), device=strip.device, dtype=strip.dtype)
        return recon, a, b, c, d

    @staticmethod
    def reconstruction_loss(recon: torch.Tensor, target: torch.Tensor):
        base_loss = F.mse_loss(recon, target)
        thickness_recon = recon[:, 0] - recon[:, 1]
        thickness_target = target[:, 0] - target[:, 1]
        thickness_loss = F.mse_loss(thickness_recon, thickness_target)
        ordering_penalty = torch.relu(recon[:, 1] - recon[:, 0]).mean()
        total = base_loss + 0.25 * thickness_loss + 0.05 * ordering_penalty
        return total, base_loss, thickness_loss

    @staticmethod
    def train_model(
        model: "SpatialStripAutoencoder",
        sdf_train_np: np.ndarray,
        sdf_val_np: Optional[np.ndarray] = None,
        epochs: int = 80,
        batch_size: int = 64,
        lr: float = 1e-3,
        device: str = "cpu",
        grad_clip: float = 1.0,
        verbose_every: int = 10,
    ):
        from torch.utils.data import DataLoader, TensorDataset

        model = model.to(device)
        x_train = torch.from_numpy(np.asarray(sdf_train_np)).float()
        train_loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True, drop_last=False)

        if sdf_val_np is not None:
            x_val = torch.from_numpy(np.asarray(sdf_val_np)).float()
            val_loader = DataLoader(TensorDataset(x_val), batch_size=batch_size, shuffle=False, drop_last=False)
        else:
            val_loader = None

        opt = torch.optim.Adam(model.parameters(), lr=lr)
        history = {"train": [], "val": [], "train_base": [], "val_base": []}
        best_val = float("inf")
        best_state = None

        for ep in range(1, epochs + 1):
            model.train()
            tr = tr_base = 0.0
            n_train = 0
            for (xb,) in train_loader:
                xb = xb.to(device)
                recon, _, _, _, _ = model(xb)
                loss, base_loss, _ = model.reconstruction_loss(recon, xb)
                opt.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                bs = int(xb.shape[0])
                tr += float(loss.detach().cpu().item()) * bs
                tr_base += float(base_loss.detach().cpu().item()) * bs
                n_train += bs
            history["train"].append(tr / max(1, n_train))
            history["train_base"].append(tr_base / max(1, n_train))

            if val_loader is None:
                history["val"].append(float("nan"))
                history["val_base"].append(float("nan"))
                continue

            model.eval()
            va = va_base = 0.0
            n_val = 0
            with torch.no_grad():
                for (xb,) in val_loader:
                    xb = xb.to(device)
                    recon, _, _, _, _ = model(xb)
                    loss, base_loss, _ = model.reconstruction_loss(recon, xb)
                    bs = int(xb.shape[0])
                    va += float(loss.detach().cpu().item()) * bs
                    va_base += float(base_loss.detach().cpu().item()) * bs
                    n_val += bs
            val_mean = va / max(1, n_val)
            history["val"].append(val_mean)
            history["val_base"].append(va_base / max(1, n_val))
            if val_mean < best_val:
                best_val = val_mean
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if ep == 1 or ep % verbose_every == 0 or ep == epochs:
                print(
                    f"Epoch {ep:4d} | train {history['train'][-1]:.6e} | "
                    f"val {history['val'][-1]:.6e} | base {history['val_base'][-1]:.6e}"
                )

        if best_state is not None:
            model.load_state_dict(best_state)
        return model, history, {}
