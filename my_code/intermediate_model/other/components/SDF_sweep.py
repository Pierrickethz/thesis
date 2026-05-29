from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from components.SDF import *  # noqa: F401,F403


class SpatialSDFAutoencoder(nn.Module):
    """
    Sweep-only copy of the spatial SDF autoencoder that allows different latent
    grid sizes, e.g. 64x64 -> 8x8x8, without touching the original Model A path.
    """

    def __init__(
        self,
        H: int = 64,
        W: int = 64,
        latent_channels: int = 4,
        latent_h: int = 16,
        latent_w: int = 16,
        channels: Tuple[int, int, int] = (16, 32, 64),
    ):
        super().__init__()
        self.H = int(H)
        self.W = int(W)
        self.latent_channels = int(latent_channels)
        self.latent_h = int(latent_h)
        self.latent_w = int(latent_w)

        if self.H % self.latent_h != 0 or self.W % self.latent_w != 0:
            raise ValueError(
                f"Latent size must divide input size exactly: got H={self.H}, W={self.W}, "
                f"latent={self.latent_h}x{self.latent_w}"
            )

        scale_h = self.H // self.latent_h
        scale_w = self.W // self.latent_w
        if scale_h != scale_w:
            raise ValueError(
                f"Only isotropic downsampling is supported: got H scale={scale_h}, W scale={scale_w}"
            )
        if scale_h < 1 or (scale_h & (scale_h - 1)) != 0:
            raise ValueError(
                f"Downsampling factor must be a power of two: got H={self.H}, latent_h={self.latent_h}"
            )

        self.num_downsamples = int(round(math.log2(scale_h))) if scale_h > 0 else 0
        if self.num_downsamples < 1 or self.num_downsamples > 3:
            raise ValueError(
                f"Supported latent scales for sweep copy are 2x, 4x, or 8x downsampling; "
                f"got H={self.H}, W={self.W}, latent={self.latent_h}x{self.latent_w}"
            )

        c1, c2, c3 = channels
        channel_list = [c1, c2, c3]

        enc_layers = []
        in_ch = 1
        for stage_idx in range(self.num_downsamples):
            out_ch = channel_list[stage_idx]
            enc_layers.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.MaxPool2d(2),
                ]
            )
            in_ch = out_ch
        enc_layers.extend(
            [
                nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(in_ch, self.latent_channels, kernel_size=1),
            ]
        )
        self.enc = nn.Sequential(*enc_layers)

        dec_layers = []
        in_ch = self.latent_channels
        current_ch = channel_list[self.num_downsamples - 1]
        dec_layers.extend(
            [
                nn.Conv2d(in_ch, current_ch, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(current_ch, current_ch, kernel_size=3, padding=1),
                nn.GELU(),
            ]
        )
        for stage_idx in reversed(range(self.num_downsamples)):
            out_ch = channel_list[stage_idx - 1] if stage_idx > 0 else c1
            dec_layers.extend(
                [
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(current_ch, out_ch, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                    nn.GELU(),
                ]
            )
            current_ch = out_ch
        dec_layers.append(nn.Conv2d(current_ch, 1, kernel_size=3, padding=1))
        self.dec = nn.Sequential(*dec_layers)

    def encode_sdf_full(self, sdf: torch.Tensor) -> torch.Tensor:
        if sdf.ndim != 4 or sdf.shape[1] != 1:
            raise ValueError(f"Expected sdf with shape [B,1,H,W], got {tuple(sdf.shape)}")
        z = self.enc(sdf)
        if z.shape[-2:] != (self.latent_h, self.latent_w):
            raise ValueError(
                f"Encoder produced latent {tuple(z.shape[-2:])}, expected {(self.latent_h, self.latent_w)}"
            )
        return z

    def encode_sdf(self, sdf: torch.Tensor) -> torch.Tensor:
        return self.encode_sdf_full(sdf)

    def decode_z(self, z: torch.Tensor, **kwargs):
        if z.ndim != 4:
            raise ValueError(f"z must be [B,C,H,W], got {tuple(z.shape)}")
        out = self.dec(z)
        pv = torch.empty((z.shape[0], 0), device=z.device, dtype=z.dtype)
        intvls = torch.empty((z.shape[0], 0), device=z.device, dtype=z.dtype)
        return out, pv, intvls

    def forward(self, sdf: torch.Tensor):
        z = self.encode_sdf(sdf)
        recon, pv, intvls = self.decode_z(z)
        cp = torch.empty((sdf.shape[0], 0), device=sdf.device, dtype=sdf.dtype)
        w = torch.empty((sdf.shape[0], 0), device=sdf.device, dtype=sdf.dtype)
        return recon, pv, intvls, cp, w

    @staticmethod
    def reconstruction_loss(
        recon: torch.Tensor,
        target: torch.Tensor,
        near_zero_threshold: float = 0.015,
        near_zero_weight: float = 0.0,
    ):
        base_loss = F.mse_loss(recon, target)
        near_zero_mask = (target.abs() <= near_zero_threshold).float()
        if near_zero_mask.sum() > 0:
            near_zero_loss = ((recon - target) ** 2 * near_zero_mask).sum() / near_zero_mask.sum()
        else:
            near_zero_loss = torch.zeros((), device=target.device, dtype=target.dtype)
        total_loss = base_loss + near_zero_weight * near_zero_loss
        return total_loss, base_loss, near_zero_loss

    @staticmethod
    def train_model(
        model: "SpatialSDFAutoencoder",
        sdf_train_np: np.ndarray,
        sdf_val_np: np.ndarray | None = None,
        epochs: int = 80,
        batch_size: int = 64,
        lr: float = 1e-3,
        device: str = "cpu",
        grad_clip: float = 1.0,
        verbose_every: int = 10,
        near_zero_threshold: float = 0.015,
        near_zero_weight: float = 0.0,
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
        history = {
            "train": [],
            "val": [],
            "train_base": [],
            "train_near_zero": [],
            "val_base": [],
            "val_near_zero": [],
        }
        best_val = float("inf")
        best_state = None

        for ep in range(1, epochs + 1):
            model.train()
            tr = 0.0
            tr_base = 0.0
            tr_near = 0.0
            n_train = 0

            for (xb,) in train_loader:
                xb = xb.to(device)
                recon, _, _, _, _ = model(xb)
                loss, base_loss, near_zero_loss = model.reconstruction_loss(
                    recon,
                    xb,
                    near_zero_threshold=near_zero_threshold,
                    near_zero_weight=near_zero_weight,
                )
                opt.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

                bs = int(xb.shape[0])
                tr += float(loss.detach().cpu().item()) * bs
                tr_base += float(base_loss.detach().cpu().item()) * bs
                tr_near += float(near_zero_loss.detach().cpu().item()) * bs
                n_train += bs

            history["train"].append(tr / max(1, n_train))
            history["train_base"].append(tr_base / max(1, n_train))
            history["train_near_zero"].append(tr_near / max(1, n_train))

            if val_loader is None:
                history["val"].append(float("nan"))
                history["val_base"].append(float("nan"))
                history["val_near_zero"].append(float("nan"))
                continue

            model.eval()
            va = 0.0
            va_base = 0.0
            va_near = 0.0
            n_val = 0
            with torch.no_grad():
                for (xb,) in val_loader:
                    xb = xb.to(device)
                    recon, _, _, _, _ = model(xb)
                    loss, base_loss, near_zero_loss = model.reconstruction_loss(
                        recon,
                        xb,
                        near_zero_threshold=near_zero_threshold,
                        near_zero_weight=near_zero_weight,
                    )
                    bs = int(xb.shape[0])
                    va += float(loss.detach().cpu().item()) * bs
                    va_base += float(base_loss.detach().cpu().item()) * bs
                    va_near += float(near_zero_loss.detach().cpu().item()) * bs
                    n_val += bs

            val_mean = va / max(1, n_val)
            history["val"].append(val_mean)
            history["val_base"].append(va_base / max(1, n_val))
            history["val_near_zero"].append(va_near / max(1, n_val))

            if val_mean < best_val:
                best_val = val_mean
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if ep == 1 or ep % verbose_every == 0 or ep == epochs:
                print(
                    f"Epoch {ep:4d} | train {history['train'][-1]:.6e} | "
                    f"val {history['val'][-1]:.6e} | base {history['val_base'][-1]:.6e} | "
                    f"near0 {history['val_near_zero'][-1]:.6e}"
                )

        if best_state is not None:
            model.load_state_dict(best_state)

        return model, history, {}


__all__ = [name for name in globals().keys() if not name.startswith("_")]
