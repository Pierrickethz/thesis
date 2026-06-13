from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class SimpleGradientUNet1D(nn.Module):
    """Small 1D U-Net.

    Input channels are concatenated as:
    noisy_delta, grad_condition, z_current, plus scalar condition maps.
    Output is (predicted delta noise/x0, predicted next-AoA noise/x0).
    """
    def __init__(self, z_channels: int, n_points: int, cond_dim: int = 4, alpha_dim: int = 1, base: int = 64, time_dim: int = 64):
        super().__init__()
        self.z_channels = z_channels
        self.n_points = n_points
        self.cond_dim = cond_dim
        self.alpha_dim = alpha_dim
        self.time_dim = time_dim

        scalar_channels = cond_dim + alpha_dim + time_dim
        in_ch = 3 * z_channels + scalar_channels

        self.time = SinusoidalTimeEmbedding(time_dim)
        self.down1 = ConvBlock(in_ch, base)
        self.down2 = ConvBlock(base, base * 2)
        self.mid = ConvBlock(base * 2, base * 2)
        # up1 sees the skip concat of mid output (base*2) and s1 (base) -> base*3 channels.
        self.up1 = ConvBlock(base * 3, base)
        self.out = nn.Conv1d(base, z_channels, 1)
        self.alpha_out = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(base, base),
            nn.GELU(),
            nn.Linear(base, alpha_dim),
        )
        self.pool = nn.AvgPool1d(2)

    @staticmethod
    def _match_len(x, target_len: int):
        if x.shape[-1] == target_len:
            return x
        if x.shape[-1] > target_len:
            return x[..., :target_len]
        return F.pad(x, (0, target_len - x.shape[-1]))

    def forward(self, delta_t, grad, z_current, c, alpha, t):
        b, _, n = delta_t.shape
        t_emb = self.time(t).unsqueeze(-1).repeat(1, 1, n)
        c_map = c.unsqueeze(-1).repeat(1, 1, n)
        a_map = alpha.unsqueeze(-1).repeat(1, 1, n)
        x = torch.cat([delta_t, grad, z_current, c_map, a_map, t_emb], dim=1)

        s1 = self.down1(x)
        x = self.pool(s1)
        x = self.down2(x)
        x = self.mid(x)
        x = F.interpolate(x, size=s1.shape[-1], mode="nearest")
        x = torch.cat([x, s1], dim=1)
        x = self.up1(x)
        return self.out(x), self.alpha_out(x)
