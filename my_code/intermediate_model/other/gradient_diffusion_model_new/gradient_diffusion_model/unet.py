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
    def __init__(self, z_channels: int, n_points: int, cond_dim: int = 4, alpha_dim: int = 1,
                 base: int = 64, time_dim: int = 64, self_condition: bool = False,
                 use_z_initial_condition: bool = False, use_z_from_initial_condition: bool = False,
                 down_channels=None, middle_channel=None, up_channels=None, embed_c: bool = False,
                 predict_alpha: bool = False):
        super().__init__()
        self.z_channels = z_channels
        self.n_points = n_points
        self.cond_dim = cond_dim
        self.alpha_dim = alpha_dim
        self.time_dim = time_dim
        self.self_condition = bool(self_condition)
        self.use_z_initial_condition = bool(use_z_initial_condition)
        self.use_z_from_initial_condition = bool(use_z_from_initial_condition)
        self.embed_c = bool(embed_c)
        self.predict_alpha = bool(predict_alpha)
        down_channels = list(down_channels) if down_channels is not None else [base, base * 2]
        middle_channel = int(middle_channel if middle_channel is not None else down_channels[-1])
        up_channels = list(up_channels) if up_channels is not None else [down_channels[-1], base]

        scalar_channels = cond_dim + alpha_dim + time_dim
        n_latent_inputs = 3
        if self.self_condition:
            n_latent_inputs += 1
        if self.use_z_initial_condition:
            n_latent_inputs += 1
        if self.use_z_from_initial_condition:
            n_latent_inputs += 1
        latent_channels = n_latent_inputs * z_channels
        in_ch = latent_channels + scalar_channels

        self.time = SinusoidalTimeEmbedding(time_dim)
        self.c_time = nn.Sequential(
            nn.Linear(cond_dim + alpha_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        ) if self.embed_c else None

        self.downs = nn.ModuleList()
        prev_ch = in_ch
        for ch in down_channels:
            self.downs.append(ConvBlock(prev_ch, int(ch)))
            prev_ch = int(ch)
        self.mid = ConvBlock(prev_ch, middle_channel)

        self.ups = nn.ModuleList()
        cur_ch = middle_channel
        skip_channels = list(reversed(down_channels[:-1]))
        for i, out_ch in enumerate(up_channels):
            skip_ch = int(skip_channels[i]) if i < len(skip_channels) else 0
            self.ups.append(ConvBlock(cur_ch + skip_ch, int(out_ch)))
            cur_ch = int(out_ch)
        self.out = nn.Conv1d(cur_ch, z_channels, 1)
        self.alpha_out = nn.Sequential(
            nn.Linear(cur_ch + 1, cur_ch),
            nn.GELU(),
            nn.Linear(cur_ch, 1),
        ) if self.predict_alpha else None
        self.pool = nn.AvgPool1d(2)

    @staticmethod
    def _match_len(x, target_len: int):
        if x.shape[-1] == target_len:
            return x
        if x.shape[-1] > target_len:
            return x[..., :target_len]
        return F.pad(x, (0, target_len - x.shape[-1]))

    def forward(self, delta_t, grad, z_current, c, alpha, t, self_cond=None,
                z_initial=None, z_from_initial=None, alpha_noisy=None):
        b, _, n = delta_t.shape
        t_emb = self.time(t).unsqueeze(-1).repeat(1, 1, n)
        if self.c_time is not None:
            c_alpha_emb = self.c_time(torch.cat([c, alpha], dim=1)).unsqueeze(-1).repeat(1, 1, n)
            t_emb = t_emb + c_alpha_emb
        c_map = c.unsqueeze(-1).repeat(1, 1, n)
        a_map = alpha.unsqueeze(-1).repeat(1, 1, n)
        parts = [delta_t, grad, z_current]
        if self.self_condition:
            if self_cond is None:
                self_cond = torch.zeros_like(delta_t)
            parts.append(self_cond)
        if self.use_z_initial_condition:
            if z_initial is None:
                z_initial = torch.zeros_like(delta_t)
            parts.append(z_initial)
        if self.use_z_from_initial_condition:
            if z_from_initial is None:
                z_from_initial = torch.zeros_like(delta_t)
            parts.append(z_from_initial)
        x = torch.cat([*parts, c_map, a_map, t_emb], dim=1)

        skips = []
        for i, block in enumerate(self.downs):
            x = block(x)
            if i < len(self.downs) - 1:
                skips.append(x)
                x = self.pool(x)
        x = self.mid(x)
        for block in self.ups:
            if skips:
                skip = skips.pop()
                x = F.interpolate(x, size=skip.shape[-1], mode="nearest")
                x = torch.cat([x, skip], dim=1)
            x = block(x)
        delta = self.out(x)
        if self.alpha_out is None:
            return delta
        pooled = F.adaptive_avg_pool1d(x, 1).flatten(1)
        if alpha_noisy is None:
            alpha_noisy = torch.zeros(delta_t.shape[0], 1, dtype=delta_t.dtype, device=delta_t.device)
        return delta, self.alpha_out(torch.cat([pooled, alpha_noisy.view(delta_t.shape[0], 1)], dim=1))
