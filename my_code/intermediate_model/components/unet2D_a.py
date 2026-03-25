import math

import torch
import torch.nn.functional as F
from torch import nn


def time_embed(t, dim, device=None):
    if device is None:
        device = t.device

    half_dim = dim // 2
    emb_scale = math.log(10000) / max(half_dim - 1, 1)
    emb_freq = torch.exp(torch.arange(half_dim, device=device) * -emb_scale)

    emb = t.float().unsqueeze(1) * emb_freq.unsqueeze(0)
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)

    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)

    return emb


class ConditionalResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, cond_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.act = nn.GELU()
        self.emb_proj = nn.Linear(emb_dim, out_ch)
        self.cond_proj = nn.Linear(cond_dim, out_ch)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb, cond_vec):
        cond_bias = self.emb_proj(emb) + self.cond_proj(cond_vec)
        cond_bias = cond_bias.unsqueeze(-1)

        h = self.conv1(x)
        h = self.norm1(h + cond_bias)
        h = self.act(h)
        h = self.conv2(h)
        h = self.norm2(h + cond_bias)
        h = self.act(h)
        return h + self.skip(x)


class SimpleLatentUNetAoAInit_a_new(nn.Module):
    def __init__(
        self,
        latent_dim=16,
        c_dim=4,
        hid_dim=64,
        time_dim=64,
        cond_dim=32,
    ):
        super().__init__()

        if latent_dim % 4 != 0:
            raise ValueError(f"latent_dim must be divisible by 4 for the 2-level UNet, got {latent_dim}")

        self.latent_dim = latent_dim
        self.c_dim = c_dim
        self.time_dim = time_dim
        self.cond_dim = cond_dim

        self.c_mlp = nn.Sequential(
            nn.Linear(c_dim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
        )
        self.alpha_mlp = nn.Sequential(
            nn.Linear(1, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
        )
        self.emb_mlp = nn.Sequential(
            nn.Linear(time_dim + cond_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
        )

        in_ch = 3 + cond_dim
        block_cond_dim = cond_dim * 2

        self.in_conv = nn.Conv1d(in_ch, hid_dim, kernel_size=3, padding=1)
        self.down1 = ConditionalResBlock1D(hid_dim, hid_dim, hid_dim, block_cond_dim)
        self.pool1 = nn.AvgPool1d(2)
        self.down2 = ConditionalResBlock1D(hid_dim, hid_dim * 2, hid_dim, block_cond_dim)
        self.pool2 = nn.AvgPool1d(2)

        self.mid = ConditionalResBlock1D(hid_dim * 2, hid_dim * 2, hid_dim, block_cond_dim)
        self.dec2 = ConditionalResBlock1D(hid_dim * 4, hid_dim, hid_dim, block_cond_dim)
        self.dec1 = ConditionalResBlock1D(hid_dim * 2, hid_dim, hid_dim, block_cond_dim)

        self.latent_head = nn.Sequential(
            nn.Conv1d(hid_dim, hid_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hid_dim, 1, kernel_size=1),
        )
        self.alpha_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hid_dim, hid_dim // 2),
            nn.GELU(),
            nn.Linear(hid_dim // 2, 1),
        )

    def infer(self, x, alpha, c, x0, t):
        with torch.no_grad():
            return self.forward(x, alpha, c, x0, t)

    def forward(self, x, alpha, c, x0, t):
        if x.ndim != 2 or x.shape != x0.shape:
            raise ValueError(f"Expected x and x0 with shape [B,{self.latent_dim}], got {tuple(x.shape)} and {tuple(x0.shape)}")

        bsz = x.shape[0]
        t_emb = time_embed(t, self.time_dim, device=x.device)
        c_emb = self.c_mlp(c)
        alpha_emb = self.alpha_mlp(alpha.view(bsz, 1))
        cond_vec = torch.cat([c_emb, alpha_emb], dim=1)
        emb = self.emb_mlp(torch.cat([t_emb, c_emb], dim=1))

        x_map = x.unsqueeze(1)
        x0_map = x0.unsqueeze(1)
        alpha_map = alpha.view(bsz, 1, 1).expand(bsz, 1, self.latent_dim)
        c_map = c_emb.unsqueeze(-1).expand(bsz, self.cond_dim, self.latent_dim)

        h = torch.cat([x_map, x0_map, alpha_map, c_map], dim=1)
        h = self.in_conv(h)

        s1 = self.down1(h, emb, cond_vec)
        h = self.pool1(s1)

        s2 = self.down2(h, emb, cond_vec)
        h = self.pool2(s2)

        h = self.mid(h, emb, cond_vec)

        h = F.interpolate(h, size=s2.shape[-1], mode="nearest")
        h = torch.cat([h, s2], dim=1)
        h = self.dec2(h, emb, cond_vec)

        h = F.interpolate(h, size=s1.shape[-1], mode="nearest")
        h = torch.cat([h, s1], dim=1)
        h = self.dec1(h, emb, cond_vec)

        latent_noise_pred = self.latent_head(h).squeeze(1)
        alpha_noise_pred = self.alpha_head(h)
        return latent_noise_pred, alpha_noise_pred
