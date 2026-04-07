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


class ConditionalResBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, cond_dim, attention_kind="none"):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.act = nn.GELU()
        self.emb_proj = nn.Linear(emb_dim, out_ch)
        self.cond_proj = nn.Linear(cond_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        if attention_kind == "se":
            self.attention = SqueezeExcite2D(out_ch)
        elif attention_kind == "cbam":
            self.attention = CBAM2D(out_ch)
        else:
            self.attention = nn.Identity()

    def forward(self, x, emb, cond_vec):
        cond_bias = self.emb_proj(emb) + self.cond_proj(cond_vec)
        cond_bias = cond_bias.unsqueeze(-1).unsqueeze(-1)

        h = self.conv1(x)
        h = self.norm1(h + cond_bias)
        h = self.act(h)
        h = self.conv2(h)
        h = self.norm2(h + cond_bias)
        h = self.act(h)
        h = self.attention(h)
        return h + self.skip(x)


class SqueezeExcite2D(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)


class CBAM2D(nn.Module):
    def __init__(self, channels, reduction=8, spatial_kernel=7):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        padding = spatial_kernel // 2
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=padding),
            nn.Sigmoid(),
        )

    def forward(self, x):
        avg_attn = self.channel_mlp(F.adaptive_avg_pool2d(x, 1))
        max_attn = self.channel_mlp(F.adaptive_max_pool2d(x, 1))
        x = x * torch.sigmoid(avg_attn + max_attn)
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map = torch.amax(x, dim=1, keepdim=True)
        return x * self.spatial(torch.cat([avg_map, max_map], dim=1))


class SpatialSelfAttention2D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        bsz, channels, height, width = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        q = q.reshape(bsz, channels, height * width).transpose(1, 2)
        k = k.reshape(bsz, channels, height * width)
        v = v.reshape(bsz, channels, height * width).transpose(1, 2)
        attn = torch.softmax(torch.bmm(q, k) / math.sqrt(channels), dim=-1)
        h = torch.bmm(attn, v).transpose(1, 2).reshape(bsz, channels, height, width)
        return x + self.proj(h)


class ASPPMid2D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        branch_channels = max(channels // 4, 8)
        self.branches = nn.ModuleList(
            [
                nn.Conv2d(channels, branch_channels, kernel_size=1),
                nn.Conv2d(channels, branch_channels, kernel_size=3, padding=1, dilation=1),
                nn.Conv2d(channels, branch_channels, kernel_size=3, padding=2, dilation=2),
                nn.Conv2d(channels, branch_channels, kernel_size=3, padding=3, dilation=3),
            ]
        )
        self.project = nn.Sequential(
            nn.Conv2d(branch_channels * 4, channels, kernel_size=1),
            nn.GELU(),
        )

    def forward(self, x):
        return x + self.project(torch.cat([branch(x) for branch in self.branches], dim=1))


class SpatialLatentUNetAoAInit_a_new(nn.Module):
    def __init__(
        self,
        latent_channels=4,
        c_dim=4,
        hid_dim=64,
        time_dim=64,
        cond_dim=32,
        arch_variant="baseline",
        mid_blocks=1,
        upsample_mode="nearest",
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.c_dim = c_dim
        self.time_dim = time_dim
        self.cond_dim = cond_dim
        self.arch_variant = arch_variant
        self.upsample_mode = upsample_mode

        if arch_variant == "deeper_mid":
            mid_blocks = max(mid_blocks, 2)
        attention_kind = "se" if arch_variant == "se_resblock" else "cbam" if arch_variant == "cbam_resblock" else "none"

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

        in_ch = latent_channels * 2 + 1 + cond_dim
        block_cond_dim = cond_dim * 2

        self.in_conv = nn.Conv2d(in_ch, hid_dim, kernel_size=3, padding=1)
        self.down1 = ConditionalResBlock2D(hid_dim, hid_dim, hid_dim, block_cond_dim, attention_kind=attention_kind)
        self.pool1 = nn.AvgPool2d(2)
        self.down2 = ConditionalResBlock2D(hid_dim, hid_dim * 2, hid_dim, block_cond_dim, attention_kind=attention_kind)
        self.pool2 = nn.AvgPool2d(2)

        self.mid = ConditionalResBlock2D(
            hid_dim * 2,
            hid_dim * 2,
            hid_dim,
            block_cond_dim,
            attention_kind=attention_kind,
        )
        self.extra_mid_blocks = nn.ModuleList(
            [
                ConditionalResBlock2D(
                    hid_dim * 2,
                    hid_dim * 2,
                    hid_dim,
                    block_cond_dim,
                    attention_kind=attention_kind,
                )
                for _ in range(max(mid_blocks - 1, 0))
            ]
        )
        self.mid_attention = SpatialSelfAttention2D(hid_dim * 2) if arch_variant == "mid_attn" else nn.Identity()
        self.mid_aspp = ASPPMid2D(hid_dim * 2) if arch_variant == "aspp_mid" else nn.Identity()
        self.dec2 = ConditionalResBlock2D(hid_dim * 4, hid_dim, hid_dim, block_cond_dim, attention_kind=attention_kind)
        self.dec1 = ConditionalResBlock2D(hid_dim * 2, hid_dim, hid_dim, block_cond_dim, attention_kind=attention_kind)

        self.latent_head = nn.Sequential(
            nn.Conv2d(hid_dim, hid_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hid_dim, latent_channels, kernel_size=1),
        )
        self.alpha_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hid_dim, hid_dim // 2),
            nn.GELU(),
            nn.Linear(hid_dim // 2, 1),
        )

    def infer(self, x, alpha, c, x0, t):
        with torch.no_grad():
            return self.forward(x, alpha, c, x0, t)

    def forward(self, x, alpha, c, x0, t):
        if x.ndim != 4 or x.shape != x0.shape:
            raise ValueError(
                f"Expected x and x0 with shape [B,{self.latent_channels},H,W], got "
                f"{tuple(x.shape)} and {tuple(x0.shape)}"
            )

        bsz, _, h, w = x.shape
        t_emb = time_embed(t, self.time_dim, device=x.device)
        c_emb = self.c_mlp(c)
        alpha_emb = self.alpha_mlp(alpha.view(bsz, 1))
        cond_vec = torch.cat([c_emb, alpha_emb], dim=1)
        emb = self.emb_mlp(torch.cat([t_emb, c_emb], dim=1))

        alpha_map = alpha.view(bsz, 1, 1, 1).expand(bsz, 1, h, w)
        c_map = c_emb.unsqueeze(-1).unsqueeze(-1).expand(bsz, self.cond_dim, h, w)

        h1 = torch.cat([x, x0, alpha_map, c_map], dim=1)
        h1 = self.in_conv(h1)

        s1 = self.down1(h1, emb, cond_vec)
        h2 = self.pool1(s1)

        s2 = self.down2(h2, emb, cond_vec)
        h3 = self.pool2(s2)

        h3 = self.mid(h3, emb, cond_vec)
        for mid_block in self.extra_mid_blocks:
            h3 = mid_block(h3, emb, cond_vec)
        h3 = self.mid_attention(h3)
        h3 = self.mid_aspp(h3)

        h3 = self._upsample(h3, s2.shape[-2:])
        h3 = torch.cat([h3, s2], dim=1)
        h3 = self.dec2(h3, emb, cond_vec)

        h3 = self._upsample(h3, s1.shape[-2:])
        h3 = torch.cat([h3, s1], dim=1)
        h3 = self.dec1(h3, emb, cond_vec)

        latent_noise_pred = self.latent_head(h3)
        alpha_noise_pred = self.alpha_head(h3)
        return latent_noise_pred, alpha_noise_pred

    def _upsample(self, x, size):
        if self.upsample_mode == "bilinear":
            return F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return F.interpolate(x, size=size, mode="nearest")
