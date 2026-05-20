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
    """ResBlock with FiLM (feature-wise linear modulation) conditioning.

    The previous version added `emb_proj(emb) + cond_proj(cond_vec)` *before* GroupNorm.
    Because that bias is spatially constant, GroupNorm subtracted (most of) it away —
    only the per-channel deviation from each group's bias mean survived. The
    conditioning-response diagnostic confirmed the model was ignoring c (pixel
    correlation 0.99 across true / zeroed / shuffled c). This block applies the
    modulation *after* affine-free GroupNorm as `(1 + scale) * h + shift`, with
    scale/shift produced per output channel from `[emb, cond_vec]`. FiLM weights
    are zero-initialized so the block starts at identity modulation and the loss
    pushes it toward useful conditioning during training.
    """

    def __init__(self, in_ch, out_ch, emb_dim, cond_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=out_ch, affine=False)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=out_ch, affine=False)
        self.act = nn.GELU()
        self.film1 = nn.Linear(emb_dim + cond_dim, 2 * out_ch)
        self.film2 = nn.Linear(emb_dim + cond_dim, 2 * out_ch)
        nn.init.zeros_(self.film1.weight)
        nn.init.zeros_(self.film1.bias)
        nn.init.zeros_(self.film2.weight)
        nn.init.zeros_(self.film2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def _modulate(self, h: torch.Tensor, film: nn.Linear, cv: torch.Tensor) -> torch.Tensor:
        scale, shift = film(cv).chunk(2, dim=1)
        scale = scale.unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        return (1.0 + scale) * h + shift

    def forward(self, x, emb, cond_vec):
        cv = torch.cat([emb, cond_vec], dim=1)

        h = self.conv1(x)
        h = self.norm1(h)
        h = self._modulate(h, self.film1, cv)
        h = self.act(h)
        h = self.conv2(h)
        h = self.norm2(h)
        h = self._modulate(h, self.film2, cv)
        h = self.act(h)
        return h + self.skip(x)


class SelfAttention2D(nn.Module):
    """Multi-head self-attention over spatial tokens at the bottleneck.

    Flattens H×W into a sequence, applies multi-head self-attention, and
    adds the result back as a residual. Placed after the mid ResBlock so
    the model can reason about global shape coherence before decoding.
    GroupNorm (affine) is used as pre-norm; weights are zero-initialized
    so the block starts as identity and is pulled toward useful attention
    patterns by the loss.
    """

    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=8, num_channels=channels, affine=True)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True
        )
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.view(B, C, H * W).transpose(1, 2)   # [B, H*W, C]
        h, _ = self.attn(h, h, h)
        h = h.transpose(1, 2).view(B, C, H, W)
        return x + h


class CrossAttention2D(nn.Module):
    """Cross-attention: spatial feature tokens attend to condition tokens.

    Spatial features are the queries; condition tokens (one per conditioning
    scalar plus one for the time embedding) are keys/values. Because each
    spatial location can attend differently to each condition feature, the
    model can route relevant information exactly where it is needed — much
    stronger than FiLM, which applies the same global scale/shift everywhere.

    Output projection is zero-initialized so the block starts as identity and
    the loss pulls it toward useful conditioning patterns.
    """

    def __init__(self, channels: int, cross_dim: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=8, num_channels=channels, affine=True)
        self.to_q   = nn.Linear(channels,   cross_dim)
        self.to_k   = nn.Linear(cross_dim,  cross_dim)
        self.to_v   = nn.Linear(cross_dim,  cross_dim)
        self.attn   = nn.MultiheadAttention(embed_dim=cross_dim, num_heads=num_heads, batch_first=True)
        self.out_proj = nn.Linear(cross_dim, channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, cond_tokens: torch.Tensor) -> torch.Tensor:
        # x:           [B, C, H, W]
        # cond_tokens: [B, n_tokens, cross_dim]
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.view(B, C, H * W).transpose(1, 2)      # [B, HW, C]
        q = self.to_q(h)                              # [B, HW, cross_dim]
        k = self.to_k(cond_tokens)                    # [B, n_tokens, cross_dim]
        v = self.to_v(cond_tokens)                    # [B, n_tokens, cross_dim]
        out, _ = self.attn(q, k, v)                   # [B, HW, cross_dim]
        out = self.out_proj(out)                       # [B, HW, C]
        out = out.transpose(1, 2).view(B, C, H, W)
        return x + out


class SpatialLatentUNetAoA_CrossAttn(nn.Module):
    """UNet with cross-attention conditioning at the bottleneck and both decoder levels.

    The condition vector c is tokenized: each of the c_dim scalar features is
    projected independently to a token of size cross_dim, and the time embedding
    contributes one additional token. This gives the cross-attention mechanism
    fine-grained access to each conditioning scalar. Cross-attention blocks at
    three scales (mid 16×16, dec2 32×32, dec1 64×64) allow strong conditioning
    throughout the decoder.

    FiLM modulation is kept in the ResBlocks for the time embedding (it remains
    effective for the diffusion schedule), and the condition vector c is also
    retained as a FiLM input for backwards-compatibility, but the primary
    conditioning pathway is the cross-attention.
    """

    def __init__(
        self,
        latent_channels: int = 4,
        c_dim: int = 5,
        hid_dim: int = 128,
        time_dim: int = 64,
        cond_dim: int = 32,
        cross_dim: int = 128,
        use_mid_attn: bool = False,   # kept for API compatibility, ignored
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.c_dim   = c_dim
        self.time_dim = time_dim
        self.cond_dim = cond_dim
        self.cross_dim = cross_dim

        # FiLM conditioning MLP (kept for time + coarse c modulation)
        self.c_mlp = nn.Sequential(
            nn.Linear(c_dim, cond_dim), nn.GELU(),
            nn.Linear(cond_dim, cond_dim), nn.GELU(),
        )
        self.alpha_mlp = nn.Sequential(
            nn.Linear(1, cond_dim), nn.GELU(),
            nn.Linear(cond_dim, cond_dim), nn.GELU(),
        )
        self.emb_mlp = nn.Sequential(
            nn.Linear(time_dim + cond_dim, hid_dim), nn.GELU(),
            nn.Linear(hid_dim, hid_dim), nn.GELU(),
        )

        # Cross-attention token projections:
        #   one Linear per condition scalar  →  [B, c_dim, cross_dim]
        #   one Linear for time embedding    →  [B, 1, cross_dim]
        self.c_token_projs = nn.ModuleList([nn.Linear(1, cross_dim) for _ in range(c_dim)])
        self.t_token_proj  = nn.Linear(time_dim, cross_dim)

        block_cond_dim = cond_dim * 2
        in_ch = latent_channels * 2 + 1 + cond_dim

        self.in_conv = nn.Conv2d(in_ch, hid_dim, kernel_size=3, padding=1)
        self.down1   = ConditionalResBlock2D(hid_dim,      hid_dim,     hid_dim, block_cond_dim)
        self.pool1   = nn.AvgPool2d(2)
        self.down2   = ConditionalResBlock2D(hid_dim,      hid_dim * 2, hid_dim, block_cond_dim)
        self.pool2   = nn.AvgPool2d(2)

        # Bottleneck: ResBlock → cross-attention (mid 16×16, channels=hid_dim*2)
        self.mid            = ConditionalResBlock2D(hid_dim * 2, hid_dim * 2, hid_dim, block_cond_dim)
        self.mid_cross_attn = CrossAttention2D(hid_dim * 2, cross_dim, num_heads=8)

        # Decoder with cross-attention at each level
        self.dec2            = ConditionalResBlock2D(hid_dim * 4, hid_dim, hid_dim, block_cond_dim)
        self.dec2_cross_attn = CrossAttention2D(hid_dim, cross_dim, num_heads=4)
        self.dec1            = ConditionalResBlock2D(hid_dim * 2, hid_dim, hid_dim, block_cond_dim)
        self.dec1_cross_attn = CrossAttention2D(hid_dim, cross_dim, num_heads=4)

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

    def _cond_tokens(self, c: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """Build condition token sequence [B, c_dim+1, cross_dim]."""
        c_tokens = torch.stack(
            [proj(c[:, i : i + 1]) for i, proj in enumerate(self.c_token_projs)],
            dim=1,
        )  # [B, c_dim, cross_dim]
        t_token = self.t_token_proj(t_emb).unsqueeze(1)  # [B, 1, cross_dim]
        return torch.cat([c_tokens, t_token], dim=1)      # [B, c_dim+1, cross_dim]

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
        t_emb     = time_embed(t, self.time_dim, device=x.device)
        c_emb     = self.c_mlp(c)
        alpha_emb = self.alpha_mlp(alpha.view(bsz, 1))
        cond_vec  = torch.cat([c_emb, alpha_emb], dim=1)
        emb       = self.emb_mlp(torch.cat([t_emb, c_emb], dim=1))

        cond_tokens = self._cond_tokens(c, t_emb)   # [B, c_dim+1, cross_dim]

        alpha_map = alpha.view(bsz, 1, 1, 1).expand(bsz, 1, h, w)
        c_map     = c_emb.unsqueeze(-1).unsqueeze(-1).expand(bsz, self.cond_dim, h, w)

        h1 = torch.cat([x, x0, alpha_map, c_map], dim=1)
        h1 = self.in_conv(h1)

        s1 = self.down1(h1, emb, cond_vec)
        h2 = self.pool1(s1)

        s2 = self.down2(h2, emb, cond_vec)
        h3 = self.pool2(s2)

        h3 = self.mid(h3, emb, cond_vec)
        h3 = self.mid_cross_attn(h3, cond_tokens)

        h3 = F.interpolate(h3, size=s2.shape[-2:], mode="nearest")
        h3 = torch.cat([h3, s2], dim=1)
        h3 = self.dec2(h3, emb, cond_vec)
        h3 = self.dec2_cross_attn(h3, cond_tokens)

        h3 = F.interpolate(h3, size=s1.shape[-2:], mode="nearest")
        h3 = torch.cat([h3, s1], dim=1)
        h3 = self.dec1(h3, emb, cond_vec)
        h3 = self.dec1_cross_attn(h3, cond_tokens)

        latent_noise_pred = self.latent_head(h3)
        alpha_noise_pred  = self.alpha_head(h3)
        return latent_noise_pred, alpha_noise_pred


class SpatialLatentUNetAoAInit_a_new(nn.Module):
    def __init__(
        self,
        latent_channels=4,
        c_dim=4,
        hid_dim=64,
        time_dim=64,
        cond_dim=32,
        use_mid_attn=False,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.c_dim = c_dim
        self.time_dim = time_dim
        self.cond_dim = cond_dim
        self.use_mid_attn = use_mid_attn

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
        self.down1 = ConditionalResBlock2D(hid_dim, hid_dim, hid_dim, block_cond_dim)
        self.pool1 = nn.AvgPool2d(2)
        self.down2 = ConditionalResBlock2D(hid_dim, hid_dim * 2, hid_dim, block_cond_dim)
        self.pool2 = nn.AvgPool2d(2)

        self.mid = ConditionalResBlock2D(hid_dim * 2, hid_dim * 2, hid_dim, block_cond_dim)
        # num_heads must divide hid_dim*2; 8 works for hid_dim∈{64,128} (128→16, 256→32 per head)
        self.mid_attn = SelfAttention2D(hid_dim * 2, num_heads=8) if use_mid_attn else nn.Identity()
        self.dec2 = ConditionalResBlock2D(hid_dim * 4, hid_dim, hid_dim, block_cond_dim)
        self.dec1 = ConditionalResBlock2D(hid_dim * 2, hid_dim, hid_dim, block_cond_dim)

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
        h3 = self.mid_attn(h3)

        h3 = F.interpolate(h3, size=s2.shape[-2:], mode="nearest")
        h3 = torch.cat([h3, s2], dim=1)
        h3 = self.dec2(h3, emb, cond_vec)

        h3 = F.interpolate(h3, size=s1.shape[-2:], mode="nearest")
        h3 = torch.cat([h3, s1], dim=1)
        h3 = self.dec1(h3, emb, cond_vec)

        latent_noise_pred = self.latent_head(h3)
        alpha_noise_pred = self.alpha_head(h3)
        return latent_noise_pred, alpha_noise_pred
