import math
import torch
from torch import nn
import torch.nn.functional as F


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


class BuildBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.emb_proj = nn.Linear(emb_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(x)
        h = h + self.emb_proj(emb).unsqueeze(-1).unsqueeze(-1)
        h = self.act(h)
        h = self.conv2(h)
        h = self.act(h)
        return h + self.skip(x)


class SimpleUNetAoAInit(nn.Module):
    """
    Direct SDF diffusion model.

    Inputs
    ------
    x      : noisy SDF,        [B, 1, H, W]
    alpha  : noisy AoA,        [B, 1]
    c      : condition vector, [B, c_dim]
    x0     : conditioning SDF, [B, 1, H, W]
    t      : timestep,         [B]

    Outputs
    -------
    sdf_noise_pred   : predicted SDF noise,  [B, 1, H, W]
    alpha_noise_pred : predicted AoA noise,  [B, 1]
    """

    def __init__(
        self,
        H=32,
        W=32,
        x_channels=1,
        c_dim=4,
        hid_dim=64,
        time_dim=64,
        cond_dim=32,
    ):
        super().__init__()

        self.H = H
        self.W = W
        self.x_channels = x_channels
        self.c_dim = c_dim
        self.time_dim = time_dim
        self.cond_dim = cond_dim

        self.c_mlp = nn.Sequential(
            nn.Linear(c_dim, cond_dim),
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

        # input channels:
        # x      -> 1 noisy sdf
        # x0     -> 1 conditioning sdf
        # alpha  -> 1 repeated over HxW
        # c_emb  -> cond_dim repeated over HxW
        in_ch = x_channels + x_channels + 1 + cond_dim

        self.in_conv = nn.Conv2d(in_ch, hid_dim, kernel_size=3, padding=1)

        self.down1 = BuildBlock(hid_dim, hid_dim, hid_dim)
        self.pool1 = nn.AvgPool2d(2)

        self.down2 = BuildBlock(hid_dim, hid_dim * 2, hid_dim)
        self.pool2 = nn.AvgPool2d(2)

        self.mid = BuildBlock(hid_dim * 2, hid_dim * 2, hid_dim)

        self.dec2 = BuildBlock(hid_dim * 4, hid_dim, hid_dim)
        self.dec1 = BuildBlock(hid_dim * 2, hid_dim, hid_dim)

        self.sdf_head = nn.Conv2d(hid_dim, x_channels, kernel_size=1)
        self.alpha_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(hid_dim, 1),
        )

    def infer(self, x, alpha, c, x0, t):
        with torch.no_grad():
            return self.forward(x, alpha, c, x0, t)

    def forward(self, x, alpha, c, x0, t):
        B, _, H, W = x.shape

        t_emb = time_embed(t, self.time_dim, device=x.device)
        c_emb = self.c_mlp(c)
        emb = torch.cat([t_emb, c_emb], dim=1)
        emb = self.emb_mlp(emb)

        alpha_map = alpha.view(B, 1, 1, 1).expand(B, 1, H, W)
        c_map = c_emb.unsqueeze(-1).unsqueeze(-1).expand(B, self.cond_dim, H, W)

        h = torch.cat([x, x0, alpha_map, c_map], dim=1)
        h = self.in_conv(h)

        s1 = self.down1(h, emb)
        h = self.pool1(s1)

        s2 = self.down2(h, emb)
        h = self.pool2(s2)

        h = self.mid(h, emb)

        h = F.interpolate(h, size=s2.shape[-2:], mode="nearest")
        h = torch.cat([h, s2], dim=1)
        h = self.dec2(h, emb)

        h = F.interpolate(h, size=s1.shape[-2:], mode="nearest")
        h = torch.cat([h, s1], dim=1)
        h = self.dec1(h, emb)

        sdf_noise_pred = self.sdf_head(h)
        alpha_noise_pred = self.alpha_head(h)
        return sdf_noise_pred, alpha_noise_pred


class SimpleUNetAoAInit_a(SimpleUNetAoAInit):
    pass


class SimpleUNetStep_b(nn.Module):
    """
    Model B UNet.

    Inputs
    ------
    x      : noisy next-state SDF, [B, 1, H, W]
    c      : condition vector,     [B, c_dim]
    x_curr : current state SDF,    [B, 1, H, W]
    t      : timestep,             [B]

    Output
    ------
    sdf_noise_pred : predicted SDF noise, [B, 1, H, W]
    """

    def __init__(self, H=32, W=32, c_dim=4, hid_dim=64, time_dim=64, cond_dim=32):
        super().__init__()
        self.H = H
        self.W = W
        self.c_dim = c_dim
        self.time_dim = time_dim
        self.cond_dim = cond_dim

        self.c_mlp = nn.Sequential(
            nn.Linear(c_dim, cond_dim),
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

        # input channels:
        # x      -> 1 noisy next-state sdf
        # x_curr -> 1 current-state sdf
        # c_emb  -> cond_dim repeated over HxW
        in_ch = 1 + 1 + cond_dim

        self.in_conv = nn.Conv2d(in_ch, hid_dim, kernel_size=3, padding=1)
        self.down1 = BuildBlock(hid_dim, hid_dim, hid_dim)
        self.pool1 = nn.AvgPool2d(2)
        self.down2 = BuildBlock(hid_dim, hid_dim * 2, hid_dim)
        self.pool2 = nn.AvgPool2d(2)
        self.mid = BuildBlock(hid_dim * 2, hid_dim * 2, hid_dim)
        self.dec2 = BuildBlock(hid_dim * 4, hid_dim, hid_dim)
        self.dec1 = BuildBlock(hid_dim * 2, hid_dim, hid_dim)
        self.sdf_head = nn.Conv2d(hid_dim, 1, kernel_size=1)

    def forward(self, x, c, x_curr, t):
        B, _, H, W = x.shape

        t_emb = time_embed(t, self.time_dim, device=x.device)
        c_emb = self.c_mlp(c)
        emb = self.emb_mlp(torch.cat([t_emb, c_emb], dim=1))
        c_map = c_emb.unsqueeze(-1).unsqueeze(-1).expand(B, self.cond_dim, H, W)

        h = torch.cat([x, x_curr, c_map], dim=1)
        h = self.in_conv(h)

        s1 = self.down1(h, emb)
        h = self.pool1(s1)
        s2 = self.down2(h, emb)
        h = self.pool2(s2)
        h = self.mid(h, emb)

        h = F.interpolate(h, size=s2.shape[-2:], mode="nearest")
        h = torch.cat([h, s2], dim=1)
        h = self.dec2(h, emb)

        h = F.interpolate(h, size=s1.shape[-2:], mode="nearest")
        h = torch.cat([h, s1], dim=1)
        h = self.dec1(h, emb)

        return self.sdf_head(h)
