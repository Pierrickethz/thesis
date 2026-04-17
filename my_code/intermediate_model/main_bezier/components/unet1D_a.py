import math
import torch
from torch import nn
import torch.nn.functional as F

def sinusoidal_time_embedding(t, dim, device=None):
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

#Buildingblock which i need
class SimpleResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim):
        super().__init__()

        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.emb_proj = nn.Linear(emb_dim, out_ch)

        if in_ch != out_ch:
            self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(x)
        h = h + self.emb_proj(emb).unsqueeze(-1)
        h = self.act(h)
        h = self.conv2(h)
        h = self.act(h)

        return h + self.skip(x)

#imput: noisy latetn x, noisy AoA alpha, conditions c, initial geometry x0, timestep t
#output: predicted noise for x and alpha
class SimpleUNetAoAInit(nn.Module):
    def __init__(
        self,
        N_dim=32,
        x_channels=3,
        c_dim=4,
        hidden_dim=64,
        time_dim=64,
        cond_dim=32,
    ):
        super().__init__()

        self.N_dim = N_dim
        self.x_channels = x_channels
        self.c_dim = c_dim
        self.time_dim = time_dim
        self.cond_dim = cond_dim

        # c embedding
        self.c_mlp = nn.Sequential(
            nn.Linear(c_dim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
        )

        # time + condition go together
        self.emb_mlp = nn.Sequential(
            nn.Linear(time_dim + cond_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        # input channels:
        # x      -> 3
        # x0     -> 3
        # alpha  -> 1 repeated over N
        # c_emb  -> cond_dim repeated over N
        in_ch = x_channels + x_channels + 1 + cond_dim #39

        self.in_conv = nn.Conv1d(in_ch, hidden_dim, kernel_size=3, padding=1)

        # encoder
        self.down1 = SimpleResBlock1D(hidden_dim, hidden_dim, hidden_dim)
        self.pool1 = nn.AvgPool1d(2)

        self.down2 = SimpleResBlock1D(hidden_dim, hidden_dim * 2, hidden_dim)
        self.pool2 = nn.AvgPool1d(2)

        # bottleneck
        self.mid = SimpleResBlock1D(hidden_dim * 2, hidden_dim * 2, hidden_dim)

        # decoder
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec2 = SimpleResBlock1D(hidden_dim * 2 + hidden_dim * 2, hidden_dim, hidden_dim)

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = SimpleResBlock1D(hidden_dim + hidden_dim, hidden_dim, hidden_dim)

        # output heads
        self.x_head = nn.Conv1d(hidden_dim, x_channels, kernel_size=1)
        self.alpha_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim, 1),
        )

    def infer(self, x, alpha, c, x0, t):
        with torch.no_grad():
            return self.forward(x, alpha, c, x0, t)

    def forward(self, x, alpha, c, x0, t):
        B, _, N = x.shape

        # time embedding
        t_emb = sinusoidal_time_embedding(t, self.time_dim, device=x.device)

        # condition embedding
        c_emb = self.c_mlp(c)

        # combine time + condition
        emb = torch.cat([t_emb, c_emb], dim=1)
        emb = self.emb_mlp(emb)

        # repeat alpha over spatial dim
        alpha_map = alpha.unsqueeze(-1).repeat(1, 1, N)

        # repeat condition over spatial dim
        c_map = c_emb.unsqueeze(-1).repeat(1, 1, N)

        # input tensor
        h = torch.cat([x, x0, alpha_map, c_map], dim=1)
        h = self.in_conv(h)

        # encoder
        s1 = self.down1(h, emb)          # [B, hidden, N]
        h = self.pool1(s1)               # [B, hidden, N/2]

        s2 = self.down2(h, emb)          # [B, 2*hidden, N/2]
        h = self.pool2(s2)               # [B, 2*hidden, N/4]

        # middle
        h = self.mid(h, emb)

        # decoder
        h = F.interpolate(h, size=s2.shape[-1], mode="nearest")
        h = torch.cat([h, s2], dim=1)
        h = self.dec2(h, emb)

        h = F.interpolate(h, size=s1.shape[-1], mode="nearest")
        h = torch.cat([h, s1], dim=1)
        h = self.dec1(h, emb)

        # outputs
        x_noise_pred = self.x_head(h)
        alpha_noise_pred = self.alpha_head(h)

        return x_noise_pred, alpha_noise_pred