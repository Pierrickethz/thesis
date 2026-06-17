
import math
import torch
from torch import nn
from .utils import convert_str_to_activ

class TimeEmbedding(nn.Module):

    def __init__(self, emb_dim: int, base: int = 10000):
        super().__init__()
        self.emb_dim = emb_dim
        self.half_dim = emb_dim // 2
        self.base = base

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        freq_id = torch.arange(self.half_dim, dtype=torch.float32, device=t.device)
        angles = t.unsqueeze(-1) * torch.exp(-math.log(self.base) * freq_id / self.half_dim).unsqueeze(0)
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)


def _make_norm(channels: int, num_groups: int = 8) -> nn.Module:
    # GroupNorm has no running statistics → identical behaviour in train and eval mode,
    # eliminating the train/eval gap that BatchNorm1d caused in the diffusion rollout.
    return nn.GroupNorm(num_groups=num_groups, num_channels=channels)


_SUPPORTED_CONDITIONING_MODES = {"add", "film", "film2"}


def _apply_conditioning(x: torch.Tensor, emb: torch.Tensor, proj: nn.Module, mode: str) -> torch.Tensor:
    h = proj(emb)
    if mode in {"film", "film2"}:
        scale, shift = h.chunk(2, dim=1)
        return x * (1.0 + torch.tanh(scale).unsqueeze(-1)) + shift.unsqueeze(-1)
    return x + h.unsqueeze(-1)


def _make_conditioning_proj(time_dim: int, channels: int, activation: nn.Module, mode: str) -> nn.Module:
    if mode in {"film", "film2"}:
        return nn.Linear(time_dim, 2 * channels)
    return nn.Sequential(nn.Linear(time_dim, channels), activation)


class DownBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        kernel_size: int = 3,
        padding: int = 1,
        padding_mode: str = "circular",
        activation: nn.Module = nn.GELU(),
        use_norm: bool = True,
        conditioning_mode: str = "add",
    ):
        super().__init__()
        if conditioning_mode not in _SUPPORTED_CONDITIONING_MODES:
            raise ValueError(f"Unsupported conditioning_mode '{conditioning_mode}'")
        self.conditioning_mode = conditioning_mode
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        if conditioning_mode == "film2":
            self.time_proj1 = _make_conditioning_proj(time_dim, out_channels, activation, conditioning_mode)
            self.time_proj2 = _make_conditioning_proj(time_dim, out_channels, activation, conditioning_mode)
        else:
            self.time_proj = _make_conditioning_proj(time_dim, out_channels, activation, conditioning_mode)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.use_norm = use_norm
        self.norm1 = _make_norm(out_channels)
        self.norm2 = _make_norm(out_channels)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
        x = self.conv1(x)
        if self.use_norm:
            x = self.norm1(x)

        if self.conditioning_mode == "film2":
            x = _apply_conditioning(x, t_emb, self.time_proj1, self.conditioning_mode)
        else:
            x = _apply_conditioning(x, t_emb, self.time_proj, self.conditioning_mode)

        x = self.conv2(x)
        if self.use_norm:
            x = self.norm2(x)
        if self.conditioning_mode == "film2":
            x = _apply_conditioning(x, t_emb, self.time_proj2, self.conditioning_mode)

        return self.pool(x), x


class MidBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        time_dim: int,
        kernel_size: int = 3,
        padding: int = 1,
        padding_mode: str = "circular",
        activation: nn.Module = nn.GELU(),
        use_norm: bool = True,
        conditioning_mode: str = "add",
    ):
        super().__init__()
        if conditioning_mode not in _SUPPORTED_CONDITIONING_MODES:
            raise ValueError(f"Unsupported conditioning_mode '{conditioning_mode}'")
        self.conditioning_mode = conditioning_mode
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        if conditioning_mode == "film2":
            self.time_proj1 = _make_conditioning_proj(time_dim, hidden_channels, activation, conditioning_mode)
            self.time_proj2 = _make_conditioning_proj(time_dim, hidden_channels, activation, conditioning_mode)
        else:
            self.time_proj = _make_conditioning_proj(time_dim, hidden_channels, activation, conditioning_mode)
        self.up = nn.ConvTranspose1d(hidden_channels, out_channels, kernel_size=2, stride=2)
        self.use_norm = use_norm
        self.norm1 = _make_norm(hidden_channels)
        self.norm2 = _make_norm(hidden_channels)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
        x = self.conv1(x)
        if self.use_norm:
            x = self.norm1(x)
        if self.conditioning_mode == "film2":
            x = _apply_conditioning(x, t_emb, self.time_proj1, self.conditioning_mode)

        x = self.conv2(x)
        if self.use_norm:
            x = self.norm2(x)
        if self.conditioning_mode == "film2":
            x = _apply_conditioning(x, t_emb, self.time_proj2, self.conditioning_mode)
        else:
            x = _apply_conditioning(x, t_emb, self.time_proj, self.conditioning_mode)
        return self.up(x)


class UpBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        kernel_size: int = 3,
        padding: int = 1,
        padding_mode: str = "circular",
        activation: nn.Module = nn.GELU(),
        use_norm: bool = True,
        is_last: bool = False,
        conditioning_mode: str = "add",
    ):
        super().__init__()
        if conditioning_mode not in _SUPPORTED_CONDITIONING_MODES:
            raise ValueError(f"Unsupported conditioning_mode '{conditioning_mode}'")
        self.conditioning_mode = conditioning_mode
        self.fuse = nn.Sequential(
            nn.Conv1d(2 * in_channels, in_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.refine = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        if conditioning_mode == "film2":
            self.time_proj1 = _make_conditioning_proj(time_dim, in_channels, activation, conditioning_mode)
            self.time_proj2 = _make_conditioning_proj(time_dim, in_channels, activation, conditioning_mode)
        else:
            self.time_proj = _make_conditioning_proj(time_dim, in_channels, activation, conditioning_mode)
        self.up = nn.ConvTranspose1d(in_channels, out_channels, kernel_size=2, stride=2)
        self.use_norm = use_norm
        self.is_last = is_last
        self.norm1 = _make_norm(in_channels)
        self.norm2 = _make_norm(in_channels)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
        x = self.fuse(x)
        if self.use_norm:
            x = self.norm1(x)

        if self.conditioning_mode == "film2":
            x = _apply_conditioning(x, t_emb, self.time_proj1, self.conditioning_mode)
        else:
            x = _apply_conditioning(x, t_emb, self.time_proj, self.conditioning_mode)

        x = self.refine(x)
        if self.use_norm:
            x = self.norm2(x)
        if self.conditioning_mode == "film2":
            x = _apply_conditioning(x, t_emb, self.time_proj2, self.conditioning_mode)

        if not self.is_last:
            x = self.up(x)
        return x


class UNET(nn.Module):

    def __init__(
        self,
        N_dim=30,
        latent_channels=4,
        down_channels=[16, 32, 64, 128],
        middle_channel=64,
        up_channels=[128, 64, 32, 16],
        time_emb_dim=64,
        upsampling_factor=1,
        kernel_size=3,
        c_dim=4,
        c_dim_latent=16,
        c_net_hidden_layers=[16, 16],
        c_net_activation="GELU",
        c_net_last_activation="GELU",
        time_net_activation="GELU",
        time_net_last_activation="GELU",
        block_activation="GELU",
        padding_mode="circular",
        block_norms=[False, False, False],
        embed_c=True,
        conditioning_mode="add",
        z_prev_channels=0,
        separate_dir_mag_head=False,
        dir_mag_log_scale_clip=2.0,
        dir_mag_eps=1e-6,
    ):
        super().__init__()
        if conditioning_mode not in _SUPPORTED_CONDITIONING_MODES:
            raise ValueError(f"Unsupported conditioning_mode '{conditioning_mode}'")

        cond_act = convert_str_to_activ(c_net_activation)
        cond_last_act = nn.Identity() if c_net_last_activation is None else convert_str_to_activ(c_net_last_activation)
        time_act = convert_str_to_activ(time_net_activation)
        time_last_act = convert_str_to_activ(time_net_last_activation)
        block_act = convert_str_to_activ(block_activation)

        self.upsampling = upsampling_factor > 1
        self.embed_c = embed_c
        self.conditioning_mode = conditioning_mode
        self.c_dim_latent = c_dim_latent
        self.extra_x_channels = latent_channels - 1
        self.z_prev_channels = int(z_prev_channels)
        self.separate_dir_mag_head = bool(separate_dir_mag_head)
        self.dir_mag_log_scale_clip = float(dir_mag_log_scale_clip)
        self.dir_mag_eps = float(dir_mag_eps)

        self.cond_net = nn.ModuleList()
        self.cond_net.append(nn.Sequential(nn.Linear(c_dim, c_net_hidden_layers[0]), cond_act))
        for idx in range(len(c_net_hidden_layers) - 1):
            self.cond_net.append(nn.Sequential(nn.Linear(c_net_hidden_layers[idx], c_net_hidden_layers[idx + 1]), cond_act))
        self.cond_net.append(nn.Sequential(nn.Linear(c_net_hidden_layers[-1], c_dim_latent), cond_last_act))

        self.time_embed = TimeEmbedding(emb_dim=time_emb_dim)
        merged_time_dim = time_emb_dim + c_dim_latent if embed_c else time_emb_dim
        self.time_net = nn.Sequential(
            nn.Linear(merged_time_dim, merged_time_dim),
            time_act,
            nn.Linear(merged_time_dim, merged_time_dim),
            time_last_act,
        )

        pad_mode = padding_mode
        _input_proj_in = latent_channels + c_dim_latent + self.extra_x_channels + self.z_prev_channels
        self.input_proj = nn.Conv1d(_input_proj_in, down_channels[0], kernel_size=3, padding=1, padding_mode=pad_mode)
        self.input_pad = nn.ConstantPad1d(1, 1)
        self.input_upsample = nn.Upsample(scale_factor=upsampling_factor, mode="nearest")
        self.x0_proj = nn.Conv1d(self.extra_x_channels, self.extra_x_channels, kernel_size=1)
        if self.z_prev_channels > 0:
            self.z_prev_proj = nn.Conv1d(self.z_prev_channels, self.z_prev_channels, kernel_size=1)
        else:
            self.z_prev_proj = None

        self.down_blocks = nn.ModuleList()
        for idx in range(len(down_channels) - 1):
            self.down_blocks.append(
                DownBlock(
                    in_channels=down_channels[idx],
                    out_channels=down_channels[idx + 1],
                    time_dim=merged_time_dim,
                    kernel_size=kernel_size,
                    padding_mode=pad_mode,
                    activation=block_act,
                    use_norm=block_norms[0],
                    conditioning_mode=conditioning_mode,
                )
            )

        self.mid_block = MidBlock(
            in_channels=down_channels[-1],
            hidden_channels=middle_channel,
            out_channels=up_channels[0],
            time_dim=merged_time_dim,
            kernel_size=kernel_size,
            padding_mode=pad_mode,
            activation=block_act,
            use_norm=block_norms[1],
            conditioning_mode=conditioning_mode,
        )

        self.up_blocks = nn.ModuleList()
        for idx in range(len(up_channels) - 1):
            is_last = idx == len(up_channels) - 2
            next_channels = up_channels[idx] if is_last else up_channels[idx + 1]
            self.up_blocks.append(
                UpBlock(
                    in_channels=up_channels[idx],
                    out_channels=next_channels,
                    time_dim=merged_time_dim,
                    kernel_size=kernel_size,
                    padding_mode=pad_mode,
                    activation=block_act,
                    use_norm=block_norms[2],
                    is_last=is_last,
                    conditioning_mode=conditioning_mode,
                )
            )

        self.out_proj = nn.Sequential(
            nn.Conv1d(up_channels[-2], up_channels[-1], kernel_size=1),
            block_act,
        )
        self.out_head = nn.Conv1d(up_channels[-1], latent_channels, kernel_size=1)
        if self.separate_dir_mag_head:
            self.dir_mag_scale_head = nn.Conv1d(up_channels[-1], 1, kernel_size=1)
            nn.init.zeros_(self.dir_mag_scale_head.weight)
            nn.init.zeros_(self.dir_mag_scale_head.bias)
        else:
            self.dir_mag_scale_head = None
        self.out_pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def infer(self, x, alpha, c, x0, t, z_prev=None):
        with torch.no_grad():
            return self.forward(x, alpha, c, x0, t, z_prev=z_prev)

    def _encode_condition(self, c: torch.Tensor) -> torch.Tensor:
        for layer in self.cond_net:
            c = layer(c)
        return c

    def _pad_airfoil_like(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_pad(x)
        x[:, 2, -1] = 0
        x[:, 2, 0] = 0
        return x

    def forward(self, x, alpha, c, x0, t, z_prev=None):

        x = self._pad_airfoil_like(x)
        x0_padded = self._pad_airfoil_like(x0)
        x0_out = self.x0_proj(x0_padded)
        if self.z_prev_channels > 0:
            # z_prev=None → fall back to z_curr (no-momentum / first-step behaviour)
            zp = x0_padded if z_prev is None else self._pad_airfoil_like(z_prev)
            zp_out = self.z_prev_proj(zp)
            x = torch.cat((x, x0_out, zp_out), dim=1)
        else:
            x = torch.cat((x, x0_out), dim=1)

        if self.upsampling:
            x = self.input_upsample(x)

        alpha = alpha.unsqueeze(1).repeat(1, 1, x.shape[2])
        x = torch.cat((x, alpha), dim=1)

        cond_emb = self._encode_condition(c)
        time_emb = self.time_embed(t)
        if self.embed_c:
            time_emb = torch.cat((time_emb, cond_emb), dim=1)
        time_emb = self.time_net(time_emb)

        cond_map = cond_emb.unsqueeze(2).repeat(1, 1, x.shape[2])
        x = torch.cat((x, cond_map), dim=1)
        x = self.input_proj(x)

        residuals = []
        for block in self.down_blocks:
            x, skip = block(x, time_emb)
            residuals.append(skip)

        x = self.mid_block(x, time_emb)

        for block in self.up_blocks:
            x = torch.cat((x, residuals.pop()), dim=1)
            x = block(x, time_emb)

        features = self.out_proj(x)
        x = self.out_head(features)
        dir_mag_log_scale = self.dir_mag_scale_head(features) if self.dir_mag_scale_head is not None else None

        if self.upsampling:
            x = self.out_pool(x)
            if dir_mag_log_scale is not None:
                dir_mag_log_scale = self.out_pool(dir_mag_log_scale)

        alpha_out = torch.mean(x[:, -1, :], dim=1, keepdim=True)
        x_out = x[:, :-1, :]

        x_out = x_out[:, :, 1:-1]
        if dir_mag_log_scale is not None:
            log_scale_map = dir_mag_log_scale[:, :, 1:-1]
            log_scale = torch.mean(log_scale_map, dim=(1, 2), keepdim=True)
            log_scale = torch.clamp(
                log_scale,
                min=-self.dir_mag_log_scale_clip,
                max=self.dir_mag_log_scale_clip,
            )
            centered = 2.0 * x_out - 1.0
            flat_norm = torch.linalg.vector_norm(centered.flatten(1), dim=1).view(-1, 1, 1)
            flat_norm = torch.clamp(flat_norm, min=self.dir_mag_eps)
            unit_direction = centered / flat_norm
            # Zero-initialized log_scale makes this path identical to the legacy
            # delta head at initialization, while later gradients can adjust only
            # scalar magnitude without changing the direction field.
            target_norm = flat_norm.detach() * torch.exp(log_scale)
            x_out = 0.5 * (unit_direction * target_norm + 1.0)
        return x_out, alpha_out
