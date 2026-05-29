import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


class SimpleDiffusionSchedule:
    def __init__(self, T, gamma_start, gamma_end, device="cpu"):
        self.T = T
        self.device = device
        self.gammas = torch.linspace(gamma_start, gamma_end, T, device=device)
        self.alphas = 1.0 - self.gammas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def get(self, vals, t, x_shape):
        out = vals[t]
        return out.view(-1, *([1] * (len(x_shape) - 1)))

    def forward_diffusion_sample(self, x0, t):
        noise = torch.randn_like(x0)
        alpha_bar_t = self.get(self.alpha_bars, t, x0.shape)
        xt = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise
        return xt, noise


class SimpleSampler_AoA:
    def __init__(
        self,
        T,
        start_x=1e-5,
        end_x=5e-3,
        start_alpha=1e-5,
        end_alpha=5e-3,
        device="cpu",
    ):
        self.T = T
        self.device = device
        self.schedule_x = SimpleDiffusionSchedule(T, start_x, end_x, device=device)
        self.schedule_alpha = SimpleDiffusionSchedule(T, start_alpha, end_alpha, device=device)

    def loss(
        self,
        x_noise,
        x_noise_pred,
        alpha_noise,
        alpha_noise_pred,
        weight_x=1.0,
        weight_alpha=0.25,
        return_components=False,
    ):
        loss_x = F.mse_loss(x_noise_pred, x_noise)
        loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
        total = weight_x * loss_x + weight_alpha * loss_alpha
        if return_components:
            return total, loss_x, loss_alpha
        return total

    @torch.no_grad()
    def sample(self, model, x0_cond, c, alpha_start=None, snapshot_steps=None, return_snapshots=False):
        B = x0_cond.shape[0]
        device = x0_cond.device

        snapshots = {} if return_snapshots else None
        snapshot_steps = set(snapshot_steps or []) if return_snapshots else set()

        x = torch.randn_like(x0_cond)
        alpha = torch.randn(B, 1, device=device) if alpha_start is None else alpha_start.clone()

        if return_snapshots and (self.T - 1) in snapshot_steps:
            snapshots[self.T - 1] = {"x": x.clone(), "alpha": alpha.clone()}

        for i in reversed(range(self.T)):
            t = torch.full((B,), i, device=device, dtype=torch.long)
            x_noise_pred, alpha_noise_pred = model(x, alpha, c, x0_cond, t)

            gamma_t_x = self.schedule_x.get(self.schedule_x.gammas, t, x.shape)
            alpha_t_x = self.schedule_x.get(self.schedule_x.alphas, t, x.shape)
            alpha_bar_t_x = self.schedule_x.get(self.schedule_x.alpha_bars, t, x.shape)
            z_x = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
            x = (1.0 / torch.sqrt(alpha_t_x)) * (
                x - (gamma_t_x / torch.sqrt(1.0 - alpha_bar_t_x)) * x_noise_pred
            ) + torch.sqrt(gamma_t_x) * z_x

            gamma_t_a = self.schedule_alpha.get(self.schedule_alpha.gammas, t, alpha.shape)
            alpha_t_a = self.schedule_alpha.get(self.schedule_alpha.alphas, t, alpha.shape)
            alpha_bar_t_a = self.schedule_alpha.get(self.schedule_alpha.alpha_bars, t, alpha.shape)
            z_a = torch.randn_like(alpha) if i > 0 else torch.zeros_like(alpha)
            alpha = (1.0 / torch.sqrt(alpha_t_a)) * (
                alpha - (gamma_t_a / torch.sqrt(1.0 - alpha_bar_t_a)) * alpha_noise_pred
            ) + torch.sqrt(gamma_t_a) * z_a

            if return_snapshots and i in snapshot_steps:
                snapshots[i] = {"x": x.clone(), "alpha": alpha.clone()}

        if return_snapshots:
            return x, alpha, snapshots
        return x, alpha


class SimpleSampler_AoA_a(SimpleSampler_AoA):
    pass


class SimpleSampler_B:
    def __init__(
        self,
        T,
        start_x=1e-5,
        end_x=5e-3,
        device="cpu",
    ):
        self.T = T
        self.device = device
        self.schedule = SimpleDiffusionSchedule(T, start_x, end_x, device=device)

    @torch.no_grad()
    def sample(self, model, x_curr, c, snapshot_steps=None, return_snapshots=False):
        B = x_curr.shape[0]
        device = x_curr.device
        x = torch.randn_like(x_curr)

        snapshots = {} if return_snapshots else None
        snapshot_steps = set(snapshot_steps or []) if return_snapshots else set()

        if return_snapshots and (self.T - 1) in snapshot_steps:
            snapshots[self.T - 1] = x.clone()

        for i in reversed(range(self.T)):
            t = torch.full((B,), i, device=device, dtype=torch.long)
            x_noise_pred = model(x, c, x_curr, t)

            gamma_t = self.schedule.get(self.schedule.gammas, t, x.shape)
            alpha_t = self.schedule.get(self.schedule.alphas, t, x.shape)
            alpha_bar_t = self.schedule.get(self.schedule.alpha_bars, t, x.shape)
            z = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
            x = (1.0 / torch.sqrt(alpha_t)) * (
                x - (gamma_t / torch.sqrt(1.0 - alpha_bar_t)) * x_noise_pred
            ) + torch.sqrt(gamma_t) * z

            if return_snapshots and i in snapshot_steps:
                snapshots[i] = x.clone()

        if return_snapshots:
            return x, snapshots
        return x
