import torch
import torch.nn.functional as F


class SimpleDiffusionScheduleND:
    def __init__(self, T, gamma_start, gamma_end, device="cpu", noise_std=1.0):
        self.T = T
        self.device = device
        self.noise_std = float(noise_std)
        self.gammas = torch.linspace(gamma_start, gamma_end, T, device=device)
        self.alphas = 1.0 - self.gammas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def get(self, vals, t, x_shape):
        out = vals[t]
        return out.view(-1, *([1] * (len(x_shape) - 1)))

    def forward_diffusion_sample(self, x0, t):
        noise = self.noise_std * torch.randn_like(x0)
        alpha_bar_t = self.get(self.alpha_bars, t, x0.shape)
        xt = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise
        return xt, noise


class SpatialSampler_AoA_a_new:
    def __init__(
        self,
        T,
        start_x=1e-4,
        end_x=6e-3,
        start_alpha=1e-5,
        end_alpha=1.5e-3,
        noise_std_x=1.0,
        noise_std_alpha=1.0,
        device="cpu",
    ):
        self.T = T
        self.device = device
        self.noise_std_x = float(noise_std_x)
        self.noise_std_alpha = float(noise_std_alpha)
        self.schedule_x = SimpleDiffusionScheduleND(T, start_x, end_x, device=device, noise_std=noise_std_x)
        self.schedule_alpha = SimpleDiffusionScheduleND(T, start_alpha, end_alpha, device=device, noise_std=noise_std_alpha)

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
    def sample(
        self,
        model,
        x0_cond,
        c,
        alpha_start=None,
        snapshot_steps=None,
        return_snapshots=False,
        debug=False,
        debug_label="",
        debug_steps=None,
        guidance_scale=1.0,
    ):
        batch_size = x0_cond.shape[0]
        device = x0_cond.device

        snapshots = {} if return_snapshots else None
        snapshot_steps = set(snapshot_steps or []) if return_snapshots else set()
        debug_steps = set(debug_steps or []) if debug else set()
        if debug and not debug_steps:
            debug_steps = {self.T - 1, max(0, self.T // 2), max(0, self.T // 5), 0}

        # Match the training distribution at t=T-1: x_{T-1} contains a small residual signal
        # term (sqrt(alpha_bar_{T-1}) * x_0) plus noise of std sqrt(1 - alpha_bar_{T-1}) * noise_std.
        # Starting from `noise_std * randn` would over-estimate variance by ~sqrt(1/(1-alpha_bar)),
        # which the model has never seen — small with this schedule, but unambiguously wrong.
        t_last = torch.full((batch_size,), self.T - 1, device=device, dtype=torch.long)
        alpha_bar_last_x = self.schedule_x.get(self.schedule_x.alpha_bars, t_last, x0_cond.shape)
        x = torch.sqrt(1.0 - alpha_bar_last_x) * self.noise_std_x * torch.randn_like(x0_cond)

        if alpha_start is None:
            alpha_bar_last_a = self.schedule_alpha.get(
                self.schedule_alpha.alpha_bars, t_last, (batch_size, 1)
            )
            alpha = (
                torch.sqrt(1.0 - alpha_bar_last_a)
                * self.noise_std_alpha
                * torch.randn(batch_size, 1, device=device)
            )
        else:
            alpha = alpha_start.clone()

        if debug:
            prefix = f"{debug_label} " if debug_label else ""
            print(
                f"{prefix}sampler_init "
                f"x={torch.norm(x).item():.6e} "
                f"alpha={torch.norm(alpha).item():.6e} "
                f"x0_cond={torch.norm(x0_cond).item():.6e}"
            )

        if return_snapshots and (self.T - 1) in snapshot_steps:
            snapshots[self.T - 1] = {"x": x.clone(), "alpha": alpha.clone()}

        for i in reversed(range(self.T)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            if guidance_scale != 1.0:
                x0_pred_cond, alpha_noise_pred_cond = model(x, alpha, c, x0_cond, t)
                c_zero = torch.zeros_like(c)
                x0_pred_uncond, alpha_noise_pred_uncond = model(x, alpha, c_zero, x0_cond, t)
                x0_pred = x0_pred_uncond + guidance_scale * (x0_pred_cond - x0_pred_uncond)
                alpha_noise_pred = alpha_noise_pred_uncond + guidance_scale * (alpha_noise_pred_cond - alpha_noise_pred_uncond)
            else:
                x0_pred, alpha_noise_pred = model(x, alpha, c, x0_cond, t)

            gamma_t_x = self.schedule_x.get(self.schedule_x.gammas, t, x.shape)
            alpha_t_x = self.schedule_x.get(self.schedule_x.alphas, t, x.shape)
            alpha_bar_t_x = self.schedule_x.get(self.schedule_x.alpha_bars, t, x.shape)
            # x_0-parameterization: convert predicted clean signal back to an implicit noise
            # estimate so we can reuse the standard DDPM eps reverse step.
            implicit_noise_x = (x - torch.sqrt(alpha_bar_t_x) * x0_pred) / torch.sqrt(
                torch.clamp(1.0 - alpha_bar_t_x, min=1e-8)
            )
            z_x = self.noise_std_x * torch.randn_like(x) if i > 0 else torch.zeros_like(x)
            x = (1.0 / torch.sqrt(alpha_t_x)) * (
                x - (gamma_t_x / torch.sqrt(1.0 - alpha_bar_t_x)) * implicit_noise_x
            ) + torch.sqrt(gamma_t_x) * z_x

            # alpha branch is still trained as a noise-prediction head — leave the formula intact.
            gamma_t_a = self.schedule_alpha.get(self.schedule_alpha.gammas, t, alpha.shape)
            alpha_t_a = self.schedule_alpha.get(self.schedule_alpha.alphas, t, alpha.shape)
            alpha_bar_t_a = self.schedule_alpha.get(self.schedule_alpha.alpha_bars, t, alpha.shape)
            z_a = self.noise_std_alpha * torch.randn_like(alpha) if i > 0 else torch.zeros_like(alpha)
            alpha = (1.0 / torch.sqrt(alpha_t_a)) * (
                alpha - (gamma_t_a / torch.sqrt(1.0 - alpha_bar_t_a)) * alpha_noise_pred
            ) + torch.sqrt(gamma_t_a) * z_a

            if debug and i in debug_steps:
                prefix = f"{debug_label} " if debug_label else ""
                print(
                    f"{prefix}sampler_t={i} "
                    f"x={torch.norm(x).item():.6e} "
                    f"x0_pred={torch.norm(x0_pred).item():.6e} "
                    f"alpha={torch.norm(alpha).item():.6e} "
                    f"alpha_noise_pred={torch.norm(alpha_noise_pred).item():.6e}"
                )

            if return_snapshots and i in snapshot_steps:
                snapshots[i] = {"x": x.clone(), "alpha": alpha.clone()}

        if return_snapshots:
            return x, alpha, snapshots
        return x, alpha

    @torch.no_grad()
    def sample_from_state(
        self,
        model,
        x_start,
        x0_cond,
        c,
        start_t,
        alpha_start=None,
        snapshot_steps=None,
        return_snapshots=False,
    ):
        batch_size = x0_cond.shape[0]
        device = x0_cond.device

        x = x_start.clone()
        if alpha_start is None:
            alpha = torch.zeros(batch_size, 1, device=device)
        else:
            alpha = alpha_start.clone()

        snapshots = {} if return_snapshots else None
        snapshot_steps = set(snapshot_steps or []) if return_snapshots else set()
        start_t = int(start_t)

        if return_snapshots and start_t in snapshot_steps:
            snapshots[start_t] = {"x": x.clone(), "alpha": alpha.clone()}

        for i in reversed(range(start_t + 1)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x0_pred, alpha_noise_pred = model(x, alpha, c, x0_cond, t)

            gamma_t_x = self.schedule_x.get(self.schedule_x.gammas, t, x.shape)
            alpha_t_x = self.schedule_x.get(self.schedule_x.alphas, t, x.shape)
            alpha_bar_t_x = self.schedule_x.get(self.schedule_x.alpha_bars, t, x.shape)
            implicit_noise_x = (x - torch.sqrt(alpha_bar_t_x) * x0_pred) / torch.sqrt(
                torch.clamp(1.0 - alpha_bar_t_x, min=1e-8)
            )
            z_x = self.noise_std_x * torch.randn_like(x) if i > 0 else torch.zeros_like(x)
            x = (1.0 / torch.sqrt(alpha_t_x)) * (
                x - (gamma_t_x / torch.sqrt(1.0 - alpha_bar_t_x)) * implicit_noise_x
            ) + torch.sqrt(gamma_t_x) * z_x

            gamma_t_a = self.schedule_alpha.get(self.schedule_alpha.gammas, t, alpha.shape)
            alpha_t_a = self.schedule_alpha.get(self.schedule_alpha.alphas, t, alpha.shape)
            alpha_bar_t_a = self.schedule_alpha.get(self.schedule_alpha.alpha_bars, t, alpha.shape)
            z_a = self.noise_std_alpha * torch.randn_like(alpha) if i > 0 else torch.zeros_like(alpha)
            alpha = (1.0 / torch.sqrt(alpha_t_a)) * (
                alpha - (gamma_t_a / torch.sqrt(1.0 - alpha_bar_t_a)) * alpha_noise_pred
            ) + torch.sqrt(gamma_t_a) * z_a

            if return_snapshots and i in snapshot_steps:
                snapshots[i] = {"x": x.clone(), "alpha": alpha.clone()}

        if return_snapshots:
            return x, alpha, snapshots
        return x, alpha
