from __future__ import annotations
import torch
import torch.nn.functional as F


class DDPM:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=2e-2, device="cpu",
                 aoa_beta_start=1e-4, aoa_beta_end=0.26, aoa_loss_weight=1.0,
                 phase_weights=None, prediction_type="epsilon",
                 delta_mean=None, delta_std=None,
                 direction_loss_weight=0.0, log_mag_loss_weight=0.0,
                 waviness_weight_power=0.0, waviness_median=None, waviness_clip=(1.0, 6.0)):
        self.timesteps = int(timesteps)
        self.device = torch.device(device)
        self.betas = torch.linspace(beta_start, beta_end, self.timesteps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.aoa_betas = torch.linspace(aoa_beta_start, aoa_beta_end, self.timesteps, device=self.device)
        self.aoa_alphas = 1.0 - self.aoa_betas
        self.aoa_alpha_bars = torch.cumprod(self.aoa_alphas, dim=0)
        self.aoa_loss_weight = float(aoa_loss_weight)
        self.prediction_type = str(prediction_type)
        # ISW phase weighting: per-sample loss weight from trajectory position.
        # None / all-ones => plain (unweighted) MSE.
        if phase_weights is None or all(abs(w - 1.0) < 1e-9 for w in phase_weights):
            self.phase_weights = None
        else:
            self.phase_weights = torch.tensor(list(phase_weights), dtype=torch.float32,
                                              device=self.device)
        # Raw-latent denormalization stats (needed only for the raw-space aux losses).
        self.delta_mean = (torch.as_tensor(delta_mean, dtype=torch.float32, device=self.device)
                           if delta_mean is not None else None)
        self.delta_std = (torch.as_tensor(delta_std, dtype=torch.float32, device=self.device)
                          if delta_std is not None else None)
        self.direction_loss_weight = float(direction_loss_weight)
        self.log_mag_loss_weight = float(log_mag_loss_weight)
        self.waviness_weight_power = float(waviness_weight_power)
        self.waviness_median = float(waviness_median) if waviness_median else None
        self.waviness_clip = tuple(waviness_clip)

    def _phase_weight(self, progress: torch.Tensor) -> torch.Tensor:
        """Map trajectory position in [0,1) to its phase-bin weight."""
        p = progress.reshape(-1).clamp(0.0, 1.0 - 1e-6)
        n = self.phase_weights.shape[0]
        idx = (p * n).long().clamp(0, n - 1)
        return self.phase_weights[idx]

    def _sample_weight(self, batch):
        """Combined per-sample loss weight: ISW phase weight x waviness reweight.
        Returns None if neither is active (=> plain mean)."""
        w = None
        if self.phase_weights is not None and "progress" in batch:
            w = self._phase_weight(batch["progress"])
        if self.waviness_weight_power > 0.0 and self.waviness_median and "waviness" in batch:
            wav = batch["waviness"].reshape(-1)
            ww = torch.clamp((wav / self.waviness_median) ** self.waviness_weight_power,
                             self.waviness_clip[0], self.waviness_clip[1])
            w = ww if w is None else w * ww
        return w

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        if noise is None:
            noise = torch.randn_like(x0)
        a_bar = self.alpha_bars[t].view(-1, 1, 1)
        return torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise, noise

    def q_sample_aoa(self, alpha0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        if noise is None:
            noise = torch.randn_like(alpha0)
        a_bar = self.aoa_alpha_bars[t].view(-1, 1)
        return torch.sqrt(a_bar) * alpha0 + torch.sqrt(1.0 - a_bar) * noise, noise

    def _x0_from_out(self, out, x_t, a_bar):
        """Recover the clean delta (x0) from the model output, given alpha_bar
        (broadcastable). x0-mode: the output *is* x0. epsilon-mode: closed form."""
        if self.prediction_type == "x0":
            return out
        return (x_t - torch.sqrt(1.0 - a_bar) * out) / torch.sqrt(torch.clamp(a_bar, min=1e-8))

    def _eps_from_out(self, out, x_t, a_bar):
        """Recover the noise (epsilon) from the model output, given alpha_bar."""
        if self.prediction_type == "x0":
            return (x_t - torch.sqrt(a_bar) * out) / torch.sqrt(torch.clamp(1.0 - a_bar, min=1e-8))
        return out

    def loss(self, model, batch):
        x0 = batch["delta"]
        alpha0 = batch["alpha"]
        b = x0.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device=x0.device).long()
        x_t, noise = self.q_sample(x0, t)
        alpha_t, alpha_noise = self.q_sample_aoa(alpha0, t)
        out, alpha_out = model(x_t, batch["grad"], batch["z_current"], batch["c"], alpha_t, t)
        target = x0 if self.prediction_type == "x0" else noise
        alpha_target = alpha0 if self.prediction_type == "x0" else alpha_noise

        # base per-sample loss (epsilon- or x0-MSE), optionally reweighted (ISW x waviness)
        per_sample = ((out - target) ** 2).flatten(1).mean(dim=1)
        per_sample_aoa = ((alpha_out - alpha_target) ** 2).flatten(1).mean(dim=1)
        w = self._sample_weight(batch)
        total = self._reduce(per_sample, w)
        total = total + self.aoa_loss_weight * self._reduce(per_sample_aoa, w)

        # raw-space auxiliary losses (direction / log-magnitude) on the predicted x0
        if (self.direction_loss_weight > 0.0 or self.log_mag_loss_weight > 0.0) \
                and self.delta_mean is not None and self.delta_std is not None:
            a_bar = self.alpha_bars[t].view(-1, 1, 1)
            x0_pred = self._x0_from_out(out, x_t, a_bar)
            pr = (x0_pred * self.delta_std + self.delta_mean).flatten(1)   # raw latent delta
            tr = (x0 * self.delta_std + self.delta_mean).flatten(1)
            if self.direction_loss_weight > 0.0:
                d_per = 1.0 - F.cosine_similarity(pr, tr, dim=1, eps=1e-8)
                total = total + self.direction_loss_weight * self._reduce(d_per, w)
            if self.log_mag_loss_weight > 0.0:
                lm = (torch.log((pr.norm(dim=1) + 1e-6) / (tr.norm(dim=1) + 1e-6)).clamp(-5.0, 5.0)) ** 2
                total = total + self.log_mag_loss_weight * self._reduce(lm, w)
        return total

    @staticmethod
    def _reduce(per_sample, w):
        if w is None:
            return per_sample.mean()
        return (w * per_sample).sum() / torch.clamp(w.sum(), min=1e-8)

    @torch.no_grad()
    def sample_joint(self, model, shape, grad, z_current, c, alpha_shape=None):
        x = torch.randn(shape, device=self.device)
        if alpha_shape is None:
            alpha_shape = (shape[0], 1)
        alpha = torch.randn(alpha_shape, device=self.device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            out, alpha_out = model(x, grad, z_current, c, alpha, t)
            beta = self.betas[i]
            alpha_i = self.alphas[i]
            alpha_bar = self.alpha_bars[i]
            eps = self._eps_from_out(out, x, alpha_bar)
            x = (1.0 / torch.sqrt(alpha_i)) * (x - (beta / torch.sqrt(1.0 - alpha_bar)) * eps)
            beta_aoa = self.aoa_betas[i]
            alpha_i_aoa = self.aoa_alphas[i]
            alpha_bar_aoa = self.aoa_alpha_bars[i]
            eps_aoa = self._eps_from_out(alpha_out, alpha, alpha_bar_aoa)
            alpha = (1.0 / torch.sqrt(alpha_i_aoa)) * (
                alpha - (beta_aoa / torch.sqrt(1.0 - alpha_bar_aoa)) * eps_aoa
            )
            if i > 0:
                x = x + torch.sqrt(beta) * torch.randn_like(x)
                alpha = alpha + torch.sqrt(beta_aoa) * torch.randn_like(alpha)
        return x, alpha

    @torch.no_grad()
    def sample(self, model, shape, grad, z_current, c, alpha):
        delta, _ = self.sample_joint(model, shape, grad, z_current, c, alpha_shape=alpha.shape)
        return delta

    @torch.no_grad()
    def ddim_sample_joint(self, model, shape, grad, z_current, c, alpha_shape=None, num_steps=5, eta=0.0):
        """Deterministic (eta=0) DDIM sampling on a sub-sequence of `num_steps`
        timesteps — far fewer model calls and no per-step injected noise, so the
        single-shot estimate is much less variable than ancestral DDPM."""
        x = torch.randn(shape, device=self.device)
        if alpha_shape is None:
            alpha_shape = (shape[0], 1)
        alpha = torch.randn(alpha_shape, device=self.device)
        seq = torch.linspace(self.timesteps - 1, 0, int(num_steps) + 1).round().long().to(self.device)
        for i in range(int(num_steps)):
            t = int(seq[i].item())
            t_prev = int(seq[i + 1].item())
            tt = torch.full((shape[0],), t, device=self.device, dtype=torch.long)
            out, alpha_out = model(x, grad, z_current, c, alpha, tt)
            a_bar = self.alpha_bars[t]
            a_bar_prev = self.alpha_bars[t_prev]
            x0 = self._x0_from_out(out, x, a_bar)
            eps = self._eps_from_out(out, x, a_bar)
            a_bar_aoa = self.aoa_alpha_bars[t]
            a_bar_prev_aoa = self.aoa_alpha_bars[t_prev]
            alpha0 = self._x0_from_out(alpha_out, alpha, a_bar_aoa)
            eps_aoa = self._eps_from_out(alpha_out, alpha, a_bar_aoa)
            if eta > 0.0 and t_prev > 0:
                sigma = eta * torch.sqrt((1.0 - a_bar_prev) / (1.0 - a_bar) * (1.0 - a_bar / a_bar_prev))
                x = (torch.sqrt(a_bar_prev) * x0
                     + torch.sqrt(torch.clamp(1.0 - a_bar_prev - sigma ** 2, min=0.0)) * eps
                     + sigma * torch.randn_like(x))
                sigma_aoa = eta * torch.sqrt((1.0 - a_bar_prev_aoa) / (1.0 - a_bar_aoa) * (1.0 - a_bar_aoa / a_bar_prev_aoa))
                alpha = (torch.sqrt(a_bar_prev_aoa) * alpha0
                         + torch.sqrt(torch.clamp(1.0 - a_bar_prev_aoa - sigma_aoa ** 2, min=0.0)) * eps_aoa
                         + sigma_aoa * torch.randn_like(alpha))
            else:
                x = torch.sqrt(a_bar_prev) * x0 + torch.sqrt(torch.clamp(1.0 - a_bar_prev, min=0.0)) * eps
                alpha = (torch.sqrt(a_bar_prev_aoa) * alpha0
                         + torch.sqrt(torch.clamp(1.0 - a_bar_prev_aoa, min=0.0)) * eps_aoa)
        return x, alpha

    @torch.no_grad()
    def ddim_sample(self, model, shape, grad, z_current, c, alpha, num_steps=5, eta=0.0):
        delta, _ = self.ddim_sample_joint(model, shape, grad, z_current, c, alpha_shape=alpha.shape,
                                          num_steps=num_steps, eta=eta)
        return delta
