from __future__ import annotations
import torch
import torch.nn.functional as F


class DDPM:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=2e-2, device="cpu"):
        self.timesteps = int(timesteps)
        self.device = torch.device(device)
        self.betas = torch.linspace(beta_start, beta_end, self.timesteps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        if noise is None:
            noise = torch.randn_like(x0)
        a_bar = self.alpha_bars[t].view(-1, 1, 1)
        return torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise, noise

    def loss(self, model, batch):
        x0 = batch["delta"]
        b = x0.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device=x0.device).long()
        x_t, noise = self.q_sample(x0, t)
        pred = model(x_t, batch["grad"], batch["z_current"], batch["c"], batch["alpha"], t)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample(self, model, shape, grad, z_current, c, alpha):
        x = torch.randn(shape, device=self.device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            eps = model(x, grad, z_current, c, alpha, t)
            beta = self.betas[i]
            alpha_i = self.alphas[i]
            alpha_bar = self.alpha_bars[i]
            x = (1.0 / torch.sqrt(alpha_i)) * (x - (beta / torch.sqrt(1.0 - alpha_bar)) * eps)
            if i > 0:
                x = x + torch.sqrt(beta) * torch.randn_like(x)
        return x

    @torch.no_grad()
    def ddim_sample(self, model, shape, grad, z_current, c, alpha, num_steps=5, eta=0.0):
        """Deterministic (eta=0) DDIM sampling on a sub-sequence of `num_steps`
        timesteps — far fewer model calls and no per-step injected noise, so the
        single-shot estimate is much less variable than ancestral DDPM."""
        x = torch.randn(shape, device=self.device)
        seq = torch.linspace(self.timesteps - 1, 0, int(num_steps) + 1).round().long().to(self.device)
        for i in range(int(num_steps)):
            t = int(seq[i].item())
            t_prev = int(seq[i + 1].item())
            tt = torch.full((shape[0],), t, device=self.device, dtype=torch.long)
            eps = model(x, grad, z_current, c, alpha, tt)
            a_bar = self.alpha_bars[t]
            a_bar_prev = self.alpha_bars[t_prev]
            x0 = (x - torch.sqrt(1.0 - a_bar) * eps) / torch.sqrt(a_bar)
            if eta > 0.0 and t_prev > 0:
                sigma = eta * torch.sqrt((1.0 - a_bar_prev) / (1.0 - a_bar) * (1.0 - a_bar / a_bar_prev))
                x = (torch.sqrt(a_bar_prev) * x0
                     + torch.sqrt(torch.clamp(1.0 - a_bar_prev - sigma ** 2, min=0.0)) * eps
                     + sigma * torch.randn_like(x))
            else:
                x = torch.sqrt(a_bar_prev) * x0 + torch.sqrt(torch.clamp(1.0 - a_bar_prev, min=0.0)) * eps
        return x
