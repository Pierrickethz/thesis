"""DDPM sampling utilities for model_b_onestep.

Provides BaselineSampler_AoA: a joint (latent, AoA) DDPM sampler.
Training uses `schedule_x.forward_diffusion_sample` to noise the target;
inference uses `sample_airfoil` (full reverse chain) or `sample_timestep` (one reverse step).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F


def beta_schedule(T, start=1e-4, end=0.02, scale=1.0, cosine=False, exp_biasing=False, exp_bias_factor=1):
    beta = torch.linspace(scale * start, scale * end, T)
    if cosine:
        beta = []
        a_func = lambda t_val: math.cos((t_val + 0.008) / 1.008 * np.pi / 2) ** 2
        for i in range(T):
            t1 = i / T
            t2 = (i + 1) / T
            beta.append(min(1 - a_func(t2) / a_func(t1), 0.999))
        beta = torch.tensor(beta)
    if exp_biasing:
        beta = torch.flip(torch.exp(-exp_bias_factor * torch.linspace(0, 1, T)), dims=[0]) * beta
    return beta


def get_index_from_list(vals, t, x_shape):
    batch_size = t.shape[0]
    vals = vals.to(t.device)
    out = vals.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


class DiffusionSchedule:
    def __init__(self, T, betas):
        self.T = T
        self.betas = betas
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        # x0-prediction posterior coefficients (Ho et al. 2020 Eq. 7):
        #   μ_θ = coef_x0(t) * x0_pred + coef_xt(t) * x_t
        self.sqrt_alphas_cumprod_prev = torch.sqrt(self.alphas_cumprod_prev)
        self.coef_x0 = self.sqrt_alphas_cumprod_prev * self.betas / (1.0 - self.alphas_cumprod)
        self.coef_xt = torch.sqrt(self.alphas) * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

    def forward_diffusion_sample(self, x_0, t, device="cpu", noise_std=1.0):
        noise = torch.randn_like(x_0).to(device) * float(noise_std)
        sqrt_alphas_cumprod_t = get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return (
            sqrt_alphas_cumprod_t.to(device) * x_0.to(device) + sqrt_one_minus_alphas_cumprod_t.to(device) * noise.to(device),
            noise.to(device),
        )



class BaselineSampler_AoA:
    def __init__(self, T, start_x, end_x, start_alpha, end_alpha, noise_std_x=1.0, noise_std_alpha=1.0):
        betas_x = beta_schedule(T=T, start=start_x, end=end_x, scale=1.0, cosine=False, exp_biasing=False, exp_bias_factor=1.0)
        betas_aoa = beta_schedule(T=T, start=start_alpha, end=end_alpha, scale=1.0, cosine=False, exp_biasing=False, exp_bias_factor=1.0)
        self.schedule_x = DiffusionSchedule(T, betas_x)
        self.schedule_AoA = DiffusionSchedule(T, betas_aoa)
        self.T = T
        self.noise_std_x = float(noise_std_x)
        self.noise_std_alpha = float(noise_std_alpha)

    def sample_timestep(self, model, x, alpha, c, x0, t, t_mask=None, pred_mode="eps"):
        with torch.no_grad():
            betas_x_t = get_index_from_list(self.schedule_x.betas, t, x.shape)
            sqrt_one_minus_alphas_cumprod_x_t = get_index_from_list(self.schedule_x.sqrt_one_minus_alphas_cumprod, t, x.shape)
            sqrt_recip_alphas_x_t = get_index_from_list(self.schedule_x.sqrt_recip_alphas, t, x.shape)

            betas_aoa_t = get_index_from_list(self.schedule_AoA.betas, t, alpha.shape)
            sqrt_one_minus_alphas_cumprod_aoa_t = get_index_from_list(self.schedule_AoA.sqrt_one_minus_alphas_cumprod, t, alpha.shape)
            sqrt_recip_alphas_aoa_t = get_index_from_list(self.schedule_AoA.sqrt_recip_alphas, t, alpha.shape)

            x_pred, alpha_pred = model.infer(x, alpha, c, x0, t)

            if pred_mode == "x0":
                # x0-posterior: μ = coef_x0(t)*x0_pred + coef_xt(t)*x_t  (Ho et al. 2020 Eq. 7)
                coef_x0_t = get_index_from_list(self.schedule_x.coef_x0, t, x.shape)
                coef_xt_t = get_index_from_list(self.schedule_x.coef_xt, t, x.shape)
                model_mean_x = coef_x0_t * x_pred + coef_xt_t * x
            else:
                model_mean_x = sqrt_recip_alphas_x_t * (x - betas_x_t * x_pred / sqrt_one_minus_alphas_cumprod_x_t)

            # AoA always uses ε-prediction (separate output channel)
            model_mean_aoa = sqrt_recip_alphas_aoa_t * (alpha - betas_aoa_t * alpha_pred / sqrt_one_minus_alphas_cumprod_aoa_t)

            posterior_variance_x_t = get_index_from_list(self.schedule_x.posterior_variance, t, x.shape)
            posterior_variance_aoa_t = get_index_from_list(self.schedule_AoA.posterior_variance, t, alpha.shape)

            if t_mask is None:
                device = x.device
                t_mask_x = ((t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))).to(device)
                t_mask_aoa = ((t != 0).float().view(-1, *([1] * (len(alpha.shape) - 1)))).to(device)
            else:
                t_mask_x = t_mask
                t_mask_aoa = t_mask

            return (
                model_mean_x + torch.sqrt(posterior_variance_x_t) * (self.noise_std_x * torch.randn_like(x)) * t_mask_x,
                model_mean_aoa + torch.sqrt(posterior_variance_aoa_t) * (self.noise_std_alpha * torch.randn_like(alpha)) * t_mask_aoa,
            )

    def sample_airfoil(self, model, noise_x: torch.Tensor, noise_alpha: torch.Tensor, c: torch.Tensor, x0: torch.Tensor, T=None, pred_mode="eps"):
        if T is None:
            T = self.T
        device = noise_x.device
        gen_airfoil_latent = noise_x.detach().clone().to(device)
        gen_alpha = noise_alpha.detach().clone().to(device)
        batch_size = gen_airfoil_latent.shape[0]

        with torch.no_grad():
            for i in range(0, T)[::-1]:
                t = torch.full((batch_size,), i, device=device, dtype=torch.long)
                gen_airfoil_latent, gen_alpha = self.sample_timestep(model, gen_airfoil_latent, gen_alpha, c, x0, t, t_mask=None, pred_mode=pred_mode)

        return gen_airfoil_latent, gen_alpha
