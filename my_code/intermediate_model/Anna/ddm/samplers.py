"""
Sampling and diffusion utilities used by the active `model_a` pipeline.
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

    def forward_diffusion_sample(self, x_0, t, device="cpu", noise_std=1.0):
        #take random noise and add it to x_0 according to the diffusion schedule at step t
        noise = torch.randn_like(x_0).to(device) * float(noise_std)
        sqrt_alphas_cumprod_t = get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return (
            sqrt_alphas_cumprod_t.to(device) * x_0.to(device) + sqrt_one_minus_alphas_cumprod_t.to(device) * noise.to(device),
            noise.to(device),
        )

    def diffusion_step_sample(self, noise_pred, x_noisy, t, device="cpu"):
        betas_t = get_index_from_list(self.betas, t, x_noisy.shape).to(device)
        sqrt_one_minus_alphas_cumprod_t = get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_noisy.shape).to(device)
        sqrt_recip_alphas_t = get_index_from_list(self.sqrt_recip_alphas, t, x_noisy.shape).to(device)
        model_mean = sqrt_recip_alphas_t * (x_noisy - betas_t * noise_pred / sqrt_one_minus_alphas_cumprod_t)
        posterior_variance_t = get_index_from_list(self.posterior_variance, t, x_noisy.shape).to(device)
        return model_mean + torch.sqrt(posterior_variance_t) * noise_pred


class BaselineSampler_AoA:
    def __init__(self, T, start_x, end_x, start_alpha, end_alpha, noise_std_x=1.0, noise_std_alpha=1.0):
        betas_x = beta_schedule(T=T, start=start_x, end=end_x, scale=1.0, cosine=False, exp_biasing=False, exp_bias_factor=1.0)
        betas_aoa = beta_schedule(T=T, start=start_alpha, end=end_alpha, scale=1.0, cosine=False, exp_biasing=False, exp_bias_factor=1.0)
        self.schedule_x = DiffusionSchedule(T, betas_x)
        self.schedule_AoA = DiffusionSchedule(T, betas_aoa)
        self.T = T
        self.noise_std_x = float(noise_std_x)
        self.noise_std_alpha = float(noise_std_alpha)

    def lossfn_builder(
        self,
        weights=[1.0, 1.0],
        apply_reg=False,
        reg_factor=0.1,
        reg_exp=20,
        punish_tail_crossing=False,
        loss_type="mse",
        huber_delta=1.0,
    ):
        def base_loss(pred, target):
            if loss_type == "huber":
                return F.huber_loss(pred, target, delta=huber_delta)
            return F.mse_loss(pred, target)

        def lossfn(x_noisy, x_noise, x_noise_pred, alpha_noise, alpha_noise_pred, t, bae_model, return_components=False):
            x_denoised = self.schedule_x.diffusion_step_sample(x_noise_pred, x_noisy, t, x_noisy.device)
            mean_reg = torch.tensor(0.0, device=x_noisy.device)

            if apply_reg or punish_tail_crossing:
                x_decoded = bae_model.decode_z(
                    x_denoised,
                    z_ae_mode=True,
                    denormalize_output=True,
                    normalized_data=False,
                )[0]

                if apply_reg:
                    mean_reg = (
                        torch.norm((x_decoded[:, 1:, 1:] - x_decoded[:, 1:, :-1]), dim=1)
                        * torch.exp(-reg_exp * (t.unsqueeze(-1) / self.T))
                    ).mean()

                if punish_tail_crossing:
                    y_diff = x_decoded[:, 1, 1:int(x_decoded.shape[2] / 8)] - torch.flip(x_decoded, [2])[:, 1, 1:int(x_decoded.shape[2] / 8)]
                    y_diff_loss = torch.where(y_diff < 0, torch.pow(y_diff, 2), torch.zeros_like(y_diff)).mean(axis=1)
                    y_diff_loss = torch.where(t < 0.25 * self.T, y_diff_loss, torch.zeros_like(y_diff_loss)).mean()
                    mean_reg += y_diff_loss

            loss_x = base_loss(x_noise_pred, x_noise)
            loss_alpha = base_loss(alpha_noise_pred, alpha_noise)
            reg_term = reg_factor * mean_reg
            total_loss = weights[0] * loss_x + weights[1] * loss_alpha + reg_term
            if return_components:
                return total_loss, loss_x, loss_alpha, reg_term
            return total_loss

        return lossfn

    def sample_timestep(self, model, x, alpha, c, x0, t, t_mask=None):
        with torch.no_grad():
            betas_x_t = get_index_from_list(self.schedule_x.betas, t, x.shape)
            sqrt_one_minus_alphas_cumprod_x_t = get_index_from_list(self.schedule_x.sqrt_one_minus_alphas_cumprod, t, x.shape)
            sqrt_recip_alphas_x_t = get_index_from_list(self.schedule_x.sqrt_recip_alphas, t, x.shape)

            betas_aoa_t = get_index_from_list(self.schedule_AoA.betas, t, alpha.shape)
            sqrt_one_minus_alphas_cumprod_aoa_t = get_index_from_list(self.schedule_AoA.sqrt_one_minus_alphas_cumprod, t, alpha.shape)
            sqrt_recip_alphas_aoa_t = get_index_from_list(self.schedule_AoA.sqrt_recip_alphas, t, alpha.shape)

            x_pred, alpha_pred = model.infer(x, alpha, c, x0, t)
            model_mean_x = sqrt_recip_alphas_x_t * (x - betas_x_t * x_pred / sqrt_one_minus_alphas_cumprod_x_t)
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

    def sample_airfoil(self, model, noise_x: torch.Tensor, noise_alpha: torch.Tensor, c: torch.Tensor, x0: torch.Tensor, T=None):
        if T is None:
            T = self.T
        device = noise_x.device
        gen_airfoil_latent = noise_x.detach().clone().to(device)
        gen_alpha = noise_alpha.detach().clone().to(device)
        batch_size = gen_airfoil_latent.shape[0]

        with torch.no_grad():
            for i in range(0, T)[::-1]:
                t = torch.full((batch_size,), i, device=device, dtype=torch.long)
                gen_airfoil_latent, gen_alpha = self.sample_timestep(model, gen_airfoil_latent, gen_alpha, c, x0, t, t_mask=None)

        return gen_airfoil_latent, gen_alpha
