"""" 
    File for the diffusion models utilities, such as the linear beta schedule and the forward diffusion sample.
    Contains:
        - beta_schedule
        

"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def beta_schedule(T, start=1e-4, end=0.02, scale= 1.0, cosine=False, exp_biasing=False, exp_bias_factor=1):
    """
    Returns a beta schedule (default: linear) for the diffusion model.
    Args:
        T: Number of timesteps
        start: Starting value of beta
        end: Ending value of beta
        scale: Scaling factor for beta
        cosine: Whether to use a cosine beta schedule
        exp_biasing: Whether to use exponential biasing
        exp_bias_factor: Exponential biasing factor
    """

    beta = torch.linspace(scale*start, scale*end, T)
    if cosine:
        beta = []
        a_func = lambda t_val: math.cos((t_val + 0.008) / 1.008 * np.pi / 2) ** 2
        for i in range(T):
            t1 = i / T
            t2 = (i + 1) / T
            beta.append(min(1 - a_func(t2) / a_func(t1), 0.999))
        
        beta = torch.tensor(beta)
    
    if exp_biasing:
        beta = (torch.flip(torch.exp(-exp_bias_factor*torch.linspace(0, 1, T)), dims=[0]))*beta

    return beta

def get_index_from_list(vals, t, x_shape):
    """ 
    Returns a specific index t of a passed list of values vals
    while considering the batch dimension.
    """
    batch_size = t.shape[0]
    out = vals.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

def get_modeled_index_from_list(vals, t, x_shape):
    """ 
    Returns a specific index t of a passed list of values vals
    while considering the batch dimension.
    """
    out = torch.gather(vals, 0, t.cpu().unsqueeze(-1).unsqueeze(-1)).to(t.device)
    return out

class DiffusionSchedule():
    # Precompute the sqrt alphas and sqrt one minus alphas
    def __init__(self, T, betas):
        self.T = T
        self.betas = betas
        self.alphas = (1. - self.betas)
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)

    def forward_diffusion_sample(self, x_0, t, device="cpu"):
        """ 
        Takes an image and a timestep as input and 
        returns the noisy version of it
        """
        noise = torch.randn_like(x_0).to(device)
        sqrt_alphas_cumprod_t = get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = get_index_from_list(
            self.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )

        # mean + variance
        return sqrt_alphas_cumprod_t.to(device) * x_0.to(device)\
        + sqrt_one_minus_alphas_cumprod_t.to(device) * noise.to(device), noise.to(device)

    def diffusion_step_sample(self, noise_pred, x_noisy,  t, device="cpu"):
        """ 
        Takes an image, noise and step; returns denoised image. 
        """
        betas_t = get_index_from_list(self.betas, t, x_noisy.shape).to(device)
        sqrt_one_minus_alphas_cumprod_t = get_index_from_list(
            self.sqrt_one_minus_alphas_cumprod, t, x_noisy.shape
        ).to(device)
        sqrt_recip_alphas_t = get_index_from_list(self.sqrt_recip_alphas, t, x_noisy.shape).to(device)
        model_mean = sqrt_recip_alphas_t * (
            x_noisy - betas_t * noise_pred / sqrt_one_minus_alphas_cumprod_t
        )
        posterior_variance_t = get_index_from_list(self.posterior_variance, t, x_noisy.shape).to(device)

        # mean + variance
        return (model_mean + torch.sqrt(posterior_variance_t) * noise_pred).to(device)

class ModeledDiffusionSchedule():
    # Precompute the sqrt alphas and sqrt one minus alphas
    def __init__(self, T, betas, special=False):
        self.T = T
        self.betas = betas
        self.alphas = (1. - self.betas)
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        if not special:
            ones_pad = torch.ones_like(self.alphas_cumprod[0,:,:])
            self.alphas_cumprod_prev = self.alphas_cumprod[:-1,:,:]
            self.alphas_cumprod_prev = torch.cat((ones_pad.unsqueeze(0), self.alphas_cumprod_prev), dim=0)
        else:
            gen_pad = torch.ones_like(self.alphas_cumprod[0,:,:]) * self.alphas_cumprod[0,:,:]
            self.alphas_cumprod_prev = self.alphas_cumprod[:-1,:,:]
            self.alphas_cumprod_prev = torch.cat((gen_pad.unsqueeze(0), self.alphas_cumprod_prev), dim=0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)

    def forward_diffusion_sample(self, x_0, t, device="cpu"):
        """ 
        Takes an image and a timestep as input and 
        returns the noisy version of it
        """
        noise = torch.randn_like(x_0).to(device)
        sqrt_alphas_cumprod_t = get_modeled_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = get_modeled_index_from_list(
            self.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )

        # mean + variance
        return sqrt_alphas_cumprod_t.to(device) * x_0.to(device)\
        + sqrt_one_minus_alphas_cumprod_t.to(device) * noise.to(device), noise.to(device)

    def diffusion_step_sample(self, noise_pred, x_noisy,  t, device="cpu"):
        """ 
        Takes an image, noise and step; returns denoised image. 
        """
        betas_t = get_modeled_index_from_list(self.betas, t, x_noisy.shape).to(device)
        sqrt_one_minus_alphas_cumprod_t = get_modeled_index_from_list(
            self.sqrt_one_minus_alphas_cumprod, t, x_noisy.shape
        ).to(device)
        sqrt_recip_alphas_t = get_modeled_index_from_list(self.sqrt_recip_alphas, t, x_noisy.shape).to(device)
        model_mean = sqrt_recip_alphas_t * (
            x_noisy - betas_t * noise_pred / sqrt_one_minus_alphas_cumprod_t
        )
        posterior_variance_t = get_modeled_index_from_list(self.posterior_variance, t, x_noisy.shape).to(device)

        # mean + variance
        return (model_mean + torch.sqrt(posterior_variance_t) * noise_pred).to(device)
    
class StandardDiffusionSampler(DiffusionSchedule):
    # Precompute the sqrt alphas and sqrt one minus alphas. Inherit from DiffusionSchedule
    def __init__(self, T, betas):
        super().__init__(T, betas)

    def lossfn_builder(self, reg_factor=0.1, device="cpu"):
        """
        Returns the loss function for the diffusion model.
        """
        def lossfn(x_noisy, noise, noise_pred, t):
            x_denoised = self.diffusion_step_sample(noise_pred, x_noisy, t, device)
            mean_reg = (torch.norm((x_denoised[:, 1:, 1:] - x_denoised[:, 1:, :-1]), dim=1).mean()*torch.exp(-20*(t/self.T))).mean()
            return F.mse_loss(noise_pred, noise) + reg_factor*mean_reg 
        
        return lossfn

    def sample_timestep(self, model, x, t, c=None, t_mask=None):
        """
        Calls the model to predict the noise in the image and returns 
        the denoised image. 
        Applies noise to this image, if we are not in the last step yet.
        """
        model.eval()
        with torch.no_grad():
            betas_t = get_index_from_list(self.betas, t, x.shape)
            sqrt_one_minus_alphas_cumprod_t = get_index_from_list(
                self.sqrt_one_minus_alphas_cumprod, t, x.shape
            )
            sqrt_recip_alphas_t = get_index_from_list(self.sqrt_recip_alphas, t, x.shape)
            
            # Call model (current image - noise prediction)

            if c is not None:
                model_mean = sqrt_recip_alphas_t * (
                    x - betas_t * model(x, t, c) / sqrt_one_minus_alphas_cumprod_t
                )
            else:
                model_mean = sqrt_recip_alphas_t * (
                    x - betas_t * model(x, t) / sqrt_one_minus_alphas_cumprod_t
                )

            posterior_variance_t = get_index_from_list(self.posterior_variance, t, x.shape)
            if t_mask is None:
                device = x.device
               
                t_mask = ((t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))).to(device) 
            
            return model_mean + torch.sqrt(posterior_variance_t) * torch.randn_like(x) * t_mask

class DiffusionSampler_AoA():
    # A modified version of the StandardDiffusionSampler class for the AoA model, but with a modified lossfn_builder and sample_timestep function;
    # Stores two betas: one for the AoA and one for the airfoil (x)
    def __init__(self, T, betas_x, betas_AoA, Modeled_diffusion=False, special=False):
        if Modeled_diffusion:
            schedule_x = ModeledDiffusionSchedule(T, betas_x,special=special)
        else:
            schedule_x = DiffusionSchedule(T, betas_x)
        schedule_AoA = DiffusionSchedule(T, betas_AoA)
        self.schedule_x = schedule_x
        self.schedule_AoA = schedule_AoA
        self.T = T
        self.Modeled_diffusion = Modeled_diffusion

    def lossfn_builder(self, weights = [1.0, 1.0], reg_factor=0.1, reg_exp=20, area_factor=1.0, area_exp=1.0, area_scale=10.0, traj_loss=False, traj_loss_weight=0.1, T=None, device="cpu"):
        """
        Returns the loss function for the diffusion model.
        weights: (x_weight, alpha_weight); list of weights for the loss function components
        reg_factor: regularization factor; imposes a penalty on poor decoded latent space representations
        reg_exp: time step decay factor for the regularization term (higher values means the term is applied less strongly to later (further from x0) time steps)
        """

        def lossfn(x_noisy, x_noise, x_noise_pred, alpha_noise, alpha_noise_pred, t, bae_model=None, 
                   area_param=None, area_mean_std=None, reverse_transform=None, return_components=False,
                   airfoil_traj=None, aoa_traj=None, traj_loss=traj_loss, n_points=20):
            x_denoised = self.schedule_x.diffusion_step_sample(x_noise_pred, x_noisy, t, device)
            x_decoded = bae_model.decode_z(x_denoised, z_ae_mode=True, denormalize_output=True,normalized_data=False)[0]
            # Punish the model if the first points are not above the corresponding last points
            # y_points = x_decoded[:,1,1:x_decoded.shape[2]-1].clone()
            # First 20 points of y_points:
            # y_points_upper = y_points[:,:n_points]
            # Last 20 points of y_points in reverse order:
            # y_points_lower = y_points[:,x_decoded.shape[2]-n_points-1:x_decoded.shape[2]-1].flip(dims=[1])
            # Get the difference between the two
            # y_diff = y_points_upper - y_points_lower
            # Now punish the model for any negative values in y_diff
            # mean_reg = (torch.where(y_diff < 0, -y_diff, torch.zeros_like(y_diff))*torch.exp(-reg_exp*(t.unsqueeze(-1)/self.T))).mean()
            # mean_reg = (torch.where(y_diff < 0, torch.abs(y_diff), torch.zeros_like(y_diff))).mean()


            mean_reg = (torch.norm((x_decoded[:, 1:, 1:] - x_decoded[:, 1:, :-1]), dim=1)*torch.exp(-reg_exp*(t.unsqueeze(-1)/self.T))).mean()
            
            if traj_loss:
                # Calculate the trajectory loss
                traj_loss = F.mse_loss(x_denoised, airfoil_traj)
                traj_loss += F.mse_loss(alpha_noise_pred, aoa_traj)
                traj_loss = traj_loss_weight*traj_loss

            if area_param is not None:
                # Calculate the area and compare it to the target area
                x_decoded = reverse_transform(x_denoised)
                x_decoded = bae_model.decode_z(x_denoised, z_ae_mode=True, denormalize_output=True,normalized_data=False)[0]
                # Shoelace formula for x and y coordinates
                area = 0.5*torch.abs(torch.sum(x_decoded[:,0,:-1]*x_decoded[:,1,1:],dim=1) - torch.sum(x_decoded[:,0,1:]*x_decoded[:,1,:-1],dim=1))
                
                # Un-Normalize the area
                area_param = area_param*area_mean_std[1] + area_mean_std[0]

                area = area_scale*area
                area_param = area_scale*area_param
                
                # Add loss if area predicted is larger than area, but not if it is smaller
                area_loss = torch.where(area < area_param, area_param - area, torch.zeros_like(area))
                area_loss = F.mse_loss(area_loss*torch.exp(-area_exp*(t*t/self.T)), torch.zeros_like(area_loss))

            if return_components:
                # Return the individual components of the loss function
                loss_x = F.mse_loss(x_noise_pred, x_noise)
                loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
                mean_reg = reg_factor*mean_reg
                if area_param is not None:
                    total_loss = weights[0]*loss_x + weights[1]*loss_alpha + mean_reg + area_factor*area_loss
                    return total_loss, loss_x, loss_alpha, mean_reg, area_loss
                else:
                    total_loss = weights[0]*loss_x + weights[1]*loss_alpha + mean_reg 
                    if traj_loss:
                        total_loss += traj_loss
                    return total_loss, loss_x, loss_alpha, mean_reg
            else:
                total_loss = weights[0]*F.mse_loss(x_noise_pred, x_noise) + weights[1]*F.mse_loss(alpha_noise_pred, alpha_noise) + reg_factor*mean_reg
                if area_param is not None:
                    total_loss += area_factor*area_loss
                if traj_loss:
                    total_loss += traj_loss
                return total_loss
        
        return lossfn
    
    def sample_timestep(self, model, x, t, alpha, c=None, t_mask=None, airfoil_init=None, airfoil_traj=None, aoa_traj=None, cfg_scale=None, cfg_conds=None):
        """
        Calls the model to predict the noise in the image and returns 
        the denoised image. 
        Applies noise to this image, if we are not in the last step yet.
        """
        model.eval()
        with torch.no_grad():

            if self.Modeled_diffusion:
                betas_x_t = get_modeled_index_from_list(self.schedule_x.betas, t, x.shape)
                sqrt_one_minus_alphas_cumprod_x_t = get_modeled_index_from_list(
                    self.schedule_x.sqrt_one_minus_alphas_cumprod, t, x.shape
                )
                sqrt_recip_alphas_x_t = get_modeled_index_from_list(self.schedule_x.sqrt_recip_alphas, t, x.shape)
            else:
                betas_x_t = get_index_from_list(self.schedule_x.betas, t, x.shape)
                sqrt_one_minus_alphas_cumprod_x_t = get_index_from_list(
                    self.schedule_x.sqrt_one_minus_alphas_cumprod, t, x.shape
                )
                sqrt_recip_alphas_x_t = get_index_from_list(self.schedule_x.sqrt_recip_alphas, t, x.shape)
                
            betas_AoA_t = get_index_from_list(self.schedule_AoA.betas, t, alpha.shape)
            sqrt_one_minus_alphas_cumprod_AoA_t = get_index_from_list(
                self.schedule_AoA.sqrt_one_minus_alphas_cumprod, t, alpha.shape
            )
            sqrt_recip_alphas_AoA_t = get_index_from_list(self.schedule_AoA.sqrt_recip_alphas, t, alpha.shape)

            # Call model (current image - noise prediction)
            if c is not None:
                x_pred, alpha_pred = model.infer(x, t, c, alpha, airfoil_init, airfoil_traj, aoa_traj, cfg_scale, cfg_conds)

                model_mean_x = sqrt_recip_alphas_x_t * (
                    x - betas_x_t * x_pred / sqrt_one_minus_alphas_cumprod_x_t
                )
                model_mean_AoA = sqrt_recip_alphas_AoA_t * (
                    alpha - betas_AoA_t * alpha_pred / sqrt_one_minus_alphas_cumprod_AoA_t
                )

            else:
                x_pred, alpha_pred = model(x, t, c, alpha)
                model_mean_x = sqrt_recip_alphas_x_t * (
                    x - betas_x_t * x_pred / sqrt_one_minus_alphas_cumprod_x_t
                )
                model_mean_AoA = sqrt_recip_alphas_AoA_t * (
                    alpha - betas_AoA_t * alpha_pred / sqrt_one_minus_alphas_cumprod_AoA_t
                )

            if self.Modeled_diffusion:
                posterior_variance_x_t = get_modeled_index_from_list(self.schedule_x.posterior_variance, t, x.shape)
            else:
                posterior_variance_x_t = get_index_from_list(self.schedule_x.posterior_variance, t, x.shape)
            posterior_variance_AoA_t = get_index_from_list(self.schedule_AoA.posterior_variance, t, alpha.shape)

            if t_mask is None:
                device = x.device
               
                t_mask_x = ((t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))).to(device)

                t_mask_AoA = ((t != 0).float().view(-1, *([1] * (len(alpha.shape) - 1)))).to(device)
            
            return model_mean_x + torch.sqrt(posterior_variance_x_t) * torch.randn_like(x) * t_mask_x, model_mean_AoA + torch.sqrt(posterior_variance_AoA_t) * torch.randn_like(alpha) * t_mask_AoA

