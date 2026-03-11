import torch
import torch.nn.functional as F

#class for the forward process
class SimpleDiffusionSchedule:
    def __init__(self, T, gamma_start, gamma_end, device="cpu"):
        self.T = T # number of diffusion steps
        self.device = device

        self.gammas = torch.linspace(gamma_start, gamma_end, T, device=device) #range of noise levels form b1 up to bT
        self.alphas = 1.0 - self.gammas #the amount of signal preserved at each step
        self.alpha_bars = torch.cumprod(self.alphas, dim=0) #the cumulative product of alphas gives the overall signal preservation up to step t
    
    #returns for each batch item the corresponding value from vals based on its timestep t, reshaped to match x_shape for broadcasting
    def get(self, vals, t, x_shape):
        out = vals[t]  
        return out.view(-1, *([1] * (len(x_shape) - 1)))
    
    #takes a clean x0 and return a noisy version of it called xt
    def forward_diffusion_sample(self, x0, t):
        noise = torch.randn_like(x0)#random noise
        alpha_bar_t = self.get(self.alpha_bars, t, x0.shape)
        xt = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise #before noise + new noise 
        return xt, noise #return the noise (added in this call) and the noisy version of x0 at step t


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
        weight_x=1.0, #make geometry more important then alpha
        weight_alpha=0.25,
        return_components=False,
    ):
        loss_x = F.mse_loss(x_noise_pred, x_noise) # using the MSE
        loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise) #MSE for alpha noise prediction
        total = weight_x * loss_x + weight_alpha * loss_alpha #total loss

        if return_components:
            return total, loss_x, loss_alpha
        return total
    
    #reverse process
    @torch.no_grad()#no gradients
    def sample(self, model, x0_cond, c, alpha_start=None, snapshot_steps=None, return_snapshots=False):

        B = x0_cond.shape[0]
        device = x0_cond.device

        snapshots = {} if return_snapshots else None
        snapshot_steps = set(snapshot_steps or []) if return_snapshots else set()

        #start from pure noise
        x = torch.randn_like(x0_cond) 

        if alpha_start is None:
            alpha = torch.randn(B, 1, device=device)
        else:
            alpha = alpha_start.clone()

        #save the very first noisy state if requested
        if return_snapshots and (self.T - 1) in snapshot_steps:
            snapshots[self.T - 1] = {
                "x": x.clone(),
                "alpha": alpha.clone(),
            }

        #go from pure noise to clean data in T steps
        for i in reversed(range(self.T)):
            t = torch.full((B,), i, device=device, dtype=torch.long)

            # predict noise
            x_noise_pred, alpha_noise_pred = model(x, alpha, c, x0_cond, t)

            #geometry reverse step 
            gamma_t_x = self.schedule_x.get(self.schedule_x.gammas, t, x.shape)
            alpha_t_x = self.schedule_x.get(self.schedule_x.alphas, t, x.shape)
            alpha_bar_t_x = self.schedule_x.get(self.schedule_x.alpha_bars, t, x.shape)

            if i > 0:
                z_x = torch.randn_like(x)
            else:
                z_x = torch.zeros_like(x)

           #remove noise form the current x_t until we reach x0
            x = (1.0 / torch.sqrt(alpha_t_x)) * (x - (gamma_t_x / torch.sqrt(1.0 - alpha_bar_t_x)) * x_noise_pred) + torch.sqrt(gamma_t_x) * z_x

            #alpha reverse step  
            gamma_t_a = self.schedule_alpha.get(self.schedule_alpha.gammas, t, alpha.shape)
            alpha_t_a = self.schedule_alpha.get(self.schedule_alpha.alphas, t, alpha.shape)
            alpha_bar_t_a = self.schedule_alpha.get(self.schedule_alpha.alpha_bars, t, alpha.shape)

            if i > 0:
                z_a = torch.randn_like(alpha)
            else:
                z_a = torch.zeros_like(alpha)

             #remove noise form the current alpha_t until we reach alpha0   
            alpha = (1.0 / torch.sqrt(alpha_t_a)) * (alpha - (gamma_t_a / torch.sqrt(1.0 - alpha_bar_t_a)) * alpha_noise_pred) + torch.sqrt(gamma_t_a) * z_a

            #save selected intermediate states during reverse diffusion
            if return_snapshots and i in snapshot_steps:
                snapshots[i] = {"x": x.clone(),"alpha": alpha.clone(),}

        if return_snapshots:
            return x, alpha, snapshots
        return x, alpha

    #visualize the forward diffusion process on the airfoil latent space, showing how a clean airfoil becomes noise over time
    import numpy as np
    import matplotlib.pyplot as plt
    import torch

    @torch.no_grad()
    def plot_forward_diffusion_latent(
        sdf_model,
        sampler,
        sdf_sample,
        N_dim=32,
        snapshot_steps=(0, 199, 399, 599, 799, 999),
        latent_xlim=(-4, 4),
        latent_ylim=(-4, 4),
        cmap="plasma",
        point_size=35,
        seed=0,
    ):
        """
        Forward diffusion visualization in latent space.
    
        Top row:
            scatter of the 32 latent tokens in 3-channel space
            x-axis = channel 1
            y-axis = channel 2
            color  = channel 0
    
        Bottom row:
            heatmap of full [3 x N_dim] latent tensor
        """
    
        device = sdf_sample.device
    
        # -----------------------------------
        # encode one airfoil SDF to latent z
        # z shape: [1, 3]
        # -----------------------------------
        latent_0 = sdf_model.encode_sdf(sdf_sample)  # [1, 3]
    
        # repeat to diffusion latent [1, 3, N_dim]
        x_clean = latent_0.unsqueeze(-1).repeat(1, 1, N_dim)
    
        # use same epsilon for all timesteps so progression is comparable
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        eps = torch.randn(x_clean.shape, generator=g, device=device)
    
        fig, axes = plt.subplots(2, len(snapshot_steps), figsize=(18, 6))
    
        for col, step in enumerate(snapshot_steps):
            t = torch.tensor([step], device=device, dtype=torch.long)
    
            alpha_bar_t = sampler.schedule_x.get(
                sampler.schedule_x.alpha_bars, t, x_clean.shape
            )
    
            # forward diffusion
            x_noisy = torch.sqrt(alpha_bar_t) * x_clean + torch.sqrt(1.0 - alpha_bar_t) * eps
            x_latent = x_noisy[0].detach().cpu().numpy()   # [3, N_dim]
    
            # -------------------------
            # top row: latent scatter
            # -------------------------
            ax_top = axes[0, col]
            sc = ax_top.scatter(
                x_latent[1, :],   # x-axis
                x_latent[2, :],   # y-axis
                c=x_latent[0, :], # color
                cmap=cmap,
                s=point_size
            )
            ax_top.set_title(f"t={step}")
            ax_top.set_xlim(latent_xlim)
            ax_top.set_ylim(latent_ylim)
            ax_top.set_aspect("equal")
            ax_top.grid(True, alpha=0.2)
    
            if col == 0:
                plt.colorbar(sc, ax=ax_top, location="left")
    
            # -------------------------
            # bottom row: [3 x N_dim] heatmap
            # -------------------------
            ax_bot = axes[1, col]
            im = ax_bot.imshow(
                x_latent,
                aspect="auto",
                cmap=cmap,
                interpolation="nearest"
            )
            ax_bot.set_title(f"[3 x {N_dim}] latent")
            ax_bot.set_xlabel("latent index")
            ax_bot.set_ylabel("channel")
    
            if col == 0:
                plt.colorbar(im, ax=ax_bot, location="left")
    
        plt.tight_layout()
        plt.show()