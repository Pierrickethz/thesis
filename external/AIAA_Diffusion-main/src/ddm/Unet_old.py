"""" 
    File for implementing the Unet portion of the denoising diffusion model.
"""
from cmpnts import time_embeddings, Up_Block, Middle_Block, Down_Block

import torch
from torch import nn
class Unet(nn.Module):
    """
    Unet archetecture using 1D convolutions
    """
    def __init__(
        self, latent_channels = 4, 
        down_channels = [16, 32, 64, 128], middle_channel = 64, up_channels = [128, 64, 32, 16],
        time_emb_dim = 64, upsampling_factor = 2, kernel_size = 3, 
        conditional=False, c_dim = 4, c_dim_latent = 8,
        c_net_activation = nn.GELU(), c_net_last_activation = nn.GELU(), c_net_hidden_layers = [16, 16],
        time_net_activation = nn.GELU(), time_net_last_activation = nn.GELU(),
        block_activation = nn.GELU(), 
        padding_mode = 'circular', block_norms = [False, True, False],
        AoA_mode=True, attention=False, attention_coefficients=None, 
        initial_mode=False, initial_multiple: int = 1, 
        traj_mode=False,
        N_dim=32, classic_cfg=True, rand_offset=0
        ):
        super().__init__()
        ### Parameters:

        # Size Parameters:
        self.latent_channels = latent_channels 
        self.down_channels = down_channels
        # Note: probably a good idea to keep down_channels[0] > latent_channels + c_dim_latent
        self.middle_channel = middle_channel
        # Note: the last up channel does not necessarily have to be the same as the first down channel
        self.up_channels = up_channels # must have minimum length of 2
        self.time_emb_dim = time_emb_dim
        self.upsampling_factor = upsampling_factor
        self.kernel_size = kernel_size
        self.upsampling = False
        if upsampling_factor > 1:
            self.upsampling = True

        # Conditional Parameters:
        self.conditional = conditional
        self.c_dim = c_dim # Ex: Mach, Re, Cl
        self.c_dim_latent = c_dim_latent # Number of dimensions to scale the conditional embedding to

        # AoA mode:
        self.AoA_mode = AoA_mode

        # Trajectory mode:
        self.traj_mode = traj_mode

        # Initial mode:
        self.initial_mode = initial_mode
        self.initial_multiple = initial_multiple

        # x0 condition (conditon on an additional/initial airfoil shape)
        self.x_dim_add = 0
        self.rand_offset = rand_offset

        self.classic_cfg = classic_cfg

        if self.conditional:
            self.null_c_emb = nn.Parameter(torch.randn(c_dim) + self.rand_offset)

        if self.initial_mode:
            if self.AoA_mode:
                self.null_x0_emb = nn.Parameter(torch.randn((latent_channels-1, N_dim)) + self.rand_offset)
                self.x_dim_add += (latent_channels-1)*initial_multiple
            else:
                self.null_x0_emb = nn.Parameter(torch.randn((latent_channels, N_dim)) + self.rand_offset)
                self.x_dim_add += latent_channels*initial_multiple
        
        if self.traj_mode:
            if self.AoA_mode:
                self.null_xtraj_emb = nn.Parameter(torch.randn((latent_channels-1, N_dim)) + self.rand_offset)
                self.x_dim_add += (latent_channels-1)*initial_multiple
                self.null_alphatraj_emb = nn.Parameter(torch.randn(1)+self.rand_offset)
                self.x_dim_add += 1*initial_multiple
            else:
                self.null_xtraj_emb = nn.Parameter(torch.randn((latent_channels, N_dim)) + self.rand_offset)
                self.x_dim_add += latent_channels*initial_multiple

        # Attention:
        self.attention = attention

        ## Activation and Network Components:

        # Conditional Latent:
        self.c_net_activation = c_net_activation
        self.c_net__last_activation = c_net_last_activation 
        self.c_net_hidden_layers = c_net_hidden_layers
        self.c_net = nn.ModuleList()
        # outputs size c_dim_latent
        if c_net_last_activation is None:
            self.c_net__last_activation = nn.Identity()

        if self.conditional:
            self.c_net.append(nn.Sequential(nn.Linear(c_dim, c_net_hidden_layers[0]), c_net_activation))
            for i in range(len(c_net_hidden_layers)-1):
                self.c_net.append(nn.Sequential(nn.Linear(c_net_hidden_layers[i], c_net_hidden_layers[i+1]), c_net_activation))
            self.c_net.append(nn.Sequential(nn.Linear(c_net_hidden_layers[-1], c_dim_latent), c_net_last_activation))  

        # Time Embedding:
        self.time_net_activation = time_net_activation
        self.time_net_last_activation = time_net_last_activation
        time_embedder = time_embeddings(L=time_emb_dim)
        self.time_net = nn.Sequential(
            time_embedder,
            nn.Linear(time_emb_dim, time_emb_dim),
            time_net_activation,
            nn.Linear(time_emb_dim, time_emb_dim),
            time_net_last_activation
        )

        # Down/Middle/Up Blocks:
        self.block_activation = block_activation # Activation function for the down/middle/up blocks
        pm = padding_mode # Padding mode for the down/middle/up blocks
        self.block_norms = block_norms # Whether or not to use batch norm for the down/middle/up blocks
        
        self.down_blocks = nn.ModuleList()
        for i in range(len(down_channels)-1):
            self.down_blocks.append(Down_Block(down_channels[i], down_channels[i+1], time_emb_dim, kernel_size=kernel_size,\
                                                padding_mode=pm, activation=block_activation, norm=block_norms[0]))
        
        self.middle_block = Middle_Block(down_channels[-1], middle_channel, up_channels[0], time_emb_dim, kernel_size=kernel_size,\
                                         padding_mode=pm, activation=block_activation, norm=block_norms[1])

        self.up_blocks = nn.ModuleList()
        if attention:
            self.attention_gates = nn.ModuleList()
        for i in range(len(up_channels)-1):
            if i == len(up_channels)-2:
                self.up_blocks.append(Up_Block(up_channels[i], up_channels[i], time_emb_dim, kernel_size=kernel_size,\
                                               padding_mode=pm, activation=block_activation, norm=block_norms[2], final=True))
            else:
                self.up_blocks.append(Up_Block(up_channels[i], up_channels[i+1], time_emb_dim, kernel_size=kernel_size,\
                                           padding_mode=pm, activation=block_activation, norm=block_norms[2], final=False))
            if attention:
                if attention_coefficients is None:
                    attention_coefficients_i = up_channels[i]//2
                else:
                    attention_coefficients_i = attention_coefficients[i]
                self.attention_gates.append(AttentionBlock(up_channels[i], down_channels[-i-1], attention_coefficients_i, activation=block_activation, norm=block_norms[2]))

        # Final Block:
        self.conv_f1_combo = nn.Sequential(
             nn.Conv1d(up_channels[-2], up_channels[-1], kernel_size=1),
             block_activation
        )
        
        self.conv_f2 = nn.Conv1d(up_channels[-1], latent_channels, kernel_size=1)

        self.avg_pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # Misc:
        if self.conditional == False:
            c_dim_latent = 0
        self.conv0 = nn.Conv1d(latent_channels+c_dim_latent+self.x_dim_add, down_channels[0], kernel_size=3, padding=1, padding_mode=pm)
        self.pad = nn.ConstantPad1d(1,1)
        self.upsampler = nn.Upsample(scale_factor=upsampling_factor, mode='nearest')

        # Create a duplication module
        # Creates x0_multiple copies of the input channel
        if self.initial_mode or self.traj_mode:
            if self.AoA_mode:
                x_channels = latent_channels - 1
            else:
                x_channels = latent_channels
            self.duplication_module = nn.Sequential(
                nn.Conv1d(x_channels, x_channels*initial_multiple, kernel_size=1),
            )
            self.alpha_duplication_module = nn.Sequential(
                nn.Conv1d(1, 1*initial_multiple, kernel_size=1),
            )
        
        ### End of Parameters
    
    def infer(self, x, t, c=None, alpha=None, x0=None, x_traj=None, alpha_traj=None, cfg_scale=None, cfg_conds=None):
        """
        Forward pass wrapper for inference. Helps when using cfg scale. 
        """

        if cfg_scale is None:
            cond_prob = None
            return self.forward(x, t, c, alpha, x0, x_traj, alpha_traj, cond_prob)
        else:
            cond_prob = [1,1,1,1]
            x_pred_cond, alpha_pred_cond = self.forward(x, t, c, alpha, x0, x_traj, alpha_traj, cond_prob)
            if cfg_conds is not None:
                cond_prob = cfg_conds
            else:
                cond_prob = [0,0,0,0]
            x_pred_uncond, alpha_pred_uncond = self.forward(x, t, c, alpha, x0, x_traj, alpha_traj, cond_prob)
            return (1+cfg_scale)*x_pred_cond - cfg_scale*x_pred_uncond, (1+cfg_scale)*alpha_pred_cond - cfg_scale*alpha_pred_uncond

    def forward(self, x, t, c=None, alpha=None, x0=None, x_traj=None, alpha_traj=None, cond_drop_probs=None):
        """
        Forward pass of the Unet
        """
        # cond_drop_probs is a list of conditional dropout probabilities for each conditioning variable:
        # Ex: if c and x0 are active, cond_drop_probs = [0.1, 0.1], only c is active, cond_drop_probs = [0.1], etc.

        # Pad the input:
        x = self.pad(x)
        # pad 0, 0 for y, 1,1 for w, and x; this way we mimic exactly the trailing edge condition
        x[:, 2, -1] = x[:, 2, -1]*0
        x[:, 2, 0] = x[:, 2, 0]*0

        if self.classic_cfg and cond_drop_probs is not None:
            # Only use one probability for all conditional variables
            batch = x.shape[0]
            device = x.device
            # set all the conditional variables to the probability at the first index
            # Check if cond_drop_probs is a list or a float
            if isinstance(cond_drop_probs, float):
                cond_drop_probs = cond_drop_probs*[1,1,1,1]
            cond_drop_probs = [cond_drop_probs[0]]*len(cond_drop_probs)
            keep_mask = prob_mask_like((batch,), 1 - cond_drop_probs[0], device = device)

        if self.initial_mode:
            if cond_drop_probs is not None:
                # [P_c, P_x0, P_x_additional, P_alpha_additional]
                batch = x.shape[0]
                device = x.device
                if cond_drop_probs[1] > 0:
                    if not self.classic_cfg:
                        keep_mask = prob_mask_like((batch,), 1 - cond_drop_probs[1], device = device)
                    null_x0_emb = self.null_x0_emb.unsqueeze(0).repeat(batch, 1, 1)

                    x0 = torch.where(
                        keep_mask.unsqueeze(-1).unsqueeze(-1),
                        x0,
                        null_x0_emb
                    )

            # Duplicate x0_multiple times:
            x0 = self.pad(x0)
            x0[:, 2, -1] = x0[:, 2, -1]*0
            x0[:, 2, 0] = x0[:, 2, 0]*0
            x0 = self.duplication_module(x0)
            # Concatenate x0 to x:
            x = torch.cat((x, x0), dim=1)

        if self.traj_mode:
            if cond_drop_probs is not None:
                # [P_c, P_x0, P_x_additional, P_alpha_additional]
                batch = x.shape[0]
                device = x.device
                if cond_drop_probs[2] > 0:
                    if not self.classic_cfg:
                        keep_mask = prob_mask_like((batch,), 1 - cond_drop_probs[2], device = device)
                    null_xtraj_emb = self.null_xtraj_emb.unsqueeze(0).repeat(batch, 1, 1)

                    x_traj = torch.where(
                        keep_mask.unsqueeze(-1).unsqueeze(-1),
                        x_traj,
                        null_xtraj_emb
                    )
            x_traj = self.pad(x_traj)
            x_traj[:, 2, -1] = x_traj[:, 2, -1]*0
            x_traj[:, 2, 0] = x_traj[:, 2, 0]*0
            x_traj = self.duplication_module(x_traj)
            x = torch.cat((x, x_traj), dim=1)

        if self.upsampling:
            x = self.upsampler(x)
        
        if self.AoA_mode:
            # Repeat alpha 
            alpha = alpha.unsqueeze(1).repeat(1, 1, x.shape[2])
            if self.traj_mode:
                if cond_drop_probs is not None:
                    # Alpha additional mode: Alpha has 2 channels, and we take the second one as a conditional input
                    batch = x.shape[0]
                    device = x.device
                    if cond_drop_probs[3] > 0:
                        if not self.classic_cfg:
                            keep_mask = prob_mask_like((batch,), 1 - cond_drop_probs[3], device = device)
                        null_alphatraj_emb = self.null_alphatraj_emb.unsqueeze(0).repeat(batch, 1)

                        alpha_traj = torch.where(
                            keep_mask.unsqueeze(-1),
                            alpha_traj,
                            null_alphatraj_emb
                        )

                alpha_traj = alpha_traj.unsqueeze(1).repeat(1, 1, x.shape[2])
                alpha_traj = self.alpha_duplication_module(alpha_traj)
                alpha = torch.cat((alpha, alpha_traj), dim=1)

            x = torch.cat((x, alpha), dim=1)

        # Conditional Embedding:
        if self.conditional:
            if cond_drop_probs is not None:
                # [P_c, P_x0, P_x_additional, P_alpha_additional]
                batch = x.shape[0]
                device = x.device
            
                if cond_drop_probs[0] > 0:
                    if not self.classic_cfg:
                        keep_mask = prob_mask_like((batch,), 1 - cond_drop_probs[0], device = device)
                    null_c_emb = self.null_c_emb.unsqueeze(0).repeat(batch, 1)

                    c = torch.where(
                        keep_mask.unsqueeze(-1),
                        c,
                        null_c_emb
                    )

            for i in range(len(self.c_net)):
                c = self.c_net[i](c)
            
            c = c.unsqueeze(2).repeat(1, 1, x.shape[2])
            x = torch.cat((x, c), dim=1)
        
        # Time Embedding:
        t = self.time_net(t)

        # First Convolution:
        x = self.conv0(x)
        res = []

        # Down Blocks:
        for i in range(len(self.down_blocks)):
            x, r = self.down_blocks[i](x, t)
            res.append(r)
        
        # Middle Block:
        x = self.middle_block(x, t)

        # Up Blocks:
        for i in range(len(self.up_blocks)):
            res_cat = res.pop()
            if self.attention:
                res_cat = self.attention_gates[i](x, res_cat)

            x = torch.cat((x, res_cat), dim=1)
            x = self.up_blocks[i](x, t)
        
        # Final Block:
        x = self.conv_f1_combo(x)
        x = self.conv_f2(x)

        # Pooling to undo upsampling:
        if self.upsampling:
            x = self.avg_pool(x)

        if self.AoA_mode:
            # Get alpha as the last channel:
            alpha = x[:, -1, :]
            # Take the mean of the last channel:
            alpha = torch.mean(alpha, dim=1).unsqueeze(1)
            x = x[:, :-1, :]

        # Remove padding:
        x = x[:, :, 1:-1]
        
        if self.AoA_mode:
            return x, alpha
        else:
            return x