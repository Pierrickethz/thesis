"""" 
    File for implementing the denoising diffusion model and related classes
    Contains:
        - time_embeddings class
        - Up_Block class
        - Middle_Block class
        - Down_Block class
        

"""

import math

import torch
from torch import nn


class time_embeddings(nn.Module):
    def __init__(self, L, n=10000):
        super().__init__()
        self.L = L
        self.d = self.L // 2
        self.n = n

    def forward(self, t: torch.Tensor):
        # Compute the positional encodings once in log space.
        # PE(k, 2i) = sin(k / n^(2i/d))
        # PE(k, 2i+1) = cos(k / n^(2i/d))
        # L: length of the sequence
        # k: position of object in sequence from 0 to L/2
        # d: output dimension of the positional encoding
        # i: dimension of the positional encoding
        # n: scaling factor

        # Compute the positional encodings once in log space.
        # column position
        col_id = torch.arange(self.d, dtype=torch.float, device=t.device)
        # e.g: cos( k/n^(i/d) ) = cos(k / exp( -ln(n) i / d) )
        pe = t.unsqueeze(-1) * torch.exp(-math.log(self.n) * col_id / self.d).unsqueeze(0)
        # concatenate the sin and cos functions
        pe = torch.cat((torch.sin(pe), torch.cos(pe)), dim=-1)
        
        return pe

class Up_Block(nn.Module):
    def __init__(self, in_channel, out_channel, time_dim, kernel_size=3, 
                 padding=1, padding_mode='circular', activation= nn.GELU(), norm=True, final=False):
        super().__init__()


        self.conv_u1_combo = nn.Sequential(
            nn.Conv1d(2*in_channel, in_channel, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.conv_u2_combo = nn.Sequential(
            nn.Conv1d(in_channel, in_channel, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.conv_u3 = nn.ConvTranspose1d(in_channel, out_channel, kernel_size=2, stride=2)

        self.time_resizer = nn.Sequential(nn.Linear(time_dim, in_channel), activation)
        self.norm = norm
        self.norm1 = nn.BatchNorm1d(in_channel)
        self.norm2 = nn.BatchNorm1d(in_channel)
        self.final = final

    def forward(self, x, t):
        x = self.conv_u1_combo(x)
        if self.norm:
            x = self.norm1(x)
        
        t = self.time_resizer(t)
        t = t.unsqueeze(-1)
        x = x + t

        x = self.conv_u2_combo(x)
        if self.norm:
            x = self.norm2(x)
        
        if not self.final:
            x = self.conv_u3(x)

        return x

class Middle_Block(nn.Module):
    def __init__(self, in_channel, middle_channel, out_channel, time_dim, kernel_size=3,
                 padding=1, padding_mode='circular', activation=nn.GELU(), norm=True):
        super().__init__()
        self.conv_m1_combo = nn.Sequential(
            nn.Conv1d(in_channel, middle_channel, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation
        )
        self.conv_m2_combo = nn.Sequential(
            nn.Conv1d(middle_channel, middle_channel, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation
        )

        self.conv_m3 = nn.ConvTranspose1d(middle_channel, out_channel, kernel_size=2, stride=2)

        self.time_resizer = nn.Sequential(nn.Linear(time_dim, middle_channel), activation)
        self.norm = norm
        self.norm1 = nn.BatchNorm1d(middle_channel)
        self.norm2 = nn.BatchNorm1d(middle_channel)
        
    def forward(self, x, t):
        x = self.conv_m1_combo(x)
        if self.norm:
            x = self.norm1(x)
        x = self.conv_m2_combo(x)
        if self.norm:
            x = self.norm2(x)

        t = self.time_resizer(t)
        t = t.unsqueeze(-1)
        x = x + t
        x = self.conv_m3(x)

        return x    

class Down_Block(nn.Module):
    def __init__(self, in_channel, out_channel, time_dim, kernel_size=3,
                 padding=1, padding_mode='circular', activation=nn.GELU(), norm=True):
        super().__init__()
        self.conv_d1_combo = nn.Sequential(
            nn.Conv1d(in_channel, out_channel, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation
        )
        self.conv_d2_combo = nn.Sequential(
            nn.Conv1d(out_channel, out_channel, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation
        ) 
        
        
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.time_resizer = nn.Sequential(nn.Linear(time_dim, out_channel), activation)
        self.norm = norm
        self.norm1 = nn.BatchNorm1d(out_channel)
        self.norm2 = nn.BatchNorm1d(out_channel)

    def forward(self, x, t):

        x = self.conv_d1_combo(x)
        if self.norm:
            x = self.norm1(x)

        t = self.time_resizer(t)
        t = t.unsqueeze(-1)
        x = x + t

        x = self.conv_d2_combo(x)
        if self.norm:
            x = self.norm2(x)

        # returns x, res
        return self.pool(x), x
    
class AttentionBlock(nn.Module):
    """Attention block with learnable parameters"""

    def __init__(self, in_channel, out_channel, n_coefficients, activation=nn.GELU(), norm=True):
        """
        :param in_channel: number of feature maps (channels) in previous layer
        :param out_channel: number of feature maps in corresponding encoder layer, transferred via skip connection
        :param n_coefficients: number of learnable multi-dimensional attention coefficients
        """
        super(AttentionBlock, self).__init__()
        self.activation = activation
        self.norm = norm

        self.W_gate = nn.Sequential(
            nn.Conv1d(in_channel, n_coefficients, padding=0, kernel_size=1, stride=1, bias=True),
        )

        self.W_x = nn.Sequential(
            nn.Conv1d(out_channel, n_coefficients, padding=0, kernel_size=1, stride=1, bias=True),
        )

        self.psi = nn.Sequential(
            nn.Conv1d(n_coefficients, 1, kernel_size=1, stride=1, padding=0, bias=True),
        )

        if self.norm:
            self.W_gate.add_module('norm', nn.BatchNorm1d(out_channel))
            self.W_x.add_module('norm', nn.BatchNorm1d(out_channel))
            self.psi.add_module('norm', nn.BatchNorm1d(1))
        self.psi.add_module('sigmoid', nn.Sigmoid())

    def forward(self, gate, skip_connection):
        """
        :param gate: gating signal from previous layer
        :param skip_connection: activation from corresponding encoder layer
        :return: output activations
        """
        g1 = self.W_gate(gate)
        x1 = self.W_x(skip_connection)
        psi = self.activation(g1 + x1)
        psi = self.psi(psi)
        out = skip_connection * psi
        return out

def uniform(shape, device):
    return torch.zeros(shape, device = device).float().uniform_(0, 1)

def prob_mask_like(shape, prob, device):
    if prob == 1:
        return torch.ones(shape, device = device, dtype = torch.bool)
    elif prob == 0:
        return torch.zeros(shape, device = device, dtype = torch.bool)
    else:
        return torch.zeros(shape, device = device).float().uniform_(0, 1) < prob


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
        AoA_mode=True, attention=False, attention_coefficients=None, x0_mode=False, x0_multiple: int = 1, 
        alpha_additional_mode=False, x_additional_dim=False, x_dim=[3,32], classic_cfg=True, rand_offset=0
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
        self.alpha_additional_mode = alpha_additional_mode

        # x0 condition (conditon on an additional/initial airfoil shape)
        self.x0_mode = x0_mode
        self.x0_multiple = x0_multiple
        self.x_additional_dim = x_additional_dim
        self.x_dim_add = 0
        self.rand_offset = rand_offset

        self.classic_cfg = classic_cfg

        if self.conditional:
            self.null_c_emb = nn.Parameter(torch.randn(c_dim_latent) + self.rand_offset)

        if self.x0_mode:
            if self.AoA_mode:
                self.null_x0_emb = nn.Parameter(torch.randn((latent_channels-1, x_dim[0], x_dim[1])) + self.rand_offset)
                self.x_dim_add += (latent_channels-1)*x0_multiple
            else:
                self.null_x0_emb = nn.Parameter(torch.randn((latent_channels, x_dim[0], x_dim[1])) + self.rand_offset)
                self.x_dim_add += latent_channels*x0_multiple
        
        if self.x_additional_dim:
            if self.AoA_mode:
                self.null_xadd_emb = nn.Parameter(torch.randn((latent_channels-1, x_dim[0], x_dim[1])) + self.rand_offset)
                self.x_dim_add += (latent_channels-1)*x0_multiple
            else:
                self.null_xadd_emb = nn.Parameter(torch.randn((latent_channels, x_dim[0], x_dim[1])) + self.rand_offset)
                self.x_dim_add += latent_channels*x0_multiple
        
        if self.alpha_additional_mode:
            self.null_alpha_emb = nn.Parameter(torch.randn(1)-2)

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
        if x0_mode:
            if self.AoA_mode:
                x_channels = latent_channels - 1
            else:
                x_channels = latent_channels
            self.duplication_module = nn.Sequential(
                nn.Conv1d(x_channels, x_channels*x0_multiple, kernel_size=1),
            )
        
        ### End of Parameters
            

    def forward(self, x, t, c=None, alpha=None, x0=None, x_additional=None, cond_drop_probs=None):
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

        if self.classic_cfg:
            # Only use one probability for all conditional variables
            keep_mask = prob_mask_like((batch,), 1 - cond_drop_probs[0], device = device)
            # set all the conditional variables to the probability at the first index
            cond_drop_probs = [cond_drop_probs[0]]*len(cond_drop_probs)

        if self.x0_mode:
            if cond_drop_probs is not None:
                # [P_c, P_x0, P_x_additional, P_alpha_additional]
                batch = x.shape[0]
                device = x.device
                if cond_drop_probs[1] > 0:
                    if not self.classic_cfg:
                        keep_mask = prob_mask_like((batch,), 1 - cond_drop_probs[1], device = device)
                    null_x0_emb = self.null_x0_emb.unsqueeze(0).repeat(batch, 1, 1, 1)

                    x0 = torch.where(
                        keep_mask.unsqueeze(-1),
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
            if self.x_additional_dim:
                if cond_drop_probs is not None:
                    # [P_c, P_x0, P_x_additional, P_alpha_additional]
                    batch = x.shape[0]
                    device = x.device
                    if cond_drop_probs[2] > 0:
                        if not self.classic_cfg:
                            keep_mask = prob_mask_like((batch,), 1 - cond_drop_probs[2], device = device)
                        null_xadd_emb = self.null_xadd_emb.unsqueeze(0).repeat(batch, 1, 1, 1)

                        x_additional = torch.where(
                            keep_mask.unsqueeze(-1),
                            x_additional,
                            null_xadd_emb
                        )
                x_additional = self.pad(x_additional)
                x_additional[:, 2, -1] = x_additional[:, 2, -1]*0
                x_additional[:, 2, 0] = x_additional[:, 2, 0]*0
                x_additional = self.duplication_module(x_additional)
                x = torch.cat((x, x_additional), dim=1)

        if self.upsampling:
            x = self.upsampler(x)
        
        if self.AoA_mode:
            # Repeat alpha and concatenate to x
            alpha = alpha.unsqueeze(1).repeat(1, 1, x.shape[2])
            if self.alpha_additional_mode and cond_drop_probs is not None:
                # Alpha additional mode: Alpha has 2 channels, and we take the second one as a conditional input
                batch = x.shape[0]
                device = x.device
                alpha_cond = alpha[:, 1, :]
                if cond_drop_probs[3] > 0:
                    if not self.classic_cfg:
                        keep_mask = prob_mask_like((batch,), 1 - cond_drop_probs[3], device = device)
                    null_alpha_emb = self.null_alpha_emb.unsqueeze(0).repeat(batch, 1, 1, 1)

                    alpha_cond = torch.where(
                        keep_mask.unsqueeze(-1),
                        alpha_cond,
                        null_alpha_emb
                    )

                alpha[:, 1, :] = alpha_cond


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
                    null_c_emb = self.null_c_emb.unsqueeze(0).repeat(batch, 1, 1, 1)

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