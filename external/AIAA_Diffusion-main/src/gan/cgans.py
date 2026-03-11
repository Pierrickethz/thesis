""" 
Code taken from CEBGAN_JMD_2021 repository for replication purposes.
"""
import sys; sys.path.append("src")
import torch
import torch.nn as nn
import torch.nn.functional as F
import gan.layers as layers 
import tqdm
import os
from gan.gans import BezierSEGAN

_eps = 1e-7
class AirfoilAoADiscriminator1D(layers.Conv1DNetwork):
    def __init__(
        self, in_channels: int, in_features: int, cond_dim: int,
        n_critics: int, aoa_dim: int = 1,
        conv_channels: list = [64, 64*2, 64*4, 64*8, 64*16, 64*32],
        crt_layers: list = [1024,],
        pred_layers: list = [512,]
        ):
        super().__init__(
            in_channels, in_features, conv_channels,
            )
        self.cond_dim = cond_dim
        self.m_features += cond_dim
        self.m_features += aoa_dim
        self.n_critics = n_critics
        self.critics = nn.Sequential(
            layers.MLP(self.m_features, crt_layers[-1], crt_layers[:-1]),
            nn.Linear(crt_layers[-1], n_critics)
        )
    
    def forward(self, input, condition, aoa):
        x = torch.hstack([self.conv(input), condition, aoa])
        critics = self.critics(x)
        return critics

class AirfoilAoAGenerator(nn.Module):
    def __init__(
        self, noise_dim: int, cond_dim: int, n_control_points: int, n_data_points: int, 
        dense_layers: list = [1024,],
        deconv_channels: list = [96*8, 96*4, 96*2, 96],
        mlp_layers: list = [128,]
        ):

        super().__init__()
        self.in_features = noise_dim + cond_dim
        self.n_control_points = n_control_points
        self.n_data_points = n_data_points

        self.airfoil_generator = layers.CPWGenerator(self.in_features, n_control_points, dense_layers, deconv_channels)
        self.aoa_generator = layers.MLP(self.in_features, 1, layer_width=mlp_layers)
    
    def forward(self, noise, inp_paras):
        cp, w = self.airfoil_generator(torch.hstack([noise, inp_paras]))
        x = torch.cat([w, cp], dim=1)
        aoa = self.aoa_generator(torch.hstack([noise, inp_paras]))
        return x, aoa
    
    def extra_repr(self) -> str:
        return 'in_features={}, n_control_points={}, n_data_points={}'.format(
            self.in_features, self.n_control_points, self.n_data_points
        )

class AirfoilAoACEGAN(BezierSEGAN):
    def _update_D(self, num_iter_D, batch, noise_gen, **kwargs): pass
    
    def loss_G(self, batch, noise_gen, **kwargs):
        _, _, inp_paras = batch
        noise = noise_gen()[:len(inp_paras)]
        fake = self.generator(noise, inp_paras)
        sinkhorn_loss = self.sinkhorn_divergence(batch, (*fake, inp_paras))
        return sinkhorn_loss
    
    def generate(self, noise, condition, output_condition=True, additional_info=False):
        if additional_info:
            return self.generator(noise, condition)
        else:
            airfoils, aoas = self.generator(noise, condition)
            if output_condition: 
                return airfoils, aoas, condition
            else:
                return airfoils, aoas
    
    def surrogate_ll(self, test_loader, noise_gen):
        noise, p_x = noise_gen()
        num_samples = len(test_loader.dataset)
        ll = torch.zeros(num_samples, device=noise_gen.device)
        for i, test in tqdm(enumerate(test_loader), total=len(test_loader)):
            fake = self.generate(noise, test[-1].expand(len(noise), -1))
            prob = self._estimate_prob(test, fake, p_x) # [n_test, batch]
            ep_dist = (self.cost(test, fake) * prob).sum(dim=1) # [n_test]
            entropy = (-prob * torch.log(prob + _eps)).sum(dim=1) # [n_test]
            ep_lpx = (torch.log(p_x).T / len(p_x)).sum(dim=1) # [n_test]
            ll[i] = (-ep_dist / self.lamb + entropy + ep_lpx).detach() # [n_test] log likelihood surrogate 2.7
        return ll
    
    def _estimate_prob(self, test, fake, p_x): 
        v_star, _, _ = self._cal_v(test, fake) # [n_test, batch] term inside exp() of 4.3. 
        exp_v = torch.exp((v_star - v_star.max(dim=1, keepdim=True).values) / self.lamb) # [n_test, batch] avoid numerical instability.
        prob = 1 / len(p_x) * exp_v # [n_test, batch] with uniform distribution for empirical
        return prob / prob.sum(dim=1, keepdim=True) # [n_test, batch] normalize over x to obtain 4.3 P(x|y)

    def _epoch_report(self, epoch, epochs, batch, noise_gen, report_interval, tb_writer, **kwargs):
        if epoch % report_interval == 0:
            _, aoas_opt, inp_paras = batch
            noise = noise_gen()[:len(inp_paras)]
            fake = self.generator(noise, inp_paras)
            sinkhorn_loss = self.sinkhorn_divergence(batch, (*fake, inp_paras))
            mse = F.mse_loss(fake[1], aoas_opt)
            if tb_writer:
                tb_writer.add_scalar('Sinkhorn Divergence', sinkhorn_loss, epoch)
                tb_writer.add_scalar('MSE of AoA', mse, epoch)
            try: 
                kwargs['plotting'](epoch, batch, fake)
                kwargs['metrics'](epoch, self.generator, tb_writer)
            except:
                pass

class AirfoilConditional(nn.Module):
    """Takes in Bezier airfoil control points and weights, 
    and outputs a 1D tensor of conditional parameters with a chosen size.
    """
    def __init__(self, in_channels: int, in_dim: int, out_features: int = 10, mlp_layers: list = [96, 64, 32]):
        super().__init__()
        self.mlp = layers.MLP(in_dim*in_channels, out_features, layer_width=mlp_layers)
        self.flatten = nn.Flatten(start_dim=1)
    def forward(self, wcp: torch.Tensor):
        # Flatten the control points and weights
        x = self.flatten(wcp)
        return self.mlp(x)

class AirfoilAoAInitDiscriminator1D(AirfoilAoADiscriminator1D):
    """
    Same as AirfoilAoADiscriminator1D, but accepts an additional conditional input the same shape as the airfoil control points and weights.
    """
    def __init__(
        self, in_channels: int, in_features: int, cond_dim: int,
        n_critics: int, aoa_dim: int = 1,
        conv_channels: list = [64, 64*2, 64*4, 64*8, 64*16, 64*32],
        crt_layers: list = [1024,],
        pred_layers: list = [512,],
        airfoil_cond_layers: list = [96, 64, 32],
        airfoil_cond_out: int = 10
        ):
        cond_dim += airfoil_cond_out
        super().__init__(
            in_channels, in_features, cond_dim, n_critics, aoa_dim, conv_channels, crt_layers, pred_layers
            )
        # Set up the conditional network
        self.airfoil_cond_net = AirfoilConditional(in_channels, in_features, airfoil_cond_out, airfoil_cond_layers)
    
    def forward(self, input, condition, aoa, airfoil_condition):
        airfoil_condition = self.airfoil_cond_net(airfoil_condition)
        condition = torch.hstack([condition, airfoil_condition])
        x = torch.hstack([self.conv(input), condition, aoa])
        critics = self.critics(x)
        return critics

from data.utils import scaler
class AirfoilAoAInitGenerator(AirfoilAoAGenerator):
    """
    Same as AirfoilAoAGenerator, but accepts an additional conditional input the same shape as the airfoil control points and weights.
    """
    def __init__(
        self, noise_dim: int, cond_dim: int, n_control_points: int, n_data_points: int, 
        dense_layers: list = [1024,],
        deconv_channels: list = [96*8, 96*4, 96*2, 96],
        mlp_layers: list = [128,],
        airfoil_cond_layers: list = [96, 64, 32],
        airfoil_cond_out: int = 10, 
        in_channels: int = 3,
        scaler_aoas: scaler = scaler((0, 1)),
        scaler_params: scaler = scaler((0, 1))
        ):
        self.scaler_aoas = scaler_aoas
        self.scaler_params = scaler_params
        self.cond_dim = cond_dim
        cond_dim_tot = cond_dim + airfoil_cond_out
        super().__init__(
            noise_dim, cond_dim_tot, n_control_points, n_data_points, dense_layers, deconv_channels, mlp_layers
            )
        self.airfoil_cond_net = AirfoilConditional(in_channels, n_control_points, airfoil_cond_out, airfoil_cond_layers)
    
    def forward(self, noise, inp_paras, airfoil_condition):
        # Pad the airfoil condition with 1 on each side to match the input shape of the generator
        airfoil_condition = F.pad(airfoil_condition, (1, 1), "constant", 1)
        airfoil_condition = self.airfoil_cond_net(airfoil_condition)
        cp, w = self.airfoil_generator(torch.hstack([noise, inp_paras, airfoil_condition]))
        x = torch.cat([w, cp], dim=1)
        # Remove 2 dimensions from the last layer of the MLP i.e [B, N_Ch, N_Pts] -> [B, N_Ch, N_Pts-2]
        x = x[:, :, 1:-1]
        aoa = self.aoa_generator(torch.hstack([noise, inp_paras, airfoil_condition]))
        return x, aoa
    
    def generate_scaled(self, noise, inp_paras, airfoil_condition, output_condition=False):
        airfoils, aoas = self(noise, inp_paras, airfoil_condition)
        aoas = scaler.inverse_transform(aoas, self.scaler_params)
        if output_condition: 
            return airfoils, aoas, inp_paras, airfoil_condition
        else:
            return airfoils, aoas

    def extra_repr(self) -> str:
        return 'in_features={}, n_control_points={}, n_data_points={}'.format(
            self.in_features, self.n_control_points, self.n_data_points
        )
    
class AirfoilInitOptForward(AirfoilAoAGenerator):
    """
    Same as AirfoilAoAGenerator, but accepts an additional conditional input the same shape as the airfoil control points and weights.
    """
    def __init__(
        self, cond_dim: int, n_control_points: int, n_data_points: int, 
        dense_layers: list = [1024,],
        deconv_channels: list = [96*8, 96*4, 96*2, 96],
        mlp_layers: list = [128,],
        airfoil_cond_layers: list = [96, 64, 32],
        airfoil_cond_out: int = 10, 
        in_channels: int = 3,
        t_dim_latent: int = 16,
        t_layers: list = [16, 16],
        ):
        self.cond_dim = cond_dim
        cond_dim_tot = cond_dim + 2*airfoil_cond_out + t_dim_latent + 1
        noise_dim = 0
        super().__init__(
            noise_dim, cond_dim_tot, n_control_points, n_data_points, dense_layers, deconv_channels, mlp_layers
            )
        self.airfoil_cond_net_init = AirfoilConditional(in_channels, n_control_points, airfoil_cond_out, airfoil_cond_layers)
        self.airfoil_cond_net_opt = AirfoilConditional(in_channels, n_control_points, airfoil_cond_out, airfoil_cond_layers)
        self.t_dim_latent = t_dim_latent
        self.t_mlp = layers.MLP(1, t_dim_latent, layer_width=t_layers)
        self.last_activ = nn.Sigmoid()
    
    def forward(self, airfoil_opt, aoa_opt, inp_paras, airfoil_init, t):
        # Pad the airfoil condition with 1 on each side to match the input shape of the generator
        airfoil_opt = F.pad(airfoil_opt, (1, 1), "constant", 1)
        airfoil_init = F.pad(airfoil_init, (1, 1), "constant", 1)
        airfoil_condition_init = self.airfoil_cond_net_init(airfoil_init)
        airfoil_condition_opt = self.airfoil_cond_net_opt(airfoil_opt)

        if self.t_dim_latent > 1:
            t = self.t_mlp(t)
        cp, w = self.airfoil_generator(torch.hstack([airfoil_condition_opt, aoa_opt, inp_paras, airfoil_condition_init, t]))
        x = torch.cat([w, cp], dim=1)
        # Remove 2 dimensions from the last layer of the MLP i.e [B, N_Ch, N_Pts] -> [B, N_Ch, N_Pts-2]
        x = x[:, :, 1:-1]
        x = self.last_activ(x)
        return x

    def extra_repr(self) -> str:
        return 'in_features={}, n_control_points={}, n_data_points={}'.format(
            self.in_features, self.n_control_points, self.n_data_points
        )
    
class AirfoilAoAInitCEGAN(AirfoilAoACEGAN):
    """
    Same as AirfoilAoACEGAN, but accepts an additional conditional input the same shape as the airfoil control points and weights.
    Unlike a CGAN, the CEGAN requires no discriminator.
    """

    def loss_G(self, batch, noise_gen, **kwargs):
        _, _, inp_paras, airfoil_condition = batch
        noise = noise_gen()[:len(inp_paras)]
        fake = self.generator(noise, inp_paras, airfoil_condition)
        sinkhorn_loss = self.sinkhorn_divergence(batch, (*fake, inp_paras))        
        return sinkhorn_loss
    
    def generate(self, noise, inp_paras, airfoil_condition, output_condition=True):
        airfoils, aoas = self.generator(noise, inp_paras, airfoil_condition)
        if output_condition: 
            return airfoils, aoas, inp_paras, airfoil_condition
        else:
            return airfoils, aoas

    def surrogate_ll(self, test_loader, noise_gen):
        noise, p_x = noise_gen()
        num_samples = len(test_loader.dataset)
        ll = torch.zeros(num_samples, device=noise_gen.device)
        for i, test in tqdm(enumerate(test_loader), total=len(test_loader)):
            fake = self.generate(noise, test[-2].expand(len(noise), -1, -1), test[-1].expand(len(noise), -1))
            prob = self._estimate_prob(test, fake, p_x) # [n_test, batch]
            ep_dist = (self.cost(test, fake) * prob).sum(dim=1) # [n_test]
            entropy = (-prob * torch.log(prob + _eps)).sum(dim=1) # [n_test]
            ep_lpx = (torch.log(p_x).T / len(p_x)).sum(dim=1) # [n_test]
            ll[i] = (-ep_dist / self.lamb + entropy + ep_lpx).detach() # [n_test] log likelihood surrogate 2.7
        return ll
    
    def calc_losses(self, real, fake):
        _, aoas_opt, inp_paras, _ = real
        sinkhorn_loss = self.sinkhorn_divergence(real, (*fake, inp_paras))
        mse = F.mse_loss(fake[1], aoas_opt)
        return sinkhorn_loss, mse
    
    def generate_batch(self, noise_gen, batch):
        if len(batch) == 4:
            _, _, inp_paras, airfoil_condition = batch
        elif len(batch) == 2:
            inp_paras, airfoil_condition = batch
        else:
            raise ValueError("Batch must be a tuple of length 2 or 4.")
        batch_in_size = len(batch[0])
        noise = noise_gen(batch_in_size)
        return self.generate(noise, inp_paras, airfoil_condition, output_condition=False)
    
    def test_loss(self, epoch, noise_gen, dataloader_test, tb_writer, test_stats_intvl=500):
        if (epoch + 1) % test_stats_intvl == 0:
            batch = next(iter(dataloader_test))
            fake = self.generate_batch(noise_gen, batch)
            sinkhorn_loss, mse = self.calc_losses(batch, fake)
            print('[Test Losses: Sinkhorn Divergence: {:.4f}, MSE of AoA: {:.4f}]'.format(sinkhorn_loss.item(), mse.item()))
            if tb_writer:
                tb_writer.add_scalar('Sinkhorn Divergence (Test)', sinkhorn_loss, epoch)
                tb_writer.add_scalar('MSE of AoA (Test)', mse, epoch)
                return None
            else:
                return sinkhorn_loss, mse
    
    def _epoch_report(self, epoch, epochs, batch, noise_gen, report_interval, tb_writer, **kwargs):
        if epoch % report_interval == 0:
            # _, _, inp_paras, airfoil_condition = batch
            # noise = noise_gen()[:len(inp_paras)]
            # fake = self.generator(noise, inp_paras, airfoil_condition)
            fake = self.generate_batch(noise_gen, batch)
            sinkhorn_loss, mse = self.calc_losses(batch, fake)
            print('[Epoch {}/{}]'.format(
                epoch, epochs))
            if tb_writer:
                tb_writer.add_scalar('Sinkhorn Divergence (Train)', sinkhorn_loss, epoch)
                tb_writer.add_scalar('MSE of AoA (Train)', mse, epoch)
            kwargs['plotting'](epoch, batch, fake, kwargs['bae'], kwargs['aoas_mean_std'])
            self.test_loss(epoch, noise_gen, kwargs['dataloader_test'], tb_writer, test_stats_intvl=kwargs['test_stats_intvl'])
            # try: 
            #     kwargs['plotting'](epoch, batch, fake, kwargs['bae'], kwargs['aoas_mean_std'])
            # except:
            #     pass
            # try:
            #     kwargs['metrics'](epoch, self.generator, tb_writer)
            # except:
            #     pass

    def save(self, save_dir, **kwargs):
        torch.save({
            'discriminator': self.discriminator,
            'generator': self.generator.state_dict(),
            'optimizer_D': self.optimizer_D.state_dict(),
            'optimizer_G': self.optimizer_G.state_dict(),
            'epoch': kwargs['epoch'] if 'epoch' in kwargs else 'None',
            'noise': kwargs['noise'] if 'noise' in kwargs else 'None',
            'params_mean_std': kwargs['params_mean_std'] if 'params_mean_std' in kwargs else 'None',
            'aoas_mean_std': kwargs['aoas_mean_std'] if 'aoas_mean_std' in kwargs else 'None'
            }, os.path.join(save_dir, self.name+'.pth'))

def assemble_cebgan(dis_cfg, gen_cfg, egan_cfg, device='cpu'):
    cost1 = lambda x1, x2: torch.cdist(x1[0].flatten(1), x2[0].flatten(1), p=1) \
        + torch.cdist(x1[1], x2[1], p=1) \
        + torch.cdist(x1[2], x2[2], p=1)
    discriminator = AirfoilAoADiscriminator1D(**dis_cfg).to(device)
    generator = AirfoilAoAGenerator(**gen_cfg).to(device)
    egan = AirfoilAoACEGAN(generator, discriminator, 
        cost_func=cost1, 
        **egan_cfg)
    return egan

def load_AirfoilAoAInitGenerator(gen_cfg, model_name, model_folder=['model_data','model_checkpoints'], device='cpu'):
    if isinstance(model_folder, str):
        model_folder = [model_folder]
    
    load_path = os.path.join(*model_folder, model_name)
    ckp = torch.load(load_path)
    try:
        params_mean_std = ckp['params_mean_std']
        aoas_mean_std = ckp['aoas_mean_std']
        scaler_params = scaler(params_mean_std)
        scaler_aoas = scaler(aoas_mean_std)
    except:
        print('No mean and std found in the checkpoint. Using (0,1) mean and std.')
        default_mean_std = (0, 1)
        scaler_params = scaler(default_mean_std)
        scaler_aoas = scaler(default_mean_std)

    generator = AirfoilAoAInitGenerator(**gen_cfg,scaler_aoas=scaler_aoas,scaler_params=scaler_params).to(device)
    generator.load_state_dict(ckp['generator'])
    generator.eval()
    return generator

if __name__ == "__main__":
    # Test AirfoilAoADiscriminator1D
    n_data_points = 32
    in_channels = 3
    cond_dim = 4 
    aoa_dim = 1
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create some fake data
    batch = 100 
    import sys; sys.path.append("src")
    import numpy as np
    from torch.utils.data import DataLoader
    from data import airfoil_dataset
    from data.airfoil_dataset import AirfoilDatasetInit

    # Create the dataset
    airfoils = np.random.randn(batch, in_channels, 30).astype(np.float32)
    aoas = np.random.randn(batch, aoa_dim).astype(np.float32)
    inp_paras = np.random.randn(batch, cond_dim).astype(np.float32)
    airfoils_init = np.random.randn(batch, in_channels, 30).astype(np.float32)
    inp_paras_mean_std = (0,1)
    aoas_opt_mean_std = (0,1)
    dataset = AirfoilDatasetInit(
        airfoils, aoas, inp_paras, airfoils_init, 
        inp_paras_mean_std, aoas_opt_mean_std,
        device=device, output_mode='conditional'
        )
    dataloader = DataLoader(dataset, batch_size=batch, shuffle=True)

    # Set the generator parameters
    noise_dim = 13
    dense_layers = [2048]
    deconv_channels = [768, 384, 192, 96]
    mlp_layers = [128, 128, 128, 128]
    airfoil_cond_layers = [96, 64, 32]
    airfoil_cond_out = 10
    g_cfg = {
        'noise_dim': noise_dim, 'cond_dim': cond_dim,
        'n_control_points': n_data_points, 'n_data_points': n_data_points,
        'dense_layers': dense_layers, 'deconv_channels': deconv_channels,
        'mlp_layers': mlp_layers, 'airfoil_cond_layers': airfoil_cond_layers,
        'airfoil_cond_out': airfoil_cond_out
        }

    # Create the generator
    generator = AirfoilAoAInitGenerator(**g_cfg).to(device)

    # Set the noise generator parameters
    n_cfg = {
        'batch': batch, 'sizes': noise_dim, 'noise_type': 'n', 'device': device
        }
    
    # Create the noise generator
    from utils import NoiseGenerator
    noise_gen = NoiseGenerator(**n_cfg)
    
    # Set the discriminator parameters 
    # Note: The discriminator is not used in the CEGAN
    n_critics = 1
    conv_channels = [64, 128, 256, 512, 1024, 2048]
    crt_layers = [1024,]
    pred_layers = [1024, 128]
    d_cfg = {
        'in_channels': in_channels, 'in_features': n_data_points, 
        'cond_dim': cond_dim, 'n_critics': n_critics, 'aoa_dim': aoa_dim, 
        'conv_channels': conv_channels, 'crt_layers': crt_layers, 'pred_layers': pred_layers
        }
    
    # Create the discriminator
    discriminator = AirfoilAoAInitDiscriminator1D(**d_cfg).to(device)
    
    # Set the CEGAN parameters
    name = "cebgan"
    lamb = 5
    opt_g_lr = 1e-4
    opt_g_betas = [0.5, 0.99]
    opt_d_lr = 1e-4
    opt_d_betas = [0.5, 0.99]
    egan_cfg = {
        'name': name, 'lamb': lamb, 
        'opt_g_lr': opt_g_lr, 'opt_g_betas': opt_g_betas, 
        'opt_d_lr': opt_d_lr, 'opt_d_betas': opt_d_betas, 
        }
    
    # Set up cost function
    cost1 = lambda x1, x2: torch.cdist(x1[0].flatten(1), x2[0].flatten(1), p=1) \
    + torch.cdist(x1[1], x2[1], p=1) \
    + torch.cdist(x1[2], x2[2], p=1)

    # Create the CEGAN
    cegan = AirfoilAoAInitCEGAN(generator, discriminator, cost_func=cost1, **egan_cfg)

    # Test the CEGAN generation
    noise = noise_gen()
    input = (noise, *dataloader.dataset[:][2:])
    gen_airfoils, gen_aoas = cegan.generate(*input, output_condition=False)