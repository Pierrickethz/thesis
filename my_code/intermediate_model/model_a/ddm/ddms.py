"""" 
    Contains the main class for the DDM model. 
"""
import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

import plotting
from data.utils import scaler

if not hasattr(plotting, "sample_plot_image"):
    _PLOT_FILE = Path(__file__).resolve().parents[1] / "plotting.py"
    _SPEC = importlib.util.spec_from_file_location("main_bezier_plotting_file", _PLOT_FILE)
    _MODULE = importlib.util.module_from_spec(_SPEC)
    assert _SPEC.loader is not None
    _SPEC.loader.exec_module(_MODULE)
    plotting = _MODULE

class DDM_AoAInit:
    def __init__(
        self, unet: nn.Module, sampler, bae_model: nn.Module,
        params_mean_std = None, aoas_mean_std = None,
        name: str=None,
        weights: tuple=(1, 1),
        apply_reg: bool=False, reg_factor: float=1e-3, reg_exp: float=2, punish_tail_crossing: bool=False,
        geom_reg_weight: float=0.0, lower_surface_weight: float=1.0,
        loss_type: str='mse', huber_delta: float=1.0,
        opt_lr: float=1e-3, opt_betas: tuple=(0.5, 0.99), opt_eps: float=1e-8,
        lr_scheduler: str='None', 
        ReduceLROnPlateau_mode: str='min', ReduceLROnPlateau_factor: float=0.1, ReduceLROnPlateau_patience: int=10,
        CosineAnnealingLR_T_max: int=10,
        CosineAnnealingWarmRestarts_T_0: int=10, CosineAnnealingWarmRestarts_T_mult: int=2,
        checkpoint: str=None, 
        train_mode: bool=True
        ):
        super().__init__()
        self.unet = unet
        self.sampler = sampler
        self.bae_model = bae_model
        self.bae_model.eval()
        self.name = name

        self.weights = weights
        self.apply_reg = apply_reg
        self.reg_factor = reg_factor
        self.reg_exp = reg_exp
        self.punish_tail_crossing = punish_tail_crossing
        self.geom_reg_weight = geom_reg_weight
        self.lower_surface_weight = lower_surface_weight
        self.loss_type = loss_type
        self.huber_delta = huber_delta
        self.elapsed_time = 0

        self.stats = {
            'epoch': 0,
            'current_loss': 0,
            'test_loss': np.array([]),
            'train_loss': np.array([]),
            'test_loss_x': np.array([]),
            'test_loss_AoA': np.array([]),
            'test_loss_mean_reg': np.array([]),
            'test_loss_epoch': np.array([]),
            'train_loss_epoch': np.array([]),
        }
        self.params_mean_std = None
        self.aoas_mean_std = None
        self.optimizer = torch.optim.Adam(
            self.unet.parameters(), lr=opt_lr, betas=opt_betas, eps=opt_eps)
        
        if lr_scheduler != 'None':
            if lr_scheduler == 'ReduceLROnPlateau':
                try:
                    self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode=ReduceLROnPlateau_mode, factor=ReduceLROnPlateau_factor, patience=ReduceLROnPlateau_patience, verbose=True)
                except TypeError:
                    self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode=ReduceLROnPlateau_mode, factor=ReduceLROnPlateau_factor, patience=ReduceLROnPlateau_patience)
            elif lr_scheduler == 'CosineAnnealingLR':
                try:
                    self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=CosineAnnealingLR_T_max, verbose=True)
                except TypeError:
                    self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=CosineAnnealingLR_T_max)
            elif lr_scheduler == 'CosineAnnealingWarmRestarts':
                try:
                    self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=CosineAnnealingWarmRestarts_T_0, T_mult=CosineAnnealingWarmRestarts_T_mult, verbose=True)
                except TypeError:
                    self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=CosineAnnealingWarmRestarts_T_0, T_mult=CosineAnnealingWarmRestarts_T_mult)
            else:
                raise ValueError('Invalid learning rate scheduler')
        
        self.lr_scheduler = lr_scheduler

        if checkpoint:
            self.load(checkpoint, train_mode)

        if self.params_mean_std is None:
            if params_mean_std is None:
                params_mean_std = (0, 1)
                print('Warning: Using the default (0,1) mean and std for the parameters. Make sure this is what you want.')
            if aoas_mean_std is None:
                aoas_mean_std = (0, 1)
                print('Warning: Using the default (0,1) mean and std for the AoA. Make sure this is what you want.')
            # initialize scalers
            if isinstance(params_mean_std, scaler):
                self.scaler_params = params_mean_std
                self.params_mean_std = (params_mean_std.mean, params_mean_std.std)
            else:
                self.scaler_params = scaler(params_mean_std)
                self.params_mean_std = params_mean_std
            if isinstance(aoas_mean_std, scaler):
                self.scaler_aoas = aoas_mean_std
                self.aoas_mean_std = (aoas_mean_std.mean, aoas_mean_std.std)
            else:
                self.scaler_aoas = scaler(aoas_mean_std)
                self.aoas_mean_std = aoas_mean_std

    def save(self, save_dir, **kwargs):
        torch.save({
            # 'unet': self.unet.state_dict(),
            'unet': self.unet,
            'sampler': self.sampler,
            'bae_model': self.bae_model,
            'optimizer': self.optimizer.state_dict(),
            'stats': self.stats,
            'scheduler': self.scheduler.state_dict() if self.lr_scheduler != 'None' else None,
            'params_mean_std': self.params_mean_std,
            'aoas_mean_std': self.aoas_mean_std,
            }, os.path.join(save_dir, self.name+'.pth'))

    def load(self, checkpoint, train_mode):
        ckp = torch.load(checkpoint)
        # Print all the keys in the checkpoint
        print(ckp.keys())
        # load unet state dict
        # unet_new = self.unet
        # unet_new.load_state_dict(ckp['unet'])
        # self.unet = unet_new
        self.unet = ckp['unet']
        # Check if the unet state dict has been loaded correctly
        if train_mode:  
            self.unet.train()
        else:
            self.unet.eval()
        self.optimizer.load_state_dict(ckp['optimizer'])
        if self.lr_scheduler != 'None':
            self.scheduler.load_state_dict(ckp['scheduler'])
        self.stats = ckp['stats']
        try:
            self.params_mean_std = ckp['params_mean_std']
            self.aoas_mean_std = ckp['aoas_mean_std']
            # initialize scalers
            self.scaler_params = scaler(self.params_mean_std)
            self.scaler_aoas = scaler(self.aoas_mean_std)
        except:
            print('Warning: Could not load the mean and std scalers from the checkpoint. Make sure to set them manually.')
        print(f'Loaded model from {checkpoint}')

    #-------------------train--------------------------------------------------------------------           
    def train(self, 
            dataset_train, dataset_test,
            device,
            epochs,
            save, save_intvl, save_dir,
            save_plots, plot_intvl,
            stats_intvl,
            batch_train='full', 
            batch_test='full',
            **kwargs
            ):
        
        #  if save_dir is a list, then get the path
        if type(save_dir) == list:
            save_dir = os.path.join(*save_dir)
        save_dir_plots = os.path.join(save_dir, self.name+'_plots')
        if save_plots and not os.path.exists(save_dir_plots):
            os.makedirs(save_dir_plots)
        
        if batch_train == 'full':
            batch_size_train = len(dataset_train)
        else:
            batch_size_train = batch_train

        if batch_test == 'full':
            batch_size_test = len(dataset_test)
        else:
            batch_size_test = batch_test


        dataloader_train = DataLoader(dataset_train, batch_size=batch_size_train, shuffle=True) #just the fraction
        dataloader_test = DataLoader(dataset_test, batch_size=batch_size_test, shuffle=False) #full

        scaler_params = self.scaler_params
        scaler_aoas = self.scaler_aoas

        for epoch in range(self.stats['epoch'], epochs): 
            for i, batch in enumerate(dataloader_train):
                start_time = time.time()

                # move batch to device
                airfoil_train_b, aoa_train_b, param_train_b, airfoil_init_train_b = batch
                airfoil_train_b = airfoil_train_b.to(device)
                aoa_train_b = aoa_train_b.to(device)
                param_train_b = param_train_b.to(device).float()
                airfoil_init_train_b = airfoil_init_train_b.to(device)

                # sample timesteps
                current_batch_size = airfoil_train_b.shape[0]
                t = torch.randint(0, self.sampler.T, (current_batch_size,), device=device).long()
                t_avg = t.cpu().detach().float().mean()
                print(f'Average time: {t_avg.item()}')

                # add noise
                x_noisy, x_noise = self.sampler.schedule_x.forward_diffusion_sample(airfoil_train_b, t, device)
                alpha_noisy, alpha_noise = self.sampler.schedule_AoA.forward_diffusion_sample(aoa_train_b, t, device)

                # loss
                self.optimizer.zero_grad()
                x_noise_pred, alpha_noise_pred = self.unet(
                    x_noisy,
                    alpha_noisy,
                    param_train_b,
                    airfoil_init_train_b,
                    t,
                )

                def base_loss(pred, target):
                    if self.loss_type == 'huber':
                        return F.huber_loss(pred, target, delta=self.huber_delta)
                    return F.mse_loss(pred, target)

                if self.apply_reg or self.punish_tail_crossing or self.geom_reg_weight > 0:
                    x_denoised = self.sampler.schedule_x.diffusion_step_sample(
                        x_noise_pred,
                        x_noisy,
                        t,
                        x_noisy.device,
                    )
                    try:
                        self.bae_model.change_auto_batch(True)
                    except Exception:
                        pass
                    try:
                        x_decoded = self.bae_model.decode_z(
                            x_denoised,
                            z_ae_mode=True,
                            denormalize_output=True,
                            normalized_data=False,
                        )[0]
                        if self.geom_reg_weight > 0:
                            target_decoded = self.bae_model.decode_z(
                                airfoil_train_b,
                                z_ae_mode=True,
                                denormalize_output=True,
                                normalized_data=False,
                            )[0]
                    finally:
                        try:
                            self.bae_model.change_auto_batch(False)
                        except Exception:
                            pass

                if self.apply_reg:
                    mean_reg = (
                        torch.norm((x_decoded[:, 1:, 1:] - x_decoded[:, 1:, :-1]), dim=1)
                        * torch.exp(-self.reg_exp * (t.unsqueeze(-1) / self.T))
                    ).mean()
                else:
                    mean_reg = torch.tensor(0.0).to(x_noisy.device)

                if self.geom_reg_weight > 0:
                    target_y = target_decoded[:, 1, :]
                    y_mid = 0.5 * (
                        target_y.max(dim=1, keepdim=True).values
                        + target_y.min(dim=1, keepdim=True).values
                    )
                    point_weights = torch.where(
                        target_y <= y_mid,
                        torch.full_like(target_y, self.lower_surface_weight),
                        torch.ones_like(target_y),
                    ).unsqueeze(1)
                    geom_reg = (((x_decoded - target_decoded) ** 2) * point_weights).mean()
                    mean_reg = mean_reg + self.geom_reg_weight * geom_reg

                if self.punish_tail_crossing:
                    y_diff = x_decoded[:, 1, 1:int(x_decoded.shape[2] / 8)] - torch.flip(
                        x_decoded,
                        [2],
                    )[:, 1, 1:int(x_decoded.shape[2] / 8)]
                    y_diff_loss = torch.where(
                        y_diff < 0,
                        torch.pow(y_diff, 2),
                        torch.zeros_like(y_diff),
                    ).mean(axis=1)
                    y_diff_loss = torch.where(
                        t < 0.25 * self.sampler.T,
                        y_diff_loss,
                        torch.zeros_like(y_diff_loss),
                    ).mean()
                    mean_reg += y_diff_loss

                loss_x = base_loss(x_noise_pred, x_noise)
                loss_alpha = base_loss(alpha_noise_pred, alpha_noise)
                train_loss = self.weights[0] * loss_x + self.weights[1] * loss_alpha + self.reg_factor * mean_reg

                # update
                train_loss.backward()
                self.optimizer.step()

                end_time = time.time()
                self.elapsed_time += end_time - start_time
                self.stats['current_loss'] = train_loss.item()

            self.stats['train_loss'] = np.append(self.stats['train_loss'], self.stats['current_loss'])
            self.stats['train_loss_epoch'] = np.append(self.stats['train_loss_epoch'], epoch)
            self.stats['epoch'] = epoch

            if not self.lr_scheduler == 'ReduceLROnPlateau' and not self.lr_scheduler == 'None':
                self.scheduler.step()

            if epoch % stats_intvl == 0:
                self.unet.eval()
                print(f"Epoch {epoch}, Loss = {self.stats['current_loss']}, Compute Time = {self.elapsed_time:.2f} s")

                with torch.no_grad():
                    for j, batch in enumerate(dataloader_test):
                        # move batch to device
                        airfoil_train_b, aoa_train_b, param_train_b, airfoil_init_train_b = batch
                        airfoil_train_b = airfoil_train_b.to(device)
                        aoa_train_b = aoa_train_b.to(device)
                        param_train_b = param_train_b.to(device).float()
                        airfoil_init_train_b = airfoil_init_train_b.to(device)

                        # sample timesteps
                        current_batch_size = airfoil_train_b.shape[0]
                        t = torch.randint(0, self.sampler.T, (current_batch_size,), device=device).long()
                        t_avg = t.cpu().detach().float().mean()
                        print(f'Average time: {t_avg.item()}')

                        # add noise
                        x_noisy, x_noise = self.sampler.schedule_x.forward_diffusion_sample(airfoil_train_b, t, device)
                        alpha_noisy, alpha_noise = self.sampler.schedule_AoA.forward_diffusion_sample(aoa_train_b, t, device)

                        # loss
                        x_noise_pred, alpha_noise_pred = self.unet(
                            x_noisy,
                            alpha_noisy,
                            param_train_b,
                            airfoil_init_train_b,
                            t,
                        )
                            
                        if self.apply_reg or self.punish_tail_crossing or self.geom_reg_weight > 0:
                            x_denoised = self.sampler.schedule_x.diffusion_step_sample(
                                x_noise_pred,
                                x_noisy,
                                t,
                                x_noisy.device,
                            )
                            try:
                                self.bae_model.change_auto_batch(True)
                            except Exception:
                                pass
                            try:
                                x_decoded = self.bae_model.decode_z(
                                    x_denoised,
                                    z_ae_mode=True,
                                    denormalize_output=True,
                                    normalized_data=False,
                                )[0]
                                if self.geom_reg_weight > 0:
                                    target_decoded = self.bae_model.decode_z(
                                        airfoil_train_b,
                                        z_ae_mode=True,
                                        denormalize_output=True,
                                        normalized_data=False,
                                    )[0]
                            finally:
                                try:
                                    self.bae_model.change_auto_batch(False)
                                except Exception:
                                    pass

                        if self.apply_reg:
                            mean_reg = (
                                torch.norm((x_decoded[:, 1:, 1:] - x_decoded[:, 1:, :-1]), dim=1)
                                * torch.exp(-self.reg_exp * (t.unsqueeze(-1) / self.T))
                            ).mean()
                        else:
                            mean_reg = torch.tensor(0.0).to(x_noisy.device)

                        if self.geom_reg_weight > 0:
                            target_y = target_decoded[:, 1, :]
                            y_mid = 0.5 * (
                                target_y.max(dim=1, keepdim=True).values
                                + target_y.min(dim=1, keepdim=True).values
                            )
                            point_weights = torch.where(
                                target_y <= y_mid,
                                torch.full_like(target_y, self.lower_surface_weight),
                                torch.ones_like(target_y),
                            ).unsqueeze(1)
                            geom_reg = (((x_decoded - target_decoded) ** 2) * point_weights).mean()
                            mean_reg = mean_reg + self.geom_reg_weight * geom_reg

                        if self.punish_tail_crossing:
                            y_diff = x_decoded[:, 1, 1:int(x_decoded.shape[2] / 8)] - torch.flip(
                                x_decoded,
                                [2],
                            )[:, 1, 1:int(x_decoded.shape[2] / 8)]
                            y_diff_loss = torch.where(
                                y_diff < 0,
                                torch.pow(y_diff, 2),
                                torch.zeros_like(y_diff),
                            ).mean(axis=1)
                            y_diff_loss = torch.where(
                                t < 0.25 * self.sampler.T,
                                y_diff_loss,
                                torch.zeros_like(y_diff_loss),
                            ).mean()
                            mean_reg += y_diff_loss

                        loss_x = base_loss(x_noise_pred, x_noise)
                        loss_AoA = base_loss(alpha_noise_pred, alpha_noise)
                        loss_mean_reg = self.reg_factor * mean_reg
                        loss = self.weights[0] * loss_x + self.weights[1] * loss_AoA + loss_mean_reg

                        self.stats['test_loss'] = np.append(self.stats['test_loss'], loss.item())
                        self.stats['test_loss_x'] = np.append(self.stats['test_loss_x'], loss_x.item())
                        self.stats['test_loss_AoA'] = np.append(self.stats['test_loss_AoA'], loss_AoA.item())
                        self.stats['test_loss_mean_reg'] = np.append(self.stats['test_loss_mean_reg'], loss_mean_reg.item())
                        self.stats['test_loss_epoch'] = np.append(self.stats['test_loss_epoch'], epoch)
                        break

                self.unet.train()
                if self.lr_scheduler == 'ReduceLROnPlateau':
                    self.scheduler.step(loss)

                print(f"Test Loss: Total = {loss.item()}", ", x = ", loss_x.item(), ", AoA = ", loss_AoA.item(), ", Mean Reg = ", loss_mean_reg.item())
                print(f'Learning rate: {self.optimizer.param_groups[0]["lr"]:.2e}')

            # save model and plot results
            if save and (epoch % save_intvl == 0 or epoch == epochs-1):
                print(f'Saving model at epoch {epoch}')
                self.save(save_dir, **kwargs)

            if epoch % plot_intvl == 0:
                self.unet.eval()
                try:
                    idx = kwargs['idx']
                except:
                    try:
                        plot_seed = kwargs['plot_seed']
                    except:
                        plot_seed = 0
                    np.random.seed(plot_seed)
                    idx = np.random.randint(0, len(dataloader_test))
                batch = next(iter(dataloader_test))

                try:
                    plot_images = kwargs['plot_images']
                except:
                    plot_images = 3

                try:
                    modeled = kwargs['modeled']
                except:
                    modeled = False

                save_path_plots = os.path.join(save_dir_plots, f'epoch_{epoch}')

                with torch.no_grad():
                    c_rand = batch[2][idx].unsqueeze(0).to(device).float()
                    airfoil_init_rand = batch[3][idx].unsqueeze(0).to(device)
                    c_print = c_rand.cpu().numpy()
                    c_print = scaler_params.inverse_transform(c_print)
                    print(
                        f'Parameters: Mach = {c_print[0,0]:.2f}, Re = {c_print[0,1]:.2f}, '
                        f'Cl = {c_print[0,2]:.2f}, Area = {c_print[0,3]:.2f}'
                    )
                    plotting.sample_plot_image(
                        self.unet,
                        epoch,
                        self.sampler.sample_timestep,
                        self.bae_model,
                        num_images=plot_images,
                        T=self.sampler.T,
                        dims=(1, airfoil_init_rand.shape[1], airfoil_init_rand.shape[2]),
                        save=save_plots,
                        save_path=save_path_plots,
                        c=c_rand,
                        device=device,
                        alpha_mean_std=(scaler_aoas.mean, scaler_aoas.std),
                        airfoil_init=airfoil_init_rand,
                        xlim_dec=[-0.005, 1.005],
                        ylim_dec=[-0.125, 0.125],
                        modeled=modeled,
                    )
                self.unet.train()
        
    def __call__(self, noise_list, params, encoded_init, output_decoded=False, T=None):
        """
        Function to generate the airfoils and AoA from a given starting noise and parameters.
        Args:
            @noise_list: list of noise tensors; [Airfoil noise, AoA noise]
            @params: Scalar parameters tensor
            @encoded_init: Initial encoded airfoils tensor
            @output_decoded: If True, return airfoils decoded from latent space (coordinates), and rescale AoA. Else, return the airfoils in the latent space (bezier points) and do not rescale AoA.
        Returns:
            @x_pred: Predicted airfoils
            @alpha_pred: Predicted AoAs
        """

        noise_x = noise_list[0]
        noise_alpha = noise_list[1]
        self.bae_model.to(noise_x.device)

        # TODO: Add different sampling options and skip sampling parameters
        gen_airfoil, gen_alpha = self.sampler.sample_airfoil(
                       self.unet,
                       noise_x, noise_alpha, 
                       params, encoded_init,
                       T=T
                       )
        
        if output_decoded:
            gen_airfoil = self.bae_model.decode_z(gen_airfoil, z_ae_mode=True, denormalize_output=True,normalized_data=False)[0]
            gen_alpha = self.scaler_aoas.inverse_transform(gen_alpha)
        
        return gen_airfoil, gen_alpha

class TrajDiff(DDM_AoAInit):
    def __init__(self, unet, sampler, bae_model, **kwargs):
        super().__init__(unet, sampler, bae_model, **kwargs)

    def _loss_DDM(self,
            x_noisy, x_noise, x_noise_pred, 
            alpha_noise, alpha_noise_pred, t, 
            return_components=False,
                ):
        
        if self.apply_reg or self.punish_tail_crossing:
            x_denoised = self.sampler.schedule_x.diffusion_step_sample(x_noise_pred, x_noisy, t, x_noisy.device)
            x_decoded = self.bae_model.decode_z(x_denoised, z_ae_mode=True, denormalize_output=True,normalized_data=False)[0]

        if self.apply_reg:
            mean_reg = (torch.norm((x_decoded[:, 1:, 1:] - x_decoded[:, 1:, :-1]), dim=1)*torch.exp(-self.reg_exp*(t.unsqueeze(-1)/self.T))).mean()
        else:
            mean_reg = torch.tensor(0.0).to(x_noisy.device)
        
        if self.punish_tail_crossing:
            y_diff = x_decoded[:, 1, 1:int(x_decoded.shape[2]/8)] - torch.flip(x_decoded, [2])[:, 1, 1:int(x_decoded.shape[2]/8)]
            y_diff_loss = torch.where(y_diff < 0, torch.pow(y_diff,2), torch.zeros_like(y_diff)).mean(axis=1)
            y_diff_loss = torch.where(t < 0.25*self.sampler.T, y_diff_loss, torch.zeros_like(y_diff_loss)).mean()
            # print(f'Loss ydiff: {y_diff_loss.item()}')
            mean_reg += y_diff_loss

        if return_components:
            # Return the individual components of the loss function
            loss_x = F.mse_loss(x_noise_pred, x_noise)
            loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
            mean_reg = self.reg_factor*mean_reg
            total_loss = self.weights[0]*loss_x + self.weights[1]*loss_alpha + mean_reg 
            return total_loss, loss_x, loss_alpha, mean_reg
        else:
            total_loss = self.weights[0]*F.mse_loss(x_noise_pred, x_noise) + self.weights[1]*F.mse_loss(alpha_noise_pred, alpha_noise) + self.reg_factor*mean_reg
            return total_loss

    def _noise_data(self, batch, device, **kwargs):
        airfoil_opt_train_b, aoa_train_b, param_train_b, airfoil_init_train_b, airfoil_traj_train_b, pct_train_b, aoa_traj_train_b = batch

        # Move the data to the device
        airfoil_opt_train_b = airfoil_opt_train_b.to(device)
        aoa_train_b = aoa_train_b.to(device)
        param_train_b = param_train_b.to(device).float()
        airfoil_init_train_b = airfoil_init_train_b.to(device)
        airfoil_traj_train_b = airfoil_traj_train_b.to(device)
        pct_train_b = pct_train_b.to(device)
        aoa_traj_train_b = aoa_traj_train_b.to(device)

        t = (1 - pct_train_b)*(self.sampler.T-1)

        # Round the time to the nearest integer
        t = t.round().long()
        # print('batch size:', t.shape[0])

        # t_avg = t.cpu().detach().float().mean()
        # print(f'Average time: {t_avg.item()}')
        # Get the noise and the noisy input
        # x_noisy = airfoil_traj_train_b
        # x_noise_1 = airfoil_opt_train_b - airfoil_traj_train_b

        # alpha_noisy = aoa_traj_train_b
        # alpha_noise = aoa_traj_train_b - aoa_train_b
        x_noisy, x_noise = self.sampler.schedule_x.forward_diffusion_sample(airfoil_traj_train_b, t, device)
        # x_noisy, x_noise = self.sampler.schedule_x.forward_diffusion_sample(airfoil_traj_train_b, x_noise_1, t, device)

        alpha_noisy, alpha_noise = self.sampler.schedule_AoA.forward_diffusion_sample(aoa_train_b, t, device)
        return x_noisy, x_noise, alpha_noisy, alpha_noise, param_train_b, airfoil_init_train_b, t

class TrajCorr(DDM_AoAInit):
    def __init__(self, unet, sampler, bae_model, weight_traj_corr=1, **kwargs):
        super().__init__(unet, sampler, bae_model, **kwargs)
        self.weight_traj_corr = weight_traj_corr

    def _plot_hook(self, 
                   epoch, dataloader_test, 
                   save_plots, plot_intvl, save_dir_plots,
                   scaler_params, scaler_aoas,
                   device, 
                   **kwargs
                   ):
        if epoch % plot_intvl == 0:
            self.unet.eval()
            # pick a random set of parameters from the test set
            try:
                idx = kwargs['idx']
            except:
                try:
                    plot_seed = kwargs['plot_seed']
                except:
                    plot_seed = 0
                np.random.seed(plot_seed)
                idx = np.random.randint(0, len(dataloader_test))
            batch = next(iter(dataloader_test))

            try:
                plot_images = kwargs['plot_images']
            except:
                plot_images = 3

            try:
                modeled = kwargs['modeled']
            except:
                modeled = False
            
            save_path_plots = os.path.join(save_dir_plots, f'epoch_{epoch}')
            
            with torch.no_grad():
                c_rand = batch[2][idx].unsqueeze(0).to(device).float()
                airfoil_init_rand = batch[3][idx].unsqueeze(0).to(device)
                c_print = c_rand.cpu().numpy()
                # scale the parameters back to the original scale
                c_print = scaler_params.inverse_transform(c_print)
                print(f'Parameters: Mach = {c_print[0,0]:.2f}, Re = {c_print[0,1]:.2f}, Cl = {c_print[0,2]:.2f}, Area = {c_print[0,3]:.2f}')
                plotting.sample_plot_image(
                    self.unet, epoch, self.sampler.sample_timestep, self.bae_model,
                        num_images=plot_images, T=self.sampler.T, dims=(1,airfoil_init_rand.shape[1],airfoil_init_rand.shape[2]),
                        save=save_plots, save_path=save_path_plots,
                        c=c_rand, device=device, alpha_mean_std=(scaler_aoas.mean, scaler_aoas.std),
                        airfoil_init=airfoil_init_rand,
                        xlim_dec=[-0.005, 1.005], ylim_dec=[-0.125,0.125],
                        modeled=modeled
                        )
            self.unet.train()

    def _loss_DDM(self,
            x_noisy, x_noise, x_noise_pred, 
            alpha_noise, alpha_noise_pred, t, 
            return_components=False,
                ):

        if self.apply_reg or self.punish_tail_crossing:
            x_denoised = self.sampler.denoise_sample(x_noise_pred, x_noisy)
            x_decoded = self.bae_model.decode_z(x_denoised, z_ae_mode=True, denormalize_output=True,normalized_data=False)[0]

        if self.apply_reg:
            mean_reg = (torch.norm((x_decoded[:, 1:, 1:] - x_decoded[:, 1:, :-1]), dim=1)).mean()
        else:
            mean_reg = torch.tensor(0.0).to(x_noisy.device)
        
        if self.punish_tail_crossing:
            y_diff = x_decoded[:, 1, 1:int(x_decoded.shape[2]/8)] - torch.flip(x_decoded, [2])[:, 1, 1:int(x_decoded.shape[2]/8)]
            y_diff_loss = torch.where(y_diff < 0, torch.pow(y_diff,2), torch.zeros_like(y_diff)).mean(axis=1).mean()
            # print(f'Loss ydiff: {y_diff_loss.item()}')
            mean_reg += y_diff_loss

        if return_components:
            # Return the individual components of the loss function
            loss_x = F.mse_loss(x_noise_pred, x_noise)
            loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
            mean_reg = self.reg_factor*mean_reg
            total_loss = self.weights[0]*loss_x + self.weights[1]*loss_alpha + mean_reg 
            return total_loss, loss_x, loss_alpha, mean_reg
        else:
            total_loss = self.weights[0]*F.mse_loss(x_noise_pred, x_noise) + self.weights[1]*F.mse_loss(alpha_noise_pred, alpha_noise) + self.reg_factor*mean_reg
            return total_loss

    def _loss_traj_corr(self, batch_noised, return_components=False, **kwargs):
        x_noisy, x_noise, alpha_noisy, alpha_noise, param_train_b, airfoil_init_train_b, t, airfoil_opt_train_b, aoa_train_b = batch_noised
        alpha_opt = aoa_train_b
        airfoil_opt = airfoil_opt_train_b

        x_pred_opt_noise, alpha_pred_opt_noise = self.unet(airfoil_opt, alpha_opt, param_train_b, airfoil_init_train_b)
        
        loss_x = F.mse_loss(x_pred_opt_noise, torch.zeros_like(x_pred_opt_noise))
        loss_alpha = F.mse_loss(alpha_pred_opt_noise, torch.zeros_like(alpha_pred_opt_noise)) 
        if return_components:
            # Return the individual components of the loss function

            return self.weight_traj_corr*(self.weights[0]*loss_x + self.weights[1]*loss_alpha), self.weight_traj_corr*loss_x, self.weight_traj_corr*loss_alpha, torch.tensor(0.0).to(x_noisy.device)
        else:
            # predicted noise should be zero
            return self.weight_traj_corr*(self.weights[0]*loss_x + self.weights[1]*loss_alpha)
    
    def loss(self, batch_noised, return_components, **kwargs):
        x_noisy, x_noise, alpha_noisy, alpha_noise, param_train_b, airfoil_init_train_b, t, airfoil_opt_train_b, aoa_train_b = batch_noised
        x_noise_pred, alpha_noise_pred = self.unet(x_noisy, alpha_noisy, param_train_b, airfoil_init_train_b)
        loss_DDM = self._loss_DDM(x_noisy, x_noise, x_noise_pred, alpha_noise, alpha_noise_pred, t, return_components=return_components)
        loss_traj_corr = self._loss_traj_corr(batch_noised, return_components=return_components)
        # Add the two losses together accounting for the fact that each may return a tuple
        if return_components:
            return (loss_DDM[0] + loss_traj_corr[0], loss_DDM[1] + loss_traj_corr[1], loss_DDM[2] + loss_traj_corr[2], loss_DDM[3] + loss_traj_corr[3])
        else:
            return loss_DDM + loss_traj_corr

    def _noise_data(self, batch, device, **kwargs):
        airfoil_opt_train_b, aoa_train_b, param_train_b, airfoil_init_train_b, airfoil_traj_train_b, pct_train_b, aoa_traj_train_b = batch

        # Move the data to the device
        airfoil_opt_train_b = airfoil_opt_train_b.to(device)
        aoa_train_b = aoa_train_b.to(device)
        param_train_b = param_train_b.to(device).float()
        airfoil_init_train_b = airfoil_init_train_b.to(device)
        airfoil_traj_train_b = airfoil_traj_train_b.to(device)
        pct_train_b = pct_train_b.to(device)
        aoa_traj_train_b = aoa_traj_train_b.to(device)

        t = (1 - pct_train_b)*(self.sampler.T-1)

        # Round the time to the nearest integer
        t = t.round().long()

        # Get the noise and the noisy input
        x_noisy = airfoil_traj_train_b 
        x_noise = airfoil_traj_train_b - airfoil_opt_train_b 

        alpha_noisy = aoa_traj_train_b 
        alpha_noise = aoa_traj_train_b - aoa_train_b

        return x_noisy, x_noise, alpha_noisy, alpha_noise, param_train_b, airfoil_init_train_b, t, airfoil_opt_train_b, aoa_train_b,

class TrajCorrPerf(DDM_AoAInit):
    def __init__(self, unet, sampler, bae_model, weight_traj_corr=1, weight_perf= 1, **kwargs):
        super().__init__(unet, sampler, bae_model, **kwargs)
        self.weight_traj_corr = weight_traj_corr
        self.weight_perf = weight_perf
    
    def init_stats(self):
        epoch = 0
        current_loss = 0
        test_loss = np.array([])
        train_loss = np.array([])
        test_loss_epoch = np.array([])
        test_loss_x = np.array([])
        test_loss_AoA = np.array([])
        test_loss_mean_reg = np.array([])
        train_loss_epoch = np.array([])
        test_loss_perf = np.array([])
        stats = {'epoch': epoch, 'current_loss': current_loss, 'test_loss': test_loss, 'train_loss': train_loss,
                'test_loss_x': test_loss_x, 'test_loss_AoA':test_loss_AoA, 'test_loss_mean_reg':test_loss_mean_reg,
            'test_loss_epoch': test_loss_epoch, 'train_loss_epoch': train_loss_epoch, 'test_loss_perf': test_loss_perf}
        return stats 

    def _test_stats(self, epoch, dataloader_test, stats_intvl, device,**kwargs):

        self.stats['train_loss'] = np.append(self.stats['train_loss'], self.stats['current_loss'])
        self.stats['train_loss_epoch'] = np.append(self.stats['train_loss_epoch'], epoch)
        self.stats['epoch'] = epoch

        if not self.lr_scheduler == 'ReduceLROnPlateau' and not self.lr_scheduler == 'None':
            self.scheduler.step()

        # save at the end of each epoch
        if epoch % stats_intvl == 0:
            self.unet.eval()
            print(f"Epoch {epoch}, Loss = {self.stats['current_loss']}, Compute Time = {self.elapsed_time:.2f} s")
            # calculate test loss
            
            with torch.no_grad():
                for j, batch in enumerate(dataloader_test):
                    batch_noised = self._noise_data(batch, device, **kwargs)
                    loss, loss_x, loss_AoA, loss_mean_reg, loss_perf = self.loss(batch_noised, return_components=True, **kwargs)                 
                    self.stats['test_loss'] = np.append(self.stats['test_loss'], loss.item())
                    self.stats['test_loss_x'] = np.append(self.stats['test_loss_x'], loss_x.item())
                    self.stats['test_loss_AoA'] = np.append(self.stats['test_loss_AoA'], loss_AoA.item())
                    self.stats['test_loss_mean_reg'] = np.append(self.stats['test_loss_mean_reg'], loss_mean_reg.item())
                    self.stats['test_loss_epoch'] = np.append(self.stats['test_loss_epoch'], epoch)
                    self.stats['test_loss_perf'] = np.append(self.stats['test_loss_perf'], loss_perf.item())
                    break

            self.unet.train()
            if self.lr_scheduler == 'ReduceLROnPlateau':
                self.scheduler.step(loss)        

            print(f"Test Loss: Total = {loss.item()}",", x = ", loss_x.item(), ", AoA = ", loss_AoA.item(), ", Mean Reg = ", loss_mean_reg.item())
            print(f'Learning rate: {self.optimizer.param_groups[0]["lr"]:.2e}')

    def _plot_hook(self, 
                   epoch, dataloader_test, 
                   save_plots, plot_intvl, save_dir_plots,
                   scaler_params, scaler_aoas,
                   device, 
                   **kwargs
                   ):
        if epoch % plot_intvl == 0:
            self.unet.eval()
            # pick a random set of parameters from the test set
            try:
                idx = kwargs['idx']
            except:
                try:
                    plot_seed = kwargs['plot_seed']
                except:
                    plot_seed = 0
                np.random.seed(plot_seed)
                idx = np.random.randint(0, len(dataloader_test))
            batch = next(iter(dataloader_test))

            try:
                plot_images = kwargs['plot_images']
            except:
                plot_images = 3

            try:
                modeled = kwargs['modeled']
            except:
                modeled = False
            
            save_path_plots = os.path.join(save_dir_plots, f'epoch_{epoch}')
            
            with torch.no_grad():
                c_rand = batch[2][idx].unsqueeze(0).to(device).float()
                airfoil_init_rand = batch[3][idx].unsqueeze(0).to(device)
                c_print = c_rand.cpu().numpy()
                # scale the parameters back to the original scale
                c_print = scaler_params.inverse_transform(c_print)
                print(f'Parameters: Mach = {c_print[0,0]:.2f}, Re = {c_print[0,1]:.2f}, Cl = {c_print[0,2]:.2f}, Area = {c_print[0,3]:.2f}')
                plotting.sample_plot_image(
                    self.unet, epoch, self.sampler.sample_timestep, self.bae_model,
                        num_images=plot_images, T=self.sampler.T, dims=(1,airfoil_init_rand.shape[1],airfoil_init_rand.shape[2]),
                        save=save_plots, save_path=save_path_plots,
                        c=c_rand, device=device, alpha_mean_std=(scaler_aoas.mean, scaler_aoas.std),
                        airfoil_init=airfoil_init_rand,
                        xlim_dec=[-0.005, 1.005], ylim_dec=[-0.125,0.125],
                        modeled=modeled
                        )
            self.unet.train()

    def _loss_DDM(self,
            x_noisy, x_noise, x_noise_pred, 
            alpha_noise, alpha_noise_pred, t, 
            return_components=False,
                ):

        if self.apply_reg or self.punish_tail_crossing:
            x_denoised = self.sampler.denoise_sample(x_noise_pred, x_noisy)
            x_decoded = self.bae_model.decode_z(x_denoised, z_ae_mode=True, denormalize_output=True,normalized_data=False)[0]

        if self.apply_reg:
            mean_reg = (torch.norm((x_decoded[:, 1:, 1:] - x_decoded[:, 1:, :-1]), dim=1)).mean()
        else:
            mean_reg = torch.tensor(0.0).to(x_noisy.device)
        
        if self.punish_tail_crossing:
            y_diff = x_decoded[:, 1, 1:int(x_decoded.shape[2]/8)] - torch.flip(x_decoded, [2])[:, 1, 1:int(x_decoded.shape[2]/8)]
            y_diff_loss = torch.where(y_diff < 0, torch.pow(y_diff,2), torch.zeros_like(y_diff)).mean(axis=1).mean()
            # print(f'Loss ydiff: {y_diff_loss.item()}')
            mean_reg += y_diff_loss

        if return_components:
            # Return the individual components of the loss function
            loss_x = F.mse_loss(x_noise_pred, x_noise)
            loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
            mean_reg = self.reg_factor*mean_reg
            total_loss = self.weights[0]*loss_x + self.weights[1]*loss_alpha + self.reg_factor*mean_reg 
            return total_loss, loss_x, loss_alpha, mean_reg
        else:
            total_loss = self.weights[0]*F.mse_loss(x_noise_pred, x_noise) + self.weights[1]*F.mse_loss(alpha_noise_pred, alpha_noise) + self.reg_factor*mean_reg
            return total_loss

    def _loss_traj_corr(self, batch_noised, return_components=False, **kwargs):
        x_noisy, x_noise, alpha_noisy, alpha_noise, param_train_b, airfoil_init_train_b, t, airfoil_opt_train_b, aoa_train_b, perf_train_b = batch_noised
        alpha_opt = aoa_train_b
        airfoil_opt = airfoil_opt_train_b

        x_pred_opt_noise, alpha_pred_opt_noise, _ = self.unet(airfoil_opt, alpha_opt, param_train_b, airfoil_init_train_b)
        
        loss_x = F.mse_loss(x_pred_opt_noise, torch.zeros_like(x_pred_opt_noise))
        loss_alpha = F.mse_loss(alpha_pred_opt_noise, torch.zeros_like(alpha_pred_opt_noise)) 
        if return_components:
            # Return the individual components of the loss function

            return self.weight_traj_corr*(self.weights[0]*loss_x + self.weights[1]*loss_alpha), self.weight_traj_corr*loss_x, self.weight_traj_corr*loss_alpha, torch.tensor(0.0).to(x_noisy.device)
        else:
            # predicted noise should be zero
            return self.weight_traj_corr*(self.weights[0]*loss_x + self.weights[1]*loss_alpha)
    
    def loss(self, batch_noised, return_components, **kwargs):
        x_noisy, x_noise, alpha_noisy, alpha_noise, param_train_b, airfoil_init_train_b, t, airfoil_opt_train_b, aoa_train_b, perf_train_b = batch_noised
        x_noise_pred, alpha_noise_pred, perf_pred = self.unet(x_noisy, alpha_noisy, param_train_b, airfoil_init_train_b)
        loss_DDM = self._loss_DDM(x_noisy, x_noise, x_noise_pred, alpha_noise, alpha_noise_pred, t, return_components=return_components)
        loss_traj_corr = self._loss_traj_corr(batch_noised, return_components=return_components)
        loss_perf = F.mse_loss(perf_pred, perf_train_b)
        # Add the two losses together accounting for the fact that each may return a tuple
        if return_components:
            return (loss_DDM[0] + loss_traj_corr[0] + loss_perf*self.weight_perf, loss_DDM[1] + loss_traj_corr[1], loss_DDM[2] + loss_traj_corr[2], loss_DDM[3] + loss_traj_corr[3], loss_perf)
        else:
            return loss_DDM + loss_traj_corr + loss_perf*self.weight_perf

    def _noise_data(self, batch, device, **kwargs):
        airfoil_opt_train_b, aoa_train_b, param_train_b, airfoil_init_train_b, airfoil_traj_train_b, pct_train_b, aoa_traj_train_b, perf_train_b = batch

        # Move the data to the device
        airfoil_opt_train_b = airfoil_opt_train_b.to(device)
        aoa_train_b = aoa_train_b.to(device)
        param_train_b = param_train_b.to(device).float()
        airfoil_init_train_b = airfoil_init_train_b.to(device)
        airfoil_traj_train_b = airfoil_traj_train_b.to(device)
        pct_train_b = pct_train_b.to(device)
        aoa_traj_train_b = aoa_traj_train_b.to(device)
        perf_train_b = perf_train_b.to(device)

        t = (1 - pct_train_b)*(self.sampler.T-1)

        # Round the time to the nearest integer
        t = t.round().long()

        # Get the noise and the noisy input
        x_noisy = airfoil_traj_train_b 
        x_noise = airfoil_traj_train_b - airfoil_opt_train_b 

        alpha_noisy = aoa_traj_train_b 
        alpha_noise = aoa_traj_train_b - aoa_train_b

        return x_noisy, x_noise, alpha_noisy, alpha_noise, param_train_b, airfoil_init_train_b, t, airfoil_opt_train_b, aoa_train_b, perf_train_b
