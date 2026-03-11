"""" 
    File for a custom airfoil dataset class and associated functions
    Contains:
        - AirfoilDataset class
        - curvature_interpolation function
        - transform_latent function: scales the latent space (w, cp_x, cp_y) closer to [-1, 1]
        - ShapeDataset: same as AirfoilDataset but does not use other parameters
"""

import numpy as np
import os
import torch
from scipy.integrate import cumtrapz
from scipy.interpolate import interp1d, splev, splprep
from torch.utils.data import Dataset


class AirfoilDataset(Dataset):

    def __init__(self, inp_paras, airfoils_opt, aoas_opt, airfoils_init=None, airfoils_traj=None, aoas_traj=None,
                 device='cpu', 
                 inp_paras_mean_std = (0, 1), aoas_opt_mean_std = (0, 1),
                 aoas_traj_mean_std = None,
                 output_mode='conditional'):
        super().__init__()
        # Input format:
        # inp_paras: [B, 4] M, Re, Cl, area_target
        # airfoils_opt: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        # aoas_opt: [B]
        # Output format:
        # inp_paras: [B, 4] M, Cl, Re, area_target
        # airfoils_opt: [B, 2, 192] or [B, 3, N] 
        # aoas_opt: [B, 1]
        # airfoils_traj: [B, N_traj, 2, 192] or [B, N_traj, 3, N]

        self.device = device
        self.output_mode = output_mode
        self.airfoils_traj = None
        self.airfoils_init = None

        if airfoils_traj is not None:
            
            if airfoils_traj.dim() > 3:
                self.choose_on_traj = True
                # Duplicate inp_paras and airfoils_opt and aoas_opt, for each point on the trajectory
                # ex: for two points on the trajectory:
                #  inp_paras = [inp_paras, inp_paras], airfoils_opt = [airfoils_opt, airfoils_opt], 
                #  aoas_opt = [aoas_opt, aoas_opt], airfoils_traj = [airfoils_traj[:,0,:,:], airfoils_traj[:,1,:,:]]
                N_traj = airfoils_traj.shape[1]
                inp_paras = np.repeat(inp_paras, N_traj, axis=0)
                airfoils_opt = np.repeat(airfoils_opt, N_traj, axis=0)
                aoas_opt = np.repeat(aoas_opt, N_traj, axis=0)
                if airfoils_init is not None:
                    airfoils_init = np.repeat(airfoils_init, N_traj, axis=0)

                # Take the corresponding trajectory for each point, i.e [airfoils_traj[:,0,:,:], airfoils_traj[:,1,:,:], ...]
                self.airfoils_traj = airfoils_traj.swapaxes(0, 1)
                self.airfoils_traj = airfoils_traj.reshape(-1, *airfoils_traj.shape[2:])
            
            self.airfoils_traj = torch.Tensor(
                airfoils_traj, 
                device=device)
            
        if aoas_traj is not None:
            self.aoas_traj = torch.Tensor(
                aoas_traj, 
                device=device)
            self.aoas_traj_mean = aoas_traj_mean_std[0]
            self.aoas_traj_std = aoas_traj_mean_std[1]
            self.aoas_traj = (self.aoas_traj - self.aoas_traj_mean) / self.aoas_traj_std

        self.inp_paras = torch.Tensor(
            inp_paras, device=device)
        self.airfoils = torch.Tensor(
            airfoils_opt, 
            device=device)
        self.aoas_opt = torch.Tensor(
            aoas_opt, device=device).reshape(-1, 1)
        if airfoils_init is not None:
            self.airfoils_init = torch.Tensor(
                airfoils_init, 
                device=device)
    
        self.aoas_opt_mean = aoas_opt_mean_std[0]
        self.aoas_opt_std = aoas_opt_mean_std[1]
        self.aoas_opt = (self.aoas_opt - self.aoas_opt_mean) / self.aoas_opt_std
        self.inp_paras_mean = inp_paras_mean_std[0]
        self.inp_paras_std = inp_paras_mean_std[1]
        self.inp_paras = (self.inp_paras - self.inp_paras_mean) / self.inp_paras_std

    def change_device(self, device):
        # if you just want to put all the data on the same device before training
        self.device = device
        self.inp_paras = self.inp_paras.to(device)
        self.airfoils = self.airfoils.to(device)
        self.aoas_opt = self.aoas_opt.to(device)
        if self.airfoils_traj is not None:
            self.airfoils_traj = self.airfoils_traj.to(device)
        if self.airfoils_init is not None:
            self.airfoils_init = self.airfoils_init.to(device)

    def get_stats(self):
        if self.cat_paras:
            return self.inp_paras_mean, self.inp_paras_std
        else:
            return self.inp_paras_mean, self.inp_paras_std, self.aoas_opt_mean, self.aoas_opt_std
        
    def change_output_mode(self, output_mode):
        self.output_mode = output_mode 

    def __getitem__(self, index):
        out_airfoil = self.airfoils[index]
        out_aoa = self.aoas_opt[index]
        out_inp_para = self.inp_paras[index]

        if self.output_mode == 'unconditional':
            return out_airfoil
        elif self.output_mode == 'unconditional_AoA':
            return out_airfoil, out_aoa
        elif self.output_mode == 'conditional' and self.airfoils_traj is not None and self.airfoils_init is not None:
            return out_airfoil, out_aoa, out_inp_para, self.airfoils_init[index], self.airfoils_traj[index]
        elif self.output_mode == 'conditional' and self.airfoils_traj is not None:
            return out_airfoil, out_aoa, out_inp_para, self.airfoils_traj[index]
        elif self.output_mode == 'conditional' and self.airfoils_init is not None:
            return out_airfoil, out_aoa, out_inp_para, self.airfoils_init[index]
        elif self.output_mode == 'conditional':
            return out_airfoil, out_aoa, out_inp_para
    
    def __len__(self):
        return len(self.inp_paras)
    

def curvature_interpolation(Q, N, k, D=20, resolution=1000):
    r"""Interpolate N points whose concentration is based on curvature. 

    Args:
        Q: Existing points to be interpolated.
        N: Number of data points to produce.
        k: Degree of spline.
        D: Shifting constant. The higher the more uniform the data points are.
    """
    tck, u = splprep(Q, u=None, k=k, s=1e-6, per=0, full_output=0)
    uu = np.linspace(u.min(), u.max(), resolution)
    x, y = splev(uu, tck, der=0)
    dx, dy = splev(uu, tck, der=1)
    ddx, ddy = splev(uu, tck, der=2)
    cv = np.abs(ddx*dy - dx*ddy)/(dx*dx + dy*dy)**1.5 + D
    cv_int = cumtrapz(cv, uu, initial=0)
    fcv = interp1d(cv_int, uu)
    cv_int_samples = np.linspace(0, cv_int.max(), N)
    u_new = fcv(cv_int_samples)
    x_new, y_new = splev(u_new, tck, der=0)
    xy_new = np.vstack((x_new, y_new))
    return xy_new

class AirfoilTransform:
    def __init__(self, w_scale=1, w_shift=0, cp_scale=(2, 6), cp_shift=(-1, 0)):
        self.w_scale = w_scale
        self.w_shift = w_shift
        self.cp_scale = cp_scale
        self.cp_shift = cp_shift

    def forward_transform(self, latent):
        """ Scales the latent space (w, cp_x, cp_y) closer to [-1, 1] 
        
        Args:
            latent: Latent space to be transformed. [B, 3, N] (w, cp_x, cp_y)
            w_scale: Scaling factor for w.
            cp_scale: Scaling factor for cpx and cpy. (cpx_scale, cpy_scale)
            cp_shift: Shifting factor for cpx and cpy. (cpx_shift, cpy_shift)
        """
        # # x scale and shift
        # latent[:, 1, :] = latent[:, 1, :] * self.cp_scale[0] + self.cp_shift[0]
        # # y scale and shift
        # latent[:, 2, :] = latent[:, 2, :] * self.cp_scale[1] + self.cp_shift[1]
        # # w scale
        # latent[:, 0, :] = latent[:, 0, :] * self.w_scale + self.w_shift

        # x scale and shift
        latent[:, 1, :] = (latent[:, 1, :] - self.cp_shift[0]) / self.cp_scale[0] 
        # y scale and shift
        latent[:, 2, :] = (latent[:, 2, :] - self.cp_shift[1]) / self.cp_scale[1]
        # w scale
        latent[:, 0, :] = (latent[:, 0, :] - self.w_shift) / self.w_scale


        return latent
    
    def reverse_transform(self, latent):
        """ Reverse the scaling of the latent space (w, cp_x, cp_y) back to original space. 
        
        Args:
            latent: Latent space to be transformed. [B, 3, N] (w, cp_x, cp_y)
            w_scale: Scaling factor for w.
            cp_scale: Scaling factor for cpx and cpy. (cpx_scale, cpy_scale)
            cp_shift: Shifting factor for cpx and cpy. (cpx_shift, cpy_shift)
        """
        # w scale
        latent[:, 0, :] = latent[:, 0, :] * self.w_scale + self.w_shift
        # x scale and shift
        latent[:, 1, :] = latent[:, 1, :] * self.cp_scale[0] + self.cp_shift[0]
        # y scale and shift
        latent[:, 2, :] = latent[:, 2, :] * self.cp_scale[1] + self.cp_shift[1]

        return latent

class ShapeDataset(Dataset):
    def __init__(self, shapes, fourier_shapes=None, device='cpu'):
        super().__init__()
        self.device = device

        self.shapes = torch.tensor(
            shapes, 
            device=device, dtype=torch.float
        )
        if fourier_shapes is not None:
            self.fourier_shapes = torch.tensor(
                fourier_shapes, 
                device=device, dtype=torch.float
            )
        else:
            self.fourier_shapes = None

    def change_output_mode(self, output_mode):
        self.output_mode = output_mode 

    def __getitem__(self, index):
        out_shapes = self.shapes[index]
        if self.fourier_shapes is not None:
            out_fourier_shapes = self.fourier_shapes[index]
            return out_shapes, out_fourier_shapes
        else:
            return out_shapes
    
    def __len__(self):
        return len(self.shapes)