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
from scipy.integrate import cumulative_trapezoid as cumtrapz
from scipy.interpolate import interp1d, splev, splprep
from torch.utils.data import Dataset
import pickle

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

def process_coords(coords: np.ndarray):

    print("process coords: ", coords.shape)

    # First check for cross over points between the upper and lower surfaces, and get the lowest x value where this happens
    
    len_c = coords.shape[2] # B, 2, len
    # # Exclude the first and last points
    ids = np.arange(0, len_c)

    # print("coords_test: ", coords_test.shape)
    coords_upper = coords[:, :, 1:int(len_c/2)]
    upper_ids = ids[1:int(len_c/2)]
    coords_lower = coords[:, :, int(len_c/2):-1]
    lower_ids = ids[int(len_c/2):-1]
    # Flip the lower surface so that the x values are increasing
    coords_lower_flp = np.flip(coords_lower, axis=2)

    coords_diff = coords_upper - coords_lower_flp
    for i in range(0, coords_diff.shape[0]):
        if np.any(coords_diff[i, 1, :] < 0):
            # Get the indicies where the y value is less than 0
            cross_over_upper_idx = np.where(coords_diff[i, 1, :] < 0)[0][-1] + 10
            cross_over_y_upper = coords_upper[i, 1, cross_over_upper_idx]
            # All y values below this index should be a straight line to the trailing edge (1,0)
            # i.e a linear interpolation between the last point before the crossover and the trailing edge
            # coords_upper decreases in x, 
            coords_upper_insert = np.linspace(0, cross_over_y_upper, len(coords_upper[i, 1, :cross_over_upper_idx]) + 2)
            coords_upper[i, 1, :cross_over_upper_idx] = coords_upper_insert[1:-1]
            # print("coords upper insert", coords_upper_insert[1:-1].shape)
            # print("cross over x upper: ", coords_upper[i, 0, cross_over_upper_idx])
            # print("cross over y upper: ", coords_upper[i, 1, cross_over_upper_idx])

            cross_over_lower_idx = np.arange(0, coords_lower.shape[-1])[-cross_over_upper_idx]
            # print("cross over x lower: ", coords_lower[i, 0, cross_over_lower_idx])
            # print("cross over y lower: ", coords_lower[i, 1, cross_over_lower_idx])
            # Now replace lower values
            cross_over_y_lower = coords_lower[i, 1, cross_over_lower_idx]
            coords_lower_insert = np.linspace(cross_over_y_lower, 0, len(coords_lower[i, 1, cross_over_lower_idx:]) + 1)
            # print("coords lower insert", coords_lower_insert[1:-1])
            # print("coords upper insert", coords_upper_insert[1:-1])

            # print("coords lower", coords_lower[i, 1, cross_over_lower_idx+1:].shape)
            coords_lower[i, 1, cross_over_lower_idx+1:] = coords_lower_insert[1:-1]

            # print(coords_upper[i].shape)
            # print(coords_lower[i].shape)
            # print(coords.shape)
            # print(coords_upper[i,:,:].shape)
            # print(coords[i, :, upper_ids].shape)
            # print(coords[i, :, lower_ids].shape)

            coords_diff_new = coords_upper[i,1,:] - coords_lower[i,1,:]
            # print("min diff new: ", np.min(coords_diff_new))
                  
            coords[i,:,upper_ids] = coords_upper[i, :].swapaxes(0,1)
            coords[i,:,lower_ids] = coords_lower[i, :].swapaxes(0,1)

    Q=coords
    N=201 
    k=3
    D=10
    resolution=1000

    Q_n = np.zeros((Q.shape[0], 2, N))
    for i in range(0, Q.shape[0]):
        Q_v = Q[i]
        Q_v = curvature_interpolation(Q_v, N, k, D, resolution)
        Q_n[i] = Q_v

    coords_processed = Q_n

    # Normalize the airfoil such that the leading edge is at (0,0) and the trailing edge is at (1,0)
    for i in range(0, coords_processed.shape[0]):
        # Get the max and min x values
        x_max = np.max(coords_processed[i,0,:])
        x_min = np.min(coords_processed[i,0,:])
        # Shift the x values to the left by x_min
        # We need max to be 1, and min to be 0
        # First shift so the min is at 0
        coords_processed[i,0,:] = coords_processed[i,0,:] - x_min
        # Then scale so the chord is 1
        coords_processed[i,0,:] = coords_processed[i,0,:] / (x_max - x_min)

    # Set first and last points to (1,0)
    coords_processed[:,0,0] = 1
    coords_processed[:,1,0] = 0

    coords_processed[:,0,-1] = 1
    coords_processed[:,1,-1] = 0

    coords_processed = np.swapaxes(coords_processed, 1, 2)

    return coords_processed
class AirfoilDataset(Dataset):
    def __init__(self, airfoils_opt, aoas_opt, inp_paras,
                 inp_paras_mean_std = (0, 1), aoas_opt_mean_std = (0, 1),
                 device='cpu', output_mode='conditional'
                 ):
        """ Dataset for airfoil optimization.
        @param airfoils_opt: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param aoas_opt: [B]
        @param inp_paras: [B, 4] M, Re, Cl, area_target
        @param inp_paras_mean_std: mean and std of the input parameters
        @param aoas_opt_mean_std: mean and std of the aoas_opt
        @param device: device to put the data on
        @param output_mode: 'conditional' or 'unconditional' depending on whether the input parameters are included
        """
        
        super().__init__()
        # Input format:
        # airfoils_opt: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        # aoas_opt: [B]
        # inp_paras: [B, 4] M, Re, Cl, area_target
        # Output format:
        # airfoils_opt: [B, 2, 192] or [B, 3, N] 
        # aoas_opt: [B, 1]
        # inp_paras: [B, 4] M, Cl, Re, area_target

        self.device = device
        self.output_mode = output_mode
        self.inp_paras = torch.tensor(
            inp_paras.astype(np.float32), device=device)
        self.airfoils = torch.tensor(
            airfoils_opt.astype(np.float32), 
            device=device)
        self.aoas_opt = torch.tensor(
            aoas_opt.astype(np.float32), device=device).reshape(-1, 1)
    
        self.aoas_mean_std = aoas_opt_mean_std
        self.inp_paras_mean_std = inp_paras_mean_std

        self.aoas_opt_mean = torch.tensor(aoas_opt_mean_std[0], device=device, dtype=torch.float32)
        self.aoas_opt_std = torch.tensor(aoas_opt_mean_std[1], device=device, dtype=torch.float32)
        self.aoas_opt = (self.aoas_opt - self.aoas_opt_mean) / self.aoas_opt_std
        self.inp_paras_mean = torch.tensor(inp_paras_mean_std[0], device=device, dtype=torch.float32)
        self.inp_paras_std = torch.tensor(inp_paras_mean_std[1], device=device, dtype=torch.float32)
        self.inp_paras = (self.inp_paras - self.inp_paras_mean) / self.inp_paras_std

    def change_device(self, device):
        # if you just want to put all the data on the same device before training
        self.device = device
        self.inp_paras = self.inp_paras.to(device)
        self.airfoils = self.airfoils.to(device)
        self.aoas_opt = self.aoas_opt.to(device)
    
    def save(self, path, prefix='', format='pt'):
        if format != 'pt' and format != 'npy':
            raise ValueError('Format not recognized. Please use "pt" or "npy".')
        
        if isinstance(path, list):
            path = os.path.join(*path)

        if format == 'pt':
            torch.save(self.airfoils, os.path.join(path, prefix + 'airfoils.pt'))
            torch.save(self.aoas_opt, os.path.join(path, prefix + 'aoas_opt.pt'))
            torch.save(self.inp_paras, os.path.join(path, prefix + 'inp_paras.pt'))
        elif format == 'npy':
            np.save(os.path.join(path, prefix + 'airfoils.npy'), self.airfoils.cpu().numpy())
            np.save(os.path.join(path, prefix + 'aoas_opt.npy'), self.aoas_opt.cpu().numpy())
            np.save(os.path.join(path, prefix + 'inp_paras.npy'), self.inp_paras.cpu().numpy())

    def get_stats(self):
        return (self.aoas_opt_mean, self.aoas_opt_std), (self.inp_paras_mean, self.inp_paras_std)
        
    def change_output_mode(self, output_mode):
        self.output_mode = output_mode 

    def __getitem__(self, index):
        out_airfoil = self.airfoils[index]
        out_aoa = self.aoas_opt[index]
        out_inp_para = self.inp_paras[index]

        if self.output_mode == 'unconditional':
            return out_airfoil, out_aoa
        elif self.output_mode == 'conditional':
            return out_airfoil, out_aoa, out_inp_para
        else:
            # Give an error if the output mode is not recognized
            raise ValueError('Output mode not recognized. Please use "unconditional" or "conditional".')
    
    def __len__(self):
        return len(self.inp_paras)

class AirfoilDatasetInit(AirfoilDataset):

    def __init__(self, airfoils_opt, aoas_opt, inp_paras, airfoils_init, 
                 inp_paras_mean_std = (0, 1), aoas_opt_mean_std = (0, 1),
                 device='cpu', output_mode='conditional'
                 ):
        """ Airfoil dataset with initial airfoil data.
        @param airfoils_opt: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param aoas_opt: [B]
        @param inp_paras: [B, 4] M, Re, Cl, area_target
        @param airfoils_init: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param inp_paras_mean_std: mean and std of the input parameters
        @param aoas_opt_mean_std: mean and std of the aoas_opt
        @param device: device to put the data on
        @param output_mode: 'conditional' or 'unconditional' depending on whether the input parameters are included
        """
    
        # Input format:
        # airfoils_opt: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        # aoas_opt: [B]
        # inp_paras: [B, 4] M, Re, Cl, area_target
        # airfoils_init: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        # Output format:
        # airfoils_opt: [B, 2, 192] or [B, 3, N] 
        # aoas_opt: [B, 1]
        # inp_paras: [B, 4] M, Cl, Re, area_target
        # airfoils_init: [B, 2, 192] or [B, 3, N]

        super().__init__(
            airfoils_opt, aoas_opt, inp_paras, 
            inp_paras_mean_std, aoas_opt_mean_std,
            device, output_mode
        )

        self.airfoils_init = torch.tensor(  
            airfoils_init.astype(np.float32), 
            device=device
        )

    def change_device(self, device):
        # if you just want to put all the data on the same device before training
        self.device = device
        self.inp_paras = self.inp_paras.to(device)
        self.airfoils = self.airfoils.to(device)
        self.aoas_opt = self.aoas_opt.to(device)
        self.airfoils_init = self.airfoils_init.to(device)
    
    def save(self, path, prefix='', format='pt'):
        # Add airfoils_init to the save function in addition to the parent class attributes
        super().save(path, prefix=prefix, format=format)
        if isinstance(path, list):
            path = os.path.join(*path)
        if format == 'pt':
            torch.save(self.airfoils_init, os.path.join(path, prefix + 'airfoils_init.pt'))
        elif format == 'npy':
            np.save(os.path.join(path, prefix + 'airfoils_init.npy'), self.airfoils_init.cpu().numpy())
    
    def process_airfoil_coords(self, coords):
        return process_coords(coords)
    
    def return_processed_airfoils(self, init=False):
        if init:
            return self.process_airfoil_coords(self.airfoils_init.cpu().numpy())
        else:
            return self.process_airfoil_coords(self.airfoils.cpu().numpy())

    def return_processed_scalars_dict(self, init=False):
        # Shoestring method to calculate areas
        # area_gen = 0.5*torch.abs(torch.sum(self.airfoils[:,0,:-1]*self.airfoils[:,1,1:],dim=1) - torch.sum(self.airfoils[:,0,1:]*self.airfoils[:,1,:-1],dim=1)).cpu().numpy()
        params = self.inp_paras.cpu().numpy()
        # area_ratio = area_gen / params[:,3]
        aoas = self.aoas_opt.cpu().numpy()
        # Return a dictionary of arrays with the processed scalars
        # Save aoas under the key 'alpha'
        # Params are saved under the keys 'mach', 'reynolds', 'mycl', 'area_target'
        scalars_dict = {
            'alpha': aoas
        }
        for i, key in enumerate(['mach', 'reynolds', 'mycl', 'area_target']):
            scalars_dict[key] = params[:, i]
        return scalars_dict
    
    def save_processed_data(self, path, prefix=''):
        # Saves the processed airfoils in npy format, and the processed scalars in a dictionary pkl
        if isinstance(path, list):
            path = os.path.join(*path)
        np.save(os.path.join(path, prefix + 'airfoils.npy'), self.return_processed_airfoils())
        scalars_dict = self.return_processed_scalars_dict()
        with open(os.path.join(path, prefix + 'scalars_dict.pkl'), 'wb') as f:
            pickle.dump(scalars_dict, f)

    def __getitem__(self, index):
        out_airfoil = self.airfoils[index]
        out_aoa = self.aoas_opt[index]
        out_inp_para = self.inp_paras[index]
        out_airfoil_init = self.airfoils_init[index]

        if self.output_mode == 'unconditional':
            return out_airfoil, out_aoa
        elif self.output_mode == 'conditional':
            return out_airfoil, out_aoa, out_inp_para, out_airfoil_init
        else:
            # Give an error if the output mode is not recognized
            raise ValueError('Output mode not recognized. Please use "unconditional" or "conditional".')

class AirfoilDatasetInitTraj(AirfoilDataset):

    def __init__(self, airfoils_opt, aoas_opt, inp_paras, airfoils_init, 
                 airfoils_traj, case_ids, pcts,
                 inp_paras_mean_std = (0, 1), aoas_opt_mean_std = (0, 1),
                 device='cpu', output_mode='conditional'
                 ):
        """ Airfoil dataset with initial airfoil data.
        B: Total number of trajectory airfoils,
        Bc: Number of airfoil cases 
        @param airfoils_opt: [Bc, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param aoas_opt: [Bc]
        @param inp_paras: [Bc, 4] M, Re, Cl, area_target
        @param airfoils_init: [Bc, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param airfoils_traj: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param case_ids: [B] case ids for each trajectory airfoil mapping B -> Bc
        @param pcts: [B] percentage of the trajectory airfoil in the case airfoil
        @param inp_paras_mean_std: mean and std of the input parameters
        @param aoas_opt_mean_std: mean and std of the aoas_opt
        @param device: device to put the data on
        @param output_mode: 'conditional' or 'unconditional' depending on whether the input parameters are included
        """
    
        # Input format:
        # airfoils_opt: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        # aoas_opt: [B]
        # inp_paras: [B, 4] M, Re, Cl, area_target
        # airfoils_init: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        # Output format:
        # airfoils_opt: [B, 2, 192] or [B, 3, N] 
        # aoas_opt: [B, 1]
        # inp_paras: [B, 4] M, Cl, Re, area_target
        # airfoils_init: [B, 2, 192] or [B, 3, N]

        super().__init__(
            airfoils_opt, aoas_opt, inp_paras, 
            inp_paras_mean_std, aoas_opt_mean_std,
            device, output_mode
        )

        self.airfoils_init = torch.tensor(  
            airfoils_init.astype(np.float32), 
            device=device
        )

        self.airfoils_traj = torch.tensor(
            airfoils_traj.astype(np.float32),
            device=device
        )

        self.case_ids = torch.tensor(
            case_ids.astype(np.int64),
            device=device
        )

        self.pcts = torch.tensor(
            pcts.astype(np.float32),
            device=device
        )

    def change_device(self, device):
        # if you just want to put all the data on the same device before training
        self.device = device
        self.inp_paras = self.inp_paras.to(device)
        self.airfoils = self.airfoils.to(device)
        self.aoas_opt = self.aoas_opt.to(device)
        self.airfoils_init = self.airfoils_init.to(device)
        self.airfoils_traj = self.airfoils_traj.to(device)
        self.case_ids = self.case_ids.to(device)
        self.pcts = self.pcts.to(device)
    
    def __len__(self):
        return len(self.airfoils_traj)

    def __getitem__(self, index):
        index_Bc = self.case_ids[index]

        out_airfoil = self.airfoils[index_Bc]
        out_aoa = self.aoas_opt[index_Bc]
        out_inp_para = self.inp_paras[index_Bc]
        out_airfoil_init = self.airfoils_init[index_Bc]

        out_airfoil_traj = self.airfoils_traj[index]
        out_pct = self.pcts[index]
        
        return out_airfoil, out_aoa, out_inp_para, out_airfoil_init, out_airfoil_traj, out_pct
class AirfoilDatasetAoAInitTraj(AirfoilDataset):

    def __init__(self, airfoils_opt, aoas_opt, inp_paras, airfoils_init, 
                 airfoils_traj, case_ids, pcts, aoas_traj,
                 inp_paras_mean_std = (0, 1), aoas_opt_mean_std = (0, 1),
                 device='cpu', output_mode='conditional'
                 ):
        """ Airfoil dataset with initial airfoil data.
        B: Total number of trajectory airfoils,
        Bc: Number of airfoil cases 
        @param airfoils_opt: [Bc, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param aoas_opt: [Bc]
        @param inp_paras: [Bc, 4] M, Re, Cl, area_target
        @param airfoils_init: [Bc, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param airfoils_traj: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param case_ids: [B] case ids for each trajectory airfoil mapping B -> Bc
        @param pcts: [B] percentage of the trajectory airfoil in the case airfoil
        @param inp_paras_mean_std: mean and std of the input parameters
        @param aoas_opt_mean_std: mean and std of the aoas_opt
        @param device: device to put the data on
        @param output_mode: 'conditional' or 'unconditional' depending on whether the input parameters are included
        """
    
        # Input format:
        # airfoils_opt: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        # aoas_opt: [B]
        # inp_paras: [B, 4] M, Re, Cl, area_target
        # airfoils_init: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        # Output format:
        # airfoils_opt: [B, 2, 192] or [B, 3, N] 
        # aoas_opt: [B, 1]
        # inp_paras: [B, 4] M, Cl, Re, area_target
        # airfoils_init: [B, 2, 192] or [B, 3, N]
        super().__init__(
            airfoils_opt, aoas_opt, inp_paras, 
            inp_paras_mean_std, aoas_opt_mean_std,
            device, output_mode
        )

        self.airfoils_init = torch.tensor(  
            airfoils_init.astype(np.float32), 
            device=device
        )

        self.airfoils_traj = torch.tensor(
            airfoils_traj.astype(np.float32),
            device=device
        )

        self.case_ids = torch.tensor(
            case_ids.astype(np.int64),
            device=device
        )

        self.pcts = torch.tensor(
            pcts.astype(np.float32),
            device=device
        )

        self.aoas_traj = torch.tensor(
            aoas_traj.astype(np.float32),
            device=device
        ).reshape(-1, 1)

    def change_device(self, device):
        # if you just want to put all the data on the same device before training
        self.device = device
        self.inp_paras = self.inp_paras.to(device)
        self.airfoils = self.airfoils.to(device)
        self.aoas_opt = self.aoas_opt.to(device)
        self.airfoils_init = self.airfoils_init.to(device)
        self.airfoils_traj = self.airfoils_traj.to(device)
        self.case_ids = self.case_ids.to(device)
        self.pcts = self.pcts.to(device)
    
    def __len__(self):
        return len(self.airfoils_traj)

    def __getitem__(self, index):
        index_Bc = self.case_ids[index]

        out_airfoil = self.airfoils[index_Bc]
        out_aoa = self.aoas_opt[index_Bc]
        out_inp_para = self.inp_paras[index_Bc]
        out_airfoil_init = self.airfoils_init[index_Bc]

        out_airfoil_traj = self.airfoils_traj[index]
        out_pct = self.pcts[index]
        out_aoa_traj = self.aoas_traj[index]
        
        return out_airfoil, out_aoa, out_inp_para, out_airfoil_init, out_airfoil_traj, out_pct, out_aoa_traj
    
class AirfoilDatasetAoAInitTrajPerf(AirfoilDataset):

    def __init__(self, airfoils_opt, aoas_opt, inp_paras, airfoils_init, 
                 airfoils_traj, case_ids, pcts, aoas_traj, performance_traj,
                 inp_paras_mean_std = (0, 1), aoas_opt_mean_std = (0, 1),
                 perf_mean_std = (0, 1),
                 device='cpu', output_mode='conditional'
                 ):
        """ Airfoil dataset with initial airfoil data.
        B: Total number of trajectory airfoils,
        Bc: Number of airfoil cases 
        @param airfoils_opt: [Bc, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param aoas_opt: [Bc]
        @param inp_paras: [Bc, 4] M, Re, Cl, area_target
        @param airfoils_init: [Bc, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param airfoils_traj: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        @param case_ids: [B] case ids for each trajectory airfoil mapping B -> Bc
        @param pcts: [B] percentage of the trajectory airfoil in the case airfoil
        @param inp_paras_mean_std: mean and std of the input parameters
        @param aoas_opt_mean_std: mean and std of the aoas_opt
        @param device: device to put the data on
        @param output_mode: 'conditional' or 'unconditional' depending on whether the input parameters are included
        """
    
        # Input format:
        # airfoils_opt: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        # aoas_opt: [B]
        # inp_paras: [B, 4] M, Re, Cl, area_target
        # airfoils_init: [B, 2, 192] (x, y) or [B, 3, N] (cp_w, cp_x, cp_y)
        # Output format:
        # airfoils_opt: [B, 2, 192] or [B, 3, N] 
        # aoas_opt: [B, 1]
        # inp_paras: [B, 4] M, Cl, Re, area_target
        # airfoils_init: [B, 2, 192] or [B, 3, N]
        super().__init__(
            airfoils_opt, aoas_opt, inp_paras, 
            inp_paras_mean_std, aoas_opt_mean_std,
            device, output_mode
        )

        self.airfoils_init = torch.tensor(  
            airfoils_init.astype(np.float32), 
            device=device
        )

        self.airfoils_traj = torch.tensor(
            airfoils_traj.astype(np.float32),
            device=device
        )

        self.case_ids = torch.tensor(
            case_ids.astype(np.int64),
            device=device
        )

        self.pcts = torch.tensor(
            pcts.astype(np.float32),
            device=device
        )

        self.aoas_traj = torch.tensor(
            aoas_traj.astype(np.float32),
            device=device
        ).reshape(-1, 1)

        self.performance_traj = torch.tensor(
            performance_traj.astype(np.float32),
            device=device
        )

        self.perf_mean_std = perf_mean_std
        self.performance_traj_mean = torch.tensor(perf_mean_std[0], device=device, dtype=torch.float32)
        self.performance_traj_std = torch.tensor(perf_mean_std[1], device=device, dtype=torch.float32)
        self.performance_traj = (self.performance_traj - self.performance_traj_mean) / self.performance_traj_std
        
    def change_device(self, device):
        # if you just want to put all the data on the same device before training
        self.device = device
        self.inp_paras = self.inp_paras.to(device)
        self.airfoils = self.airfoils.to(device)
        self.aoas_opt = self.aoas_opt.to(device)
        self.airfoils_init = self.airfoils_init.to(device)
        self.airfoils_traj = self.airfoils_traj.to(device)
        self.case_ids = self.case_ids.to(device)
        self.pcts = self.pcts.to(device)
        self.aoas_traj = self.aoas_traj.to(device)
        self.performance_traj = self.performance_traj.to(device)
    
    def __len__(self):
        return len(self.airfoils_traj)

    def __getitem__(self, index):
        index_Bc = self.case_ids[index]

        out_airfoil = self.airfoils[index_Bc]
        out_aoa = self.aoas_opt[index_Bc]
        out_inp_para = self.inp_paras[index_Bc]
        out_airfoil_init = self.airfoils_init[index_Bc]

        out_airfoil_traj = self.airfoils_traj[index]
        out_pct = self.pcts[index]
        out_aoa_traj = self.aoas_traj[index]

        out_performance_traj = self.performance_traj[index]
        
        return out_airfoil, out_aoa, out_inp_para, out_airfoil_init, out_airfoil_traj, out_pct, out_aoa_traj, out_performance_traj

class ConditionalDataset(Dataset):
    def __init__(self, inp_paras,
                 inp_paras_mean_std = (0, 1),
                 device='cpu'
                 ):
        """ Dataset for airfoil optimization.
        @param inp_paras: [B, 4] M, Re, Cl, area_target
        @param inp_paras_mean_std: mean and std of the input parameters
        @param device: device to put the data on
        """
        
        super().__init__()
        # Input format:
        # inp_paras: [B, 4] M, Re, Cl, area_target
        # Output format:
        # inp_paras: [B, 4] M, Cl, Re, area_target

        self.device = device
        self.inp_paras_mean_std = inp_paras_mean_std
        self.inp_paras_mean = torch.tensor(inp_paras_mean_std[0], device=device, dtype=torch.float32)
        self.inp_paras_std = torch.tensor(inp_paras_mean_std[1], device=device, dtype=torch.float32)
        self.inp_paras = torch.tensor(
            inp_paras.astype(np.float32), device=device)
        self.inp_paras = (self.inp_paras - self.inp_paras_mean) / self.inp_paras_std

    def change_device(self, device):
        # if you just want to put all the data on the same device before training
        self.device = device
        self.inp_paras = self.inp_paras.to(device)

    def get_stats(self):
        return (self.inp_paras_mean, self.inp_paras_std)
        
    def __getitem__(self, index):
        out_inp_para = self.inp_paras[index]

        return out_inp_para

    def __len__(self):
        return len(self.inp_paras)

class ConditionalDatasetInit(ConditionalDataset):
    
        def __init__(self, inp_paras, airfoils_init,
                    inp_paras_mean_std = (0, 1),
                    device='cpu'
                    ):
            """ Dataset for airfoil optimization.
            @param inp_paras: [B, 4] M, Re, Cl, area_target
            @param inp_paras_init: [B, 4] M, Re, Cl, area_target
            @param inp_paras_mean_std: mean and std of the input parameters
            @param device: device to put the data on
            """
            
            super().__init__(
                inp_paras, inp_paras_mean_std, device
            )
    
            self.airfoils_init = torch.tensor(
                airfoils_init.astype(np.float32), 
                device=device
            )
    
        def change_device(self, device):
            # if you just want to put all the data on the same device before training
            self.device = device
            self.inp_paras = self.inp_paras.to(device)
            self.airfoils_init = self.airfoils_init.to(device)
    
        def __getitem__(self, index):
            out_inp_para = self.inp_paras[index]
            out_airfoils_init = self.airfoils_init[index]
    
            return out_inp_para, out_airfoils_init
    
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