"""
Minimal dataset definitions used by the active `model_a` pipeline.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class AirfoilDatasetInit(Dataset):
    def __init__(
        self,
        airfoils_opt,
        aoas_opt,
        inp_paras,
        airfoils_init,
        inp_paras_mean_std=(0, 1),
        aoas_opt_mean_std=(0, 1),
        device="cpu",
        output_mode="conditional",
    ):
        super().__init__()
        self.device = device
        self.output_mode = output_mode

        self.inp_paras = torch.tensor(inp_paras.astype(np.float32), device=device)
        self.airfoils = torch.tensor(airfoils_opt.astype(np.float32), device=device)
        self.aoas_opt = torch.tensor(aoas_opt.astype(np.float32), device=device).reshape(-1, 1)
        self.airfoils_init = torch.tensor(airfoils_init.astype(np.float32), device=device)

        self.aoas_mean_std = aoas_opt_mean_std
        self.inp_paras_mean_std = inp_paras_mean_std

        self.aoas_opt_mean = torch.tensor(aoas_opt_mean_std[0], device=device, dtype=torch.float32)
        self.aoas_opt_std = torch.tensor(aoas_opt_mean_std[1], device=device, dtype=torch.float32)
        self.inp_paras_mean = torch.tensor(inp_paras_mean_std[0], device=device, dtype=torch.float32)
        self.inp_paras_std = torch.tensor(inp_paras_mean_std[1], device=device, dtype=torch.float32)

        self.aoas_opt = (self.aoas_opt - self.aoas_opt_mean) / self.aoas_opt_std
        self.inp_paras = (self.inp_paras - self.inp_paras_mean) / self.inp_paras_std

    def change_device(self, device):
        self.device = device
        self.inp_paras = self.inp_paras.to(device)
        self.airfoils = self.airfoils.to(device)
        self.aoas_opt = self.aoas_opt.to(device)
        self.airfoils_init = self.airfoils_init.to(device)

    def get_stats(self):
        return (self.aoas_opt_mean, self.aoas_opt_std), (self.inp_paras_mean, self.inp_paras_std)

    def change_output_mode(self, output_mode):
        self.output_mode = output_mode

    def __getitem__(self, index):
        out_airfoil = self.airfoils[index]
        out_aoa = self.aoas_opt[index]
        out_inp_para = self.inp_paras[index]
        out_airfoil_init = self.airfoils_init[index]

        if self.output_mode == "unconditional":
            return out_airfoil, out_aoa
        if self.output_mode == "conditional":
            return out_airfoil, out_aoa, out_inp_para, out_airfoil_init
        raise ValueError('Output mode not recognized. Please use "unconditional" or "conditional".')

    def __len__(self):
        return len(self.inp_paras)


class ShapeDataset(Dataset):
    def __init__(self, shapes, fourier_shapes=None, device="cpu"):
        super().__init__()
        self.device = device
        self.shapes = torch.tensor(shapes, device=device, dtype=torch.float32)
        self.fourier_shapes = None
        if fourier_shapes is not None:
            self.fourier_shapes = torch.tensor(fourier_shapes, device=device, dtype=torch.float32)

    def __getitem__(self, index):
        out_shapes = self.shapes[index]
        if self.fourier_shapes is not None:
            return out_shapes, self.fourier_shapes[index]
        return out_shapes

    def __len__(self):
        return len(self.shapes)
