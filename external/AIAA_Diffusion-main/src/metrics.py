"""
    Metrics for evaluating the performance of the model. Adapted from: CEBGAN_JMD_2021 (https://github.com/IDEALLab/CEBGAN_JMD_2021/blob/main/CEBGAN/src/utils/metrics.py)
    Original Author: Wei Chen (wchen459@umd.edu)
"""
import numpy as np
from sklearn.metrics import pairwise_distances

def mean_err(metric_list):
    n = len(metric_list)
    mean = np.mean(metric_list)
    std = np.std(metric_list)
    err = 1.96*std/n**.5 # standard error, 1.96 is the approximate value of the 97.5 percentile point of the normal distribution
    return mean, err

def gaussian_kernel(X, Y, sigma=1.0):
    beta = 1. / (2. * sigma**2)
    dist = pairwise_distances(X, Y)
    s = beta * dist.flatten()
    return np.exp(-s)

def gaussian_kernel_torch(X, Y, sigma=1.0):
    beta = 1. / (2. * sigma**2)
    dist = torch.cdist(X, Y)
    s = beta * dist.flatten()
    return torch.exp(-s)

def mmd_torch(X_gen, X_test):

    # X_gen = X_gen.reshape((X_gen.shape[0], -1))
    # X_test = X_test.reshape((X_test.shape[0], -1))
    # Squeeze dimensions of size 1
    X_gen = X_gen.squeeze()
    X_test = X_test.squeeze()
    # Flatten to batch, N
    X_test = X_test.view(X_test.size(0), -1)
    X_gen = X_gen.view(X_gen.size(0), -1)

    mmd = torch.mean(gaussian_kernel_torch(X_gen, X_gen)) - \
            2 * torch.mean(gaussian_kernel_torch(X_gen, X_test)) + \
            torch.mean(gaussian_kernel_torch(X_test, X_test))
    
    return torch.sqrt(mmd).cpu().detach().item()

def maximum_mean_discrepancy(gen_func, X_test, alpha_mode=False):
    
    X_gen = gen_func(alpha_mode) # gen_func randomly generate samples.
    X_gen = X_gen.reshape((X_gen.shape[0], -1))
    X_test = X_test.reshape((X_test.shape[0], -1))
      
    mmd = np.mean(gaussian_kernel(X_gen, X_gen)) - \
            2 * np.mean(gaussian_kernel(X_gen, X_test)) + \
            np.mean(gaussian_kernel(X_test, X_test))
            
    return np.sqrt(mmd)
    
def ci_mmd(n, gen_func, X_test, alpha_mode=False):
    mmds = np.zeros(n)
    for i in range(n):
        mmds[i] = maximum_mean_discrepancy(gen_func, np.squeeze(X_test), alpha_mode)
    return mean_err(mmds)        

import torch.nn as nn
import torch
from src.data.airfoil_dataset import AirfoilDatasetInit, ConditionalDatasetInit
from src.data.utils import gen_unscaled_from_ConditionalDatasetInit

def calc_mse_vals(
        gen_airfoils:torch.Tensor, gen_aoas_unscaled:torch.Tensor,  
        gt_airfoils:torch.Tensor, gt_aoas_unscaled:torch.Tensor
        ):
    mse_loss = nn.MSELoss()
    mse_airfoils_val = mse_loss(gen_airfoils, gt_airfoils).cpu().detach().numpy()
    mse_aoas_val = mse_loss(gen_aoas_unscaled, gt_aoas_unscaled).cpu().detach().numpy()
    print('Airfoil MSE: ', mse_airfoils_val)
    print('AoA MSE: ', mse_aoas_val)
    return mse_airfoils_val, mse_aoas_val

def calc_area_mse(gen_airfoils, area_max):
    # Calculate the area of the generated airfoils
    mse_loss = nn.MSELoss()
    area_gen = 0.5*torch.abs(torch.sum(gen_airfoils[:,0,:-1]*gen_airfoils[:,1,1:],dim=1) - torch.sum(gen_airfoils[:,0,1:]*gen_airfoils[:,1,:-1],dim=1)).detach().cpu().numpy()
    area_diff = np.abs(np.maximum(0, area_max - np.array(area_gen)))
    area_loss = mse_loss(torch.zeros_like(torch.tensor(area_diff)), torch.tensor(area_diff)).mean().item()
    print('Area loss: ', area_loss)
    return area_loss

def calc_area_mse_torch(gen_airfoils, area_max):
    # Calculate the area of the generated airfoils
    mse_loss = nn.MSELoss()
    area_gen = 0.5*torch.abs(torch.sum(gen_airfoils[:,0,:-1]*gen_airfoils[:,1,1:],dim=1) - torch.sum(gen_airfoils[:,0,1:]*gen_airfoils[:,1,:-1],dim=1))
    area_diff = torch.abs(torch.maximum(torch.zeros_like(area_gen).to(gen_airfoils.device), area_max - area_gen))
    area_loss = mse_loss(torch.zeros_like(area_diff).to(gen_airfoils.device), area_diff).mean().detach().cpu().item()
    return area_loss

def calc_mmd_vals(n, gen_func, gt_airfoils:torch.Tensor, gt_aoas:torch.Tensor):
    mmd_airfoils_val = ci_mmd(n, gen_func, gt_airfoils.cpu().detach().numpy(),  alpha_mode=False)
    print('Airfoil MMD: ', mmd_airfoils_val)

    mmd_aoas_val = ci_mmd(n, gen_func, gt_aoas.cpu().detach().numpy(),  alpha_mode=True)
    print('AoA MMD: ', mmd_aoas_val)

    return mmd_airfoils_val, mmd_aoas_val

def ci_mmd_mse_area(n, gen_func, X_test, alpha_test, area_test, device='cpu'):
    mmds_X = np.zeros(n)
    mses_X = np.zeros(n)
    mmds_alpha = np.zeros(n)
    mses_alpha = np.zeros(n)
    areas = np.zeros(n)

    for i in range(n):
        X_gen, alpha_gen = gen_func() # gen_func randomly generate samples.
        mmds_X[i] = mmd_torch(X_gen, X_test)
        mses_X[i] = nn.MSELoss()(X_gen, X_test).cpu().detach().numpy()
        mmds_alpha[i] = mmd_torch(alpha_gen, alpha_test)
        mses_alpha[i] = nn.MSELoss()(alpha_gen, alpha_test).cpu().detach().numpy()
        areas[i] = calc_area_mse_torch(X_gen, area_test)
    
    return mean_err(mmds_X), mean_err(mses_X), mean_err(mmds_alpha), mean_err(mses_alpha), mean_err(areas)

def calc_mmd_mse_area_unscaled_AirfoilDatasetInit(
        n,
        generator, bae, 
        noise_gen, 
        conds: ConditionalDatasetInit, 
        scaler_params, scaler_aoas, 
        gt_unscaled_dataset:AirfoilDatasetInit,
        device='cpu',
        T_m=None,
        verbose=False
        ):

    def gen_func():
        noise = noise_gen(len(conds))
        gen_airfoils, gen_aoas_unscaled, _, _ = gen_unscaled_from_ConditionalDatasetInit(
        generator, bae, noise, 
        conds, 
        scaler_params, scaler_aoas, 
        device=device,
        T_m=T_m
        )
        
        return gen_airfoils, gen_aoas_unscaled
    
    gt_airfoils = gt_unscaled_dataset.airfoils
    gt_aoas_unscaled = gt_unscaled_dataset.aoas_opt
    params_unscaled = gt_unscaled_dataset.inp_paras
    area_max = params_unscaled[:,3].to(device)
    mmd_x, mse_x, mmd_alpha, mse_alpha, area_losses = ci_mmd_mse_area(n, gen_func, gt_airfoils, gt_aoas_unscaled, area_max, device=device)
    if verbose:
        print(f'MMD Airfoil: {mmd_x[0]} +/- {mmd_x[1]}')
        print(f'MSE Airfoil: {mse_x[0]} +/- {mse_x[1]}')
        print(f'MMD AoA: {mmd_alpha[0]} +/- {mmd_alpha[1]}')
        print(f'MSE AoA: {mse_alpha[0]} +/- {mse_alpha[1]}')
        print(f'Area loss: {area_losses[0]} +/- {area_losses[1]}')

    return mmd_x, mse_x, mmd_alpha, mse_alpha, area_losses

def calc_mmd_unscaled_AirfoilDatasetInit(
        n,
        generator, bae, 
        noise_gen, 
        conds: ConditionalDatasetInit, 
        scaler_params, scaler_aoas, 
        gt_unscaled_dataset:AirfoilDatasetInit,
        device='cpu',
        T_m=None,
        ):

    def gen_func(alpha_mode=False):
        noise = noise_gen(len(conds))
        gen_airfoils, gen_aoas_unscaled, _, _ = gen_unscaled_from_ConditionalDatasetInit(
        generator, bae, noise, 
        conds, 
        scaler_params, scaler_aoas, 
        device=device,
        T_m=T_m
        )

        if alpha_mode:
            return gen_aoas_unscaled.cpu().detach().numpy()
        else:
            return gen_airfoils.cpu().detach().numpy()
    
    gt_airfoils = gt_unscaled_dataset.airfoils
    gt_aoas_unscaled = gt_unscaled_dataset.aoas_opt

    return calc_mmd_vals(n, gen_func, gt_airfoils, gt_aoas_unscaled)
        
def calc_mse_unscaled_AirfoilDatasetInit(gen_unscaled_dataset:AirfoilDatasetInit, gt_unscaled_dataset:AirfoilDatasetInit):
    # TODO: Add a check as to whether the scaling mean and std of the generated airfoils are (0, 1)
    gen_airfoils_unscaled = gen_unscaled_dataset.airfoils
    gen_aoas_unscaled = gen_unscaled_dataset.aoas_opt

    gt_airfoils_unscaled = gt_unscaled_dataset.airfoils
    gt_aoas_unscaled = gt_unscaled_dataset.aoas_opt

    return calc_mse_vals(gen_airfoils_unscaled, gen_aoas_unscaled, gt_airfoils_unscaled, gt_aoas_unscaled)

def calc_area_mse_unscaled_AirfoilDatasetInit(gen_unscaled_dataset:AirfoilDatasetInit):
    gen_airfoils_unscaled = gen_unscaled_dataset.airfoils
    params_unscaled = gen_unscaled_dataset.inp_paras
    area_max = params_unscaled[:,3].cpu().detach().numpy()
    return calc_area_mse(gen_airfoils_unscaled, area_max)