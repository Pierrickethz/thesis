import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import pandas as pd
from torch import Tensor
from IPython import display
import matplotlib.pyplot as plt
import numpy as np
from data.airfoil_dataset import ShapeDataset
from data.utils import load_pkl


import bezier_ae

import scienceplots
plt.style.use('science')

def get_bae_losses(bezier_dataset, bae):
    # Plot some results from the test set with highest loss
    loader = torch.utils.data.DataLoader(bezier_dataset, batch_size=1, shuffle=False)

    # loop through the test data and choose the n highest loss samples
    batch = 1
    test_losses_mse = []
    test_losses_reg = []
    loss_mse = torch.nn.MSELoss()

    bae.eval()
    bae.change_auto_batch(True)
    for batch_test in loader:
        y, pv, intvls, cp, w = bae(batch_test)
        test_losses_mse.append(loss_mse(y, batch_test).item())
        test_losses_reg.append(bezier_ae.loss_reg_fn(y, batch_test, cp, w, reg_fac=0.0).item())
        batch += 1

    test_losses = np.array(test_losses_mse)
    test_losses_ranked = np.argsort(test_losses)[::-1]

    return test_losses_ranked, test_losses_mse, test_losses_reg

def plot_highest_error(bae, bezier_dataset, n_highest_error, rows=2, figsize=(12,4), leg_loc=[0.8,-0.1]):

    test_losses_ranked, test_losses, test_losses_reg = get_bae_losses(bezier_dataset, bae)

    # Calculate the mean and std of the losses for the test set, and print the results
    mean_loss = np.mean(test_losses)
    std_loss = np.std(test_losses)

    print(f'Mean Loss: {mean_loss:.2e},  Std Loss: {std_loss:.2e}')

    shift_x = bae.x_scaler[0]
    scale_x = bae.x_scaler[1]

    shift_y = bae.y_scaler[0]
    scale_y = bae.y_scaler[1]

    # plot the top n_highest_error
    sub_row = rows
    sub_col = n_highest_error//sub_row
    plt.figure(figsize=figsize)
    for i in range(n_highest_error):
        x = bezier_dataset[test_losses_ranked[i]].clone().unsqueeze(0)
        y = bae(x)[0]
        x.squeeze(0)
        x[0,0,:] = (x[0,0,:] / scale_x) + shift_x
        x[0,1,:] = (x[0,1,:] / scale_y) + shift_y
        y[0,0,:] = (y[0,0,:] / scale_x) + shift_x
        y[0,1,:] = (y[0,1,:] / scale_y) + shift_y
        plt.subplot(sub_row, sub_col, i+1)
        plt.xlim(-0.05, 1.05)
        plt.ylim(-0.25, 0.25)
        # plt.title('| Loss: ' + f'{test_losses[test_losses_ranked[i]]:.2e}'+ ' , Rank: ' + str(i+1) + ' |', fontsize=15, fontweight='bold')
        plt.title(f'{test_losses[test_losses_ranked[i]]:.1e}'+ ', Rank: ' + str(i+1), fontsize=18, fontweight='bold')
        plt.plot(x[0,0,:].cpu().detach().numpy(), x[0,1,:].cpu().detach().numpy(), 'b', alpha=0.7, linewidth=2) 
        plt.plot(y[0,0,:].cpu().detach().numpy(), y[0,1,:].cpu().detach().numpy(), 'k-.', linewidth=2)
        plt.axis('off')
        plt.axis('equal')
    

    plt.legend(['Ground Truth', 'Predicted'], loc=leg_loc, fontsize=14)
    plt.tight_layout()

def plotting_setup(bae, load_name_airfoil, data_folder_name, use_fourier_features=False, mapping_size=4, fourier_scale=10, device='cpu'):

    bae.eval()
    bae.to(device)
    # Load the data:

    # Airfoil coordinates
    # airfoils_train, airfoils_test, airfoils_val = bezier_ae.load_train_test_val_pkl(load_name_airfoil, data_folder_name)
    airfoils_train, airfoils_test, airfoils_val = load_pkl(load_name_airfoil, data_folder_name)
    # -----------------------------------------------------------

    # Load the Model and Stats:
    x_scaler = bae.x_scaler
    y_scaler = bae.y_scaler
    # -----------------------------------------------------------

    # Process the data:
    if use_fourier_features:
        airfoils_train_fourier, airfoils_test_fourier, airfoils_val_fourier = bezier_ae.fourier_transform_train_test_val(device, mapping_size, fourier_scale, airfoils_train, airfoils_test, airfoils_val)
        print(f'Train fourier shape: {airfoils_train_fourier.shape}')

        # Create the dataset:
        bezier_train = ShapeDataset(airfoils_train, airfoils_train_fourier, device=device)
        bezier_test = ShapeDataset(airfoils_test, airfoils_test_fourier, device=device)
        bezier_val = ShapeDataset(airfoils_val, airfoils_val_fourier, device=device)
    else:
        # We need to scale the y and x coordinates separately:
        print('airfoils_train.shape:', airfoils_train.shape)

        airfoils_train_norm, airfoils_test_norm, airfoils_val_norm = bezier_ae.norm_train_test_val(airfoils_train, airfoils_test, airfoils_val, x_scaler, y_scaler)

        bezier_train = ShapeDataset(airfoils_train_norm, device=device)
        bezier_test = ShapeDataset(airfoils_test_norm, device=device)
        bezier_val = ShapeDataset(airfoils_val_norm, device=device)
    # -----------------------------------------------------------
        
    return bezier_train, bezier_test, bezier_val

