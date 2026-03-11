"""
    Plotting functions for the diffusion model.

"""
import matplotlib.pyplot as plt
import numpy as np
import torch
import os
import scienceplots
plt.style.use('science')

def show_tensor_image(image,scale=(-0.11,0.14), noscale=False, cpw_mode=False, s=0.5, ax=None):

    # Take first image of batch
    if len(image.shape) == 3:
        if not noscale:
            image = image[0, :, :].cpu().numpy()
        else:
            image = image[0, :, :].cpu().numpy()
    else:
        if not(noscale):
            pass

    image = image
    if cpw_mode:
        if ax is not None:
            ax.scatter(image[1,:], image[2,:], c=image[0,:], s=s, cmap='viridis')
        else:
            plt.scatter(image[1,:], image[2,:], c=image[0,:], s=s, cmap='viridis')
    else:
        if ax is not None:
            ax.scatter(image[0,:], image[1,:], s=s, c='k')
        else:
            plt.scatter(image[0,:], image[1,:], s=s, c='k')

def show_forward_process(image,forward_fcn,bae_model, alpha=None, forward_fcn_alpha=None, T_m=100, num_images=6, reverse_transform_fcn=None, 
                         denormalize_output=True, xlim_enc=[-1.0,1.0], ylim_enc=[-1.0,1.0], xlim_dec=[-0.005, 1.005], ylim_dec=[-0.3,0.3], figsize=(20,3),
                         alpha_mean_std=None,device='cpu'):
    """
    Simulates and plots the forward diffusion process for a given image.
    """
    # Args:
    #     image: Image to be diffused
    #     forward_fcn: Forward diffusion sampler with input (image, t)
    #     bae_model: Bezier Autoencoder model
    #     T_m: Number of timesteps to plot
    #     num_images: Number of images to plot
    #     reverse_transform_fcn: Function to reverse scaling/shifting transformation of the latent space.

    # Simulate and plot forward diffusion process            
    T_vec = np.linspace(0, T_m-1, num_images)
    T_vec = T_vec.astype(int)
    # Create a axis and figure
    fig, ax = plt.subplots(2, num_images, figsize=figsize)
    bae_model.to(device)

    for i, idx in enumerate(T_vec):
        t = torch.Tensor([idx]).type(torch.int64)
        # ax[0, i].axis('off')

        image_plt, noise = forward_fcn(image, t)
        # show_tensor_image(image_plt, noscale=True, cpw_mode=True, s= 4.0, ax=ax[0, i])

        if alpha is not None:
            alpha_plt, alpha_noise = forward_fcn_alpha(alpha, t)
            alpha_plt = alpha_plt.cpu().detach().numpy()
        if reverse_transform_fcn is not None:
            image_plt = reverse_transform_fcn(image_plt)

        # # Print min and max of the image
        # print(f"Min x: {torch.min(image_plt[:,1])}, Max x: {torch.max(image_plt[:,1])}")
        # print(f"Min y: {torch.min(image_plt[:,2])}, Max y: {torch.max(image_plt[:,2])}")

        show_tensor_image(image_plt, noscale=True, cpw_mode=True, s= 4.0, ax=ax[0, i])
        # ax[0, i].set_xlim(xlim_enc)
        # ax[0, i].set_ylim(ylim_enc)
        # Set the ylim differently for the first image
        if idx == 0:
            # Add a colorbar
            plt.colorbar(ax[0, i].collections[0], ax=ax[0, i],location='left')
        if alpha is not None:
            if alpha_plt.shape[0] > 1:
                alpha_plt = np.mean(alpha_plt)
            
            if alpha_mean_std is not None:
                alpha_plt = alpha_plt*alpha_mean_std[1] + alpha_mean_std[0]

            ax[0, i].set_title(r"t="+str(idx)+r", $\alpha$="+str(np.round(alpha_plt[0][0],2)))
        else:
            ax[0, i].set_title(r"t="+str(idx))
        
        # Set axis equal
        ax[1, i].axis('equal')

        ax[1, i].axis('off')
        decoded_airfoil_noised = bae_model.decode_z(image_plt, z_ae_mode=True, normalized_data=False, denormalize_output=denormalize_output)[0]
        ax[1, i].plot(decoded_airfoil_noised[0,0,:].cpu().detach().numpy(), decoded_airfoil_noised[0,1,:].cpu().detach().numpy(), 'k.')
        ax[1, i].set_xlim(xlim_dec)
        ax[1, i].set_ylim(ylim_dec)
    
    # Show the figure
    plt.show()


def sample_plot_image(model, epoch, sample_timestep_fcn, bae_model,
                      dims=(1,3,62), num_images=6, T=100, animation_mode=False,
                      noscale=False,  
                      save=True, save_path=os.path.join('..', 'results','videos','diffusion_training'),
                      c=None, reverse_transform=None, device='cpu', seed=None, figsize=(15,3), s = 2.0, alpha_mean_std=None, 
                      airfoil_init=None, airfoil_traj=None, alpha_traj_mode=False, cfg_scale=None
                      ):
    """
    Plots a sample image from the diffusion model.
    Args:
        model: Diffusion model
        epoch: Epoch of the model
        sample_timestep_fcn: Function to sample a timestep from the diffusion model
        bae_model: Bezier Autoencoder model
        dims: Dimensions of the image
        num_images: Number of images to plot
        T: Number of timesteps
        animation_mode: If True, saves the image for animation instead of plotting
        noscale: If True, does not scale the image
        save: If True, saves the image
        save_path: Path to save the image
        c: Conditional input to the diffusion model
        reverse_transform: Function to reverse scaling/shifting transformation of the latent space.
        device: Device to run the model on
    """
    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed)
        image = torch.randn(dims, device=device) 
        if alpha_traj_mode:
            alpha_cond = alpha[:,1]
            alpha = alpha[:,0]
        alpha = torch.randn(dims[0], 1, device=device)
        T_vec_full = np.linspace(0, T-1, T)
        
        T_vec = np.linspace(0, T-1, num_images)
        T_vec = T_vec.astype(int)
        # Reverse the order of the T_vec
        T_vec = T_vec[::-1]
        T_vec_full = T_vec_full[::-1]
        bae_model.to(device)

        if not animation_mode:
            # Create a axis and figure
            fig, ax = plt.subplots(2, num_images, figsize=figsize)

        for i, idx in enumerate(T_vec_full):
            t = torch.full((1,), idx, device=device, dtype=torch.long)
            if alpha_traj_mode:
                # Concatenate alpha and alpha_cond
                alpha = torch.cat((alpha, alpha_cond), dim=1)
            image, alpha = sample_timestep_fcn(model, image, t, alpha, c=c, airfoil_init=airfoil_init, airfoil_traj=airfoil_traj, cfg_scale=cfg_scale)
            if np.any(T_vec == idx):
                plot_id = np.where(T_vec == idx)[0][0]
                if not animation_mode:
                    ax[0, plot_id].axis('off')

                image_plt = image.detach().clone().cpu()
                alpha_plt = alpha.detach().clone().cpu().numpy()

                if alpha_plt.shape[0] > 1:
                    alpha_plt = np.mean(alpha_plt)

                if alpha_mean_std is not None:
                    alpha_plt = alpha_plt*alpha_mean_std[1] + alpha_mean_std[0]

                if reverse_transform is not None:
                    image_plt = reverse_transform(image_plt)
                if not animation_mode:
                    show_tensor_image(image_plt, noscale=True, cpw_mode=True, s=s, ax=ax[0, plot_id])
                    ax[0, plot_id].set_title(r"t="+str(idx)+r", $\alpha$="+str(np.round(alpha_plt[0][0],2)))
                else:
                    plt.figure(figsize=figsize)
                    plt.axis('off')
                    plt.title(r"t="+str(idx)+r", $\alpha$="+str(np.round(alpha_plt[0][0],2)))
                    show_tensor_image(image_plt, noscale=True, cpw_mode=True, s=s)
                    plt.savefig(save_path + f'latent_space_{i}.png')
                    # clear the figure
                    plt.clf()
                decoded_airfoil_noised = bae_model.decode_z(image_plt, z_ae_mode=True, denormalize_output=True, normalized_data=False)[0]

                if not animation_mode:
                    ax[1, plot_id].axis('equal')
                    ax[1, plot_id].axis('off')
                    ax[1, plot_id].plot(decoded_airfoil_noised[0,0,:].cpu().detach().numpy(), decoded_airfoil_noised[0,1,:].cpu().detach().numpy(), 'k.')
                    ax[1, plot_id].set_xlim(-0.005, 1.005)
                    ax[1, plot_id].set_ylim(-0.3, 0.3)
                
                else:
                    plt.figure(figsize=figsize)
                    plt.plot(decoded_airfoil_noised[0,0,:].cpu().detach().numpy(), decoded_airfoil_noised[0,1,:].cpu().detach().numpy(), 'k.')
                    plt.title(r"t="+str(idx)+r", $\alpha$="+str(np.round(alpha_plt[0][0],2)))
                    plt.savefig(save_path + f'airfoil_{i}.png')
                    plt.clf()

        # save image for animation
        if save and not animation_mode:
            plt.savefig(save_path + f'epoch_{epoch}.png')
            plt.show()  

def sample_airfoil(model, sample_timestep_fcn, bae_model,
                      dims=(1,3,62), T=100,
                      c=None, alpha_cond=None, reverse_transform=None, alpha_mean_std=None, device='cpu', seed=None, cfg_scale=None
                      ):
    """
    Returns a sample generated airfoil and its latent coordinates 
    Args:
        model: Diffusion model
        sample_timestep_fcn: Function to sample a timestep from the diffusion model
        bae_model: Bezier Autoencoder model
        dims: Dimensions of the image
        T: Number of timesteps
        noscale: If True, does not scale the image
        c: Conditional input to the diffusion model
        reverse_transform: Function to reverse scaling/shifting transformation of the latent space.
        device: Device to run the model on
    """
    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed)
        airfoil_latent = torch.randn(dims, device=device)
        alpha_latent = torch.randn(dims[0], 1, device=device) 

        if alpha_cond is not None:
            alpha_latent = torch.concatenate((alpha_latent, alpha_cond), dim=1)

        for i in range(0,T)[::-1]:
            t = torch.full((dims[0],), i, device=device, dtype=torch.long)
            airfoil_latent, alpha_latent = sample_timestep_fcn(model, airfoil_latent, t, alpha=alpha_latent, c=c, cfg_scale=cfg_scale)

        airfoil_latent = airfoil_latent.detach().clone()
        alpha_latent = alpha_latent.detach().clone()
        if reverse_transform is not None:
            airfoil_latent = reverse_transform(airfoil_latent)

        if alpha_mean_std is not None:
            gen_alpha = alpha_latent*alpha_mean_std[1] + alpha_mean_std[0]
        
        gen_airfoil = bae_model.decode_z(airfoil_latent, z_ae_mode=True, denormalize_output=True,normalized_data=False)[0]

        return gen_airfoil.cpu().detach().numpy(), gen_alpha.cpu().detach().numpy(), airfoil_latent.cpu().detach().numpy()

def plot_generations(decoded_airfoil_list, alpha_list, latent_mode = False, c_list=None, figsize=(15,3), linewidth=2, x_lim=(-0.01,1.01), y_lim=(-0.3,0.3), nrows=1):
    """
    Plots the generated airfoils.
    Args:
        decoded_airfoil_list: List of decoded airfoils
        latent_mode: If True, plots the latent space
        c_list: List of conditional inputs
        figsize: Size of the figure
    """
    plt.figure(figsize=figsize)
    plt.axis('off')
    # figure out number of columns based on number of airfoils and number of rows
    ncols = int(np.ceil(len(decoded_airfoil_list)/nrows))

    for i in range(len(decoded_airfoil_list)):
        plt.subplot(nrows, ncols, i+1)
        plt.axis('off')
        if latent_mode:
            show_tensor_image(decoded_airfoil_list[i], noscale=True, cpw_mode=True)
        else:
            plt.plot(decoded_airfoil_list[i][0,0,:], decoded_airfoil_list[i][0,1,:], 'k', linewidth=linewidth)
            # get rid of vertical white space
            # plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.2, hspace=0)
            if x_lim is not None:
                plt.xlim(x_lim)
            if y_lim is not None:
                plt.ylim(y_lim)
        if c_list is not None:
            # round to 2 decimal places
            Re = round((c_list[i][1])*10**(-6), 2)
            alpha_str = str(round(alpha_list[i][0][0], 2))
            plt.title(r'$\alpha$ = $'+alpha_str+r'^{\circ}$'+f', $M$ = {c_list[i][0]:.1f}, $Re$ = {Re:.1f}E6, $C_L$ = {c_list[i][2]:.1f}'.format(), fontsize=10)
    plt.show()