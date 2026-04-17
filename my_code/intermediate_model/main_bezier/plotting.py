"""
    Plotting functions for the diffusion model.

"""
import matplotlib.pyplot as plt
import numpy as np
import torch
import os
try:
    import scienceplots  # noqa: F401
    plt.style.use('science')
except Exception:
    pass

def upscale_airfoil(xy, factor=1.03):
    pts = np.asarray(xy, dtype=np.float32).copy()

    if pts.shape[0] == 2:
        x = pts[0]
        y = pts[1]
    else:
        x = pts[:, 0]
        y = pts[:, 1]

    cx = np.mean(x)
    cy = np.mean(y)

    x = cx + factor * (x - cx)
    y = cy + factor * (y - cy)

    if pts.shape[0] == 2:
        pts[0] = x
        pts[1] = y
    else:
        pts[:, 0] = x
        pts[:, 1] = y

    return pts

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
            ax[0, i].axis('off')
            ax[0, i].axis('equal')
        else:
            ax[0, i].set_title(r"t="+str(idx))
            ax[0, i].axis('off')
            ax[0, i].axis('equal')
        
        # Set axis equal
        ax[1, i].axis('equal')

        ax[1, i].axis('off')
        decoded_airfoil_noised = bae_model.decode_z(image_plt, z_ae_mode=True, normalized_data=False, denormalize_output=denormalize_output)[0]
        ax[1, i].plot(decoded_airfoil_noised[0,0,:].cpu().detach().numpy(), decoded_airfoil_noised[0,1,:].cpu().detach().numpy(), 'k.')
        ax[1, i].set_xlim(xlim_dec)
        ax[1, i].set_ylim(ylim_dec)
    
    # Show the figure
    plt.show()

def show_forward_process_AoA(
        image,
        alpha, 
        sampler,
        bae_model, 
        T_m=100, 
        num_images=6, 
        xlim_dec=[-0.005, 1.005], 
        ylim_dec=[-0.3,0.3], 
        figsize=(20,3),
        alpha_mean_std=None,
        device='cpu'
        ):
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

    forward_fcn_x = sampler.schedule_x.forward_diffusion_sample
    forward_fcn_AoA = sampler.schedule_AoA.forward_diffusion_sample

    # Simulate and plot forward diffusion process            
    T_vec = np.linspace(0, T_m-1, num_images)
    T_vec = T_vec.astype(int)
    # Create a axis and figure
    fig, ax = plt.subplots(2, num_images, figsize=figsize)
    bae_model.to(device)

    for i, idx in enumerate(T_vec):
        t = torch.Tensor([idx]).type(torch.int64).to(device)
        # ax[0, i].axis('off')

        image_plt, noise = forward_fcn_x(image, t, device)
        # show_tensor_image(image_plt, noscale=True, cpw_mode=True, s= 4.0, ax=ax[0, i])

        if alpha is not None:
            alpha_plt, alpha_noise = forward_fcn_AoA(alpha, t, device)
            alpha_plt = alpha_plt.cpu().detach().numpy()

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
            ax[0, i].axis('off')
            ax[0, i].axis('equal')
        else:
            ax[0, i].set_title(r"t="+str(idx))
            ax[0, i].axis('off')
            ax[0, i].axis('equal')
        
        # Set axis equal
        ax[1, i].axis('equal')

        ax[1, i].axis('off')
        decoded_airfoil_noised = bae_model.decode_z(image_plt, z_ae_mode=True, normalized_data=False, denormalize_output=True)[0]
        ax[1, i].plot(decoded_airfoil_noised[0,0,:].cpu().detach().numpy(), decoded_airfoil_noised[0,1,:].cpu().detach().numpy(), 'k.')
        ax[1, i].set_xlim(xlim_dec)
        ax[1, i].set_ylim(ylim_dec)
    
    # Show the figure
    plt.show()


def sample_plot_image(model, epoch, sample_timestep_fcn, bae_model,
                      num_images=6, T=100, animation_mode=False, dims=(1,3,30),
                      save=True, save_path=os.path.join('..', 'results','videos','diffusion_training'),
                      c=None, device='cpu', seed=None, figsize=(20,3), s = 2.0, alpha_mean_std=None, 
                      airfoil_init=None, xlim_dec=[-0.005, 1.005], ylim_dec=[-0.3,0.3],
                      dpi=800,
                      modeled=False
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
        
        # image = torch.clone(airfoil_init)
        print(f"airfoil_init shape: {airfoil_init.shape}")  
        if modeled:
            image = airfoil_init.detach().cpu().to(device)
        else:
            image = torch.randn(dims, device=device)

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
            image, alpha = sample_timestep_fcn(model, image, alpha, c, airfoil_init, t, t_mask=None)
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

                if not animation_mode:
                    show_tensor_image(image_plt, noscale=True, cpw_mode=True, s=s, ax=ax[0, plot_id])
                    ax[0, plot_id].set_title(r"t="+str(int(idx))+r", $\alpha$="+str(np.round(alpha_plt[0][0],2)))
                    ax[0, plot_id].axis('off')
                    ax[0, plot_id].axis('equal')
                    # Add a colorbar
                    if plot_id == 0:
                        plt.colorbar(ax[0, plot_id].collections[0], ax=ax[0, plot_id],location='left')
                else:
                    plt.figure(figsize=figsize)
                    plt.axis('off')
                    plt.axis('equal')
                    plt.title(r"t="+str(int(idx))+r", $\alpha$="+str(np.round(alpha_plt[0][0],2)))
                    show_tensor_image(image_plt, noscale=True, cpw_mode=True, s=s)
                    # set dpi to 1000 for high quality
                    plt.savefig(os.path.join(save_path, f'latent_space_{i}.png'), dpi=dpi, bbox_inches='tight')
                    # # Add a colorbar
                    # if plot_id == 0:
                    #     plt.colorbar(ax[0, plot_id].collections[0], ax=ax[0, plot_id],location='left')

                    # clear the figure
                    plt.clf()
                try:
                    bae_model.change_auto_batch(True)
                except Exception:
                    pass
                decoded_airfoil_noised = bae_model.decode_z(image_plt.to(device), z_ae_mode=True, denormalize_output=True, normalized_data=False)[0]
                try:
                    bae_model.change_auto_batch(False)
                except Exception:
                    pass

                if not animation_mode:
                    ax[1, plot_id].axis('equal')
                    ax[1, plot_id].axis('off')
                    ax[1, plot_id].plot(decoded_airfoil_noised[0,0,:].cpu().detach().numpy(), decoded_airfoil_noised[0,1,:].cpu().detach().numpy(), 'k.')
                    # plt.xlim(xlim_dec)
                    # plt.ylim(ylim_dec)
                    ax[1, plot_id].set_xlim(xlim_dec)
                    ax[1, plot_id].set_ylim(ylim_dec)
                
                else:
                    plt.figure(figsize=figsize)
                    plt.plot(decoded_airfoil_noised[0,0,:].cpu().detach().numpy(), decoded_airfoil_noised[0,1,:].cpu().detach().numpy(), 'k.')
                    plt.title(r"t="+str(idx)+r", $\alpha$="+str(np.round(alpha_plt[0][0],2)))
                    plt.axis('equal')
                    plt.axis('off')
                    plt.xlim(xlim_dec)
                    plt.ylim(ylim_dec)
                    plt.savefig(os.path.join(save_path, f'airfoil_{i}.png'),dpi=dpi, bbox_inches='tight')
                    plt.clf()

        # save image for animation
        if save and not animation_mode:
            plt.savefig(save_path + f'epoch_{epoch}.png')
        plt.show()  

def sample_airfoil(model, sample_timestep_fcn, bae_model,
                      dims=(1,3,62), T=100,
                      c=None, t_mask=None, airfoil_init=None, airfoil_traj=None, aoa_traj=None, cfg_scale=None,
                      reverse_transform=None, alpha_mean_std=None, device='cpu', seed=None, cfg_conds=None, special=False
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
        if not special:
            airfoil_latent = torch.randn(dims, device=device)
        else:
            airfoil_latent = torch.clone(airfoil_init)
        alpha_latent = torch.randn(dims[0], 1, device=device) 

        for i in range(0,T)[::-1]:
            t = torch.full((dims[0],), i, device=device, dtype=torch.long)
            airfoil_latent, alpha_latent = sample_timestep_fcn(model, airfoil_latent, t, alpha=alpha_latent, c=c, 
                                                               t_mask=t_mask, airfoil_init=airfoil_init, airfoil_traj=airfoil_traj, 
                                                               aoa_traj=aoa_traj, cfg_scale=cfg_scale, cfg_conds=cfg_conds)

        airfoil_latent = airfoil_latent.detach().clone()
        alpha_latent = alpha_latent.detach().clone()
        if reverse_transform is not None:
            airfoil_latent = reverse_transform(airfoil_latent)

        if alpha_mean_std is not None:
            gen_alpha = alpha_latent*alpha_mean_std[1] + alpha_mean_std[0]
        
        gen_airfoil = bae_model.decode_z(airfoil_latent, z_ae_mode=True, denormalize_output=True,normalized_data=False)[0]

        return gen_airfoil.cpu().detach().numpy(), gen_alpha.cpu().detach().numpy(), airfoil_latent.cpu().detach().numpy()

def tensor_to_list(tensor: torch.Tensor):
    """
    Converts a tensor to a list of tensors from the first dimension.
    """
    return [tensor[i].unsqueeze(0).cpu().detach().numpy() for i in range(tensor.shape[0])]

def convert_to_numpy_list(tensor_list):
    """
    Converts a list of tensors to a list of numpy arrays.
    """
    return [tensor.cpu().detach().numpy() for tensor in tensor_list]

def check_input_list(input_list):
    """
    Checks if the input list is a list of tensors or a tensor.
    """
    if isinstance(input_list, torch.Tensor):
        input_list = tensor_to_list(input_list)
        return input_list
    elif isinstance(input_list[0], torch.Tensor):
        input_list = convert_to_numpy_list(input_list)
        return input_list
    else:
        return input_list

def plot_generations(decoded_airfoil_list, alpha_list, 
                     latent_mode = False, c_list=None, figsize=(14,7), 
                     linewidth=2, x_lim=(-0.015,1.05), y_lim=(-0.125,0.125),
                     nrows=1, fontsize=30, only_alpha=False, 
                     save=False, savepath=None,
                     plot_title=None, 
                     ftypes=None,
                     gt_airfoil_list=None, gt_alpha_list=None,
                     leg_loc=[0.0,-0.30],
                     color='k',
                     add_axes=False,
                     axes_labels=['M', 'Re'],
                     params=[0,1]
                     ):
    """
    Plots the generated airfoils.
    Args:
        @decoded_airfoil_list: List of decoded airfoils
        @latent_mode: If True, plots the latent space
        @c_list: List of conditional inputs
        @figsize: Size of the figure
    """

    # If decoded_airfoil_list, or alpha_list is a tensor, convert it to a list of tensors from the first dimension
    decoded_airfoil_list = check_input_list(decoded_airfoil_list)
    alpha_list = check_input_list(alpha_list)

    if gt_airfoil_list is not None:
        gt_airfoil_list = check_input_list(gt_airfoil_list)
        MSE_airfoils = [np.mean((decoded_airfoil_list[i] - gt_airfoil_list[i])**2) for i in range(len(decoded_airfoil_list))]
    
    # if gt_alpha_list is not None:
    #     gt_alpha_list = check_input_list(gt_alpha_list)
    #     MSE_alpha = [np.mean((alpha_list[i] - gt_alpha_list[i])**2) for i in range(len(alpha_list))]

    if c_list is not None:
        c_list = check_input_list(c_list)

    plt.figure(figsize=figsize)
    # Create a plot title
    if plot_title is not None:
        plt.suptitle(plot_title, fontsize=fontsize, y=1.1)
    plt.axis('off')
    # figure out number of columns based on number of airfoils and number of rows
    ncols = int(np.ceil(len(decoded_airfoil_list)/nrows))

    for i in range(len(decoded_airfoil_list)):
        plt.subplot(nrows, ncols, i+1)
        plt.axis('off')
        if latent_mode:
            show_tensor_image(decoded_airfoil_list[i], noscale=True, cpw_mode=True)
        else:
            plt.plot(decoded_airfoil_list[i][0,0,:], decoded_airfoil_list[i][0,1,:], color, linewidth=linewidth)
            if gt_airfoil_list is not None:
                plt.plot(gt_airfoil_list[i][0,0,:], gt_airfoil_list[i][0,1,:], 'royalblue', linewidth=linewidth, alpha=0.7)

            # get rid of vertical white space
            # plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.2, hspace=0)
            if x_lim is not None:
                plt.xlim(x_lim)
            if y_lim is not None:
                plt.ylim(y_lim)
        
        alpha_str = str(round(alpha_list[i][0][0], 2))
        if only_alpha:
            title = r'$\alpha$ = $'+alpha_str+r'^{\circ}$'
            if gt_airfoil_list is not None:
                # with scientific notation
                MSE_airfoil_str = "{:.1e}".format(MSE_airfoils[i])
                title += r', $L_{x} = $ '+MSE_airfoil_str
            # if gt_alpha_list is not None:
            #     MSE_alpha_str = "{:.1e}".format(MSE_alpha[i])
            #     title += r'$, L_{\alpha} = $'+MSE_alpha_str
            plt.title(title, fontsize=fontsize, loc='center')
        elif c_list is not None:
            # round to 2 decimal places
            Re = round((c_list[i][0,1])*10**(-6), 2)
            plt.title(r'$\alpha$ = $'+alpha_str+r'^{\circ}$'+f', $M$ = {c_list[i][0,0]:.1f}, \n $Re$ = {Re:.1f}E6, $C_L$ = {c_list[i][0,2]:.1f}'.format(), fontsize=fontsize)
        elif gt_airfoil_list is not None:
            if gt_airfoil_list is not None:
                # with scientific notation
                MSE_airfoil_str = "{:.1e}".format(MSE_airfoils[i])
                title = r'$L_{x} = $ '+ MSE_airfoil_str
                plt.title(title, fontsize=fontsize, loc='center')
        else:
            continue

        # Add legend to corner of plot if ground truth airfoils are provided
        # if gt_airfoil_list is not None and i == len(decoded_airfoil_list) - 1:
        #     plt.legend(['Generated', 'Ground Truth'], loc=leg_loc, fontsize=fontsize)
        if gt_airfoil_list is not None and i == ncols*(nrows - 1):
            plt.legend(['Generated', 'Ground Truth'], loc=leg_loc, fontsize=fontsize)
        
        # if add_axes and 


        if i == ncols*(nrows - 1) and add_axes:
            plt.axis('on')
            # Remove ticks
            plt.xticks([])
            plt.yticks([])
            # Remove upper and right spines
            plt.gca().spines['top'].set_visible(False)
            plt.gca().spines['right'].set_visible(False)
            plt.gca().spines['left'].set_visible(False)
            plt.gca().spines['bottom'].set_visible(False)
            plt.xlabel(axes_labels[0], fontsize=fontsize)
            plt.ylabel(axes_labels[1], fontsize=fontsize)
            # Add arrows to the axes
            plt.arrow(0.5, 0, 0, 0.5, head_width=0.05, head_length=0.05, fc='k', ec='k')
            plt.arrow(0, 0.5, 0.5, 0, head_width=0.05, head_length=0.05, fc='k', ec='k')
    
    # Remove some of the whitespace
    plt.tight_layout()
    if save:
        print(f"Saving plot to {savepath}")
        if ftypes is not None:
            for ftype in ftypes:
                plt.savefig(savepath + '.' + ftype, bbox_inches='tight')
        else:
            plt.savefig(savepath, bbox_inches='tight')
    plt.show()
