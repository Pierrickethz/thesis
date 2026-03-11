import torch
import math

def strong_convex_func(x, lamb, useHingedL2=False):
    if useHingedL2:
        func = (torch.maximum(x, 0) ** 2) / lamb / 2.
    else:
        func = torch.exp(x / lamb) / math.exp(1) * lamb
    return func

def first_element(input):
    """Improve compatibility of single and multiple output components.
    """
    if type(input) == tuple or type(input) == list:
        return input[0]
    else:
        return input
class NoiseGenerator:
    def __init__(self, batch: int, sizes: list=[4, 10], noise_type: list=['u', 'n'], output_prob: bool=False, device='cpu'):
        super().__init__()
        self.batch = batch
        # If sizes is an integer, convert it to a list.
        if type(sizes) == int:
            sizes = [sizes]
        self.sizes = sizes
        self.noise_type = noise_type
        self.output_prob = output_prob
        self.device = device
    
    def change_batch(self, batch):
        self.batch = batch

    def __call__(self, batch_in=None):
        if batch_in is None:
            batch_in = self.batch
        noises = []
        for size, n_type in zip(self.sizes, self.noise_type):
            if n_type == 'u':
                noises.append(torch.rand(batch_in, size))
            elif n_type == 'n':
                noises.append(torch.randn(batch_in, size))
        if self.output_prob:
            return torch.cat(noises, dim=1).to(self.device), self._cal_prob(noises).to(self.device)
        else:
            return torch.cat(noises, dim=1).to(self.device)
    
    def _cal_prob(self, noises):
        n_noise = torch.cat([noises[i] for i, n_t in enumerate(self.noise_type) if n_t == 'n'], dim=1)
        d = n_noise.shape[1]
        return (2 * math.pi) ** (-d / 2) * torch.exp(-torch.norm(n_noise, dim=1, keepdim=True) / 2)

import os
import torch

def load_model(model_name, model_folder=['model_data','model_checkpoints']):
    # If it is a string, convert to list
    if isinstance(model_folder, str):
        model_folder = [model_folder]

    load_path = os.path.join(*model_folder, model_name)
    model = torch.load(load_path)
    print('Loaded model from', load_path)
    return model

def generate_scale(generator, noise, params_rand, airfoil_init_rand, bae, aoas_scaler):
    # Generate airfoils
    gen_airfoil_latent, gen_alpha = generator(noise, params_rand, airfoil_init_rand)

    # Convert the airfoils back to coordinates from the latent space
    gen_airfoil = bae.decode_z(gen_airfoil_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False)[0]

    # Scale the generated aoas back to the original scale
    gen_alpha_scaled = aoas_scaler.inverse_transform(gen_alpha)

    return gen_airfoil, gen_alpha_scaled