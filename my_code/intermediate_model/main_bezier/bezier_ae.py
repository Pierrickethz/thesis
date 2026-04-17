import torch
import torch.nn as nn
import torch.nn.functional as F
import os
try:
    import pandas as pd
except Exception:
    pd = None
from torch import Tensor
try:
    from IPython import display
except Exception:
    display = None
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None
import numpy as np

_eps = 1e-7

class BezierLayer(nn.Module):
    r"""Produces the data points on the Bezier curve, together with coefficients 
        for regularization purposes.

    Args:
        in_features: size of each input sample.
        n_control_points: number of control points.
        n_data_points: number of data points to be sampled from the Bezier curve.
        unrestricted: Whether to include the first and last control points in the optimization
               If True, the first and last control points are fixed to (0, 0) and (1, 0) respectively, 
               and the remaining control points are optimized i.e n_control_points - 2
        auto_batch: Whether to automatically batch the data based on the number of control points.

    Shape:
        - Input: 
            - Input Intervals: `(N, DP-1)` where DP = n_data_points.
            - Control Points: `(N, D, CP)` where D stands for the dimension of Euclidean space, 
            and CP is the number of control points. For 2D applications, D = 2.
            - Weights: `(N, 1, CP)` where CP is the number of control points. 
        - Output:
            - Data Points: `(N, D, DP)` where D is the dimension and DP is the number of data points.
            - Parameter Variables: `(N, 1, DP)` where DP is the number of data points.
            - Intervals: `(N, DP)` where DP is the number of data points.
    """

    def __init__(self, n_control_points: int, n_data_points: int) -> None:
        super().__init__()
        self.n_control_points = n_control_points
        self.n_data_points = n_data_points


    def forward(self, input: Tensor, control_points: Tensor, weights: Tensor) -> Tensor:
        cp, w = self._check_consistency(control_points, weights) # [N, d, n_cp], [N, 1, n_cp]
        bs, pv, intvls = self.generate_bernstein_polynomial(input) # [N, n_cp, n_dp]
        dp = (cp * w) @ bs / (w @ bs + _eps) # [N, d, n_dp]
        return dp, pv, intvls
    
    def _check_consistency(self, control_points: Tensor, weights: Tensor) -> Tensor:
        assert control_points.shape[-1] == self.n_control_points, 'The number of control points is not consistent.'
        assert weights.shape[-1] == self.n_control_points, 'The number of weights is not consistent.'
        assert weights.shape[1] == 1, 'There should be only one weight corresponding to each control point.'
        return control_points, weights

    def generate_bernstein_polynomial(self, intvls: Tensor) -> Tensor:
        pv = torch.cumsum(intvls, -1).clamp(0,1).unsqueeze(1) # [N, 1, n_dp]
        pw1 = torch.arange(0., self.n_control_points, device=intvls.device).view(1, -1, 1) # [1, n_cp, 1]
        pw2 = torch.flip(pw1, (1,)) # [1, n_cp, 1]
        lbs = pw1 * torch.log(pv+_eps) + pw2 * torch.log(1-pv+_eps) \
            + torch.lgamma(torch.tensor(self.n_control_points, device=intvls.device)+_eps).view(1, -1, 1) \
            - torch.lgamma(pw1+1+_eps) - torch.lgamma(pw2+1+_eps) # [N, n_cp, n_dp]
        bs = torch.exp(lbs) # [N, n_cp, n_dp]
        return bs, pv, intvls

    def extra_repr(self) -> str:
        return 'n_control_points={}, n_data_points={}'.format(
            self.n_control_points, self.n_data_points
        ) 
    

class BezierAutoencoder(nn.Module):
    r"""Produces the data points on the Bezier curve, together with coefficients 
        for regularization purposes. Fixes the first and last control points 
        (and weights) to be the same.

    Args:
        n_control_points: number of control points.
        n_data_points: number of data points to be sampled from the Bezier curve.
        cp_layers: size of hidden layers in the control point encoder.
        w_layers: size of hidden layers in the weight encoder.
        f_layers: size of hidden layers in the feature encoder.
        

    Shape:
        -Encoder Input: 
            - Input Coordinates: `(N, D, DP)` where D stands for the dimension of Euclidean space, 
            and DP is the number of data points. For 2D applications, D = 2.
        - Decoder Input/Encoder Output: 
            - Input Features: `(N, H)` where H = in_features.
            - Control Points: `(N, D, CP)` where D stands for the dimension of Euclidean space, 
            and CP is the number of control points. For 2D applications, D = 2.
            - Weights: `(N, 1, CP)` where CP is the number of control points. 
        - Decoder Output:
            - Data Points: `(N, D, DP)` where D is the dimension and DP is the number of data points.
            - Parameter Variables: `(N, 1, DP)` where DP is the number of data points.
            - Intervals: `(N, DP)` where DP is the number of data points.
    """

    def __init__(self, n_control_points: int, n_data_points: int, cp_layers: list = [64,32], w_layers: list = [64, 32], batch_size=1, 
                 auto_batch=False, w_multiplier=2, w_min=0.1, cpx_bound=[-0.75, 1.00], cpy_bound=[-0.75, 0.75], unrestricted=False,
                 activation = nn.Tanh(), activation_cp = nn.GELU(), activation_w = nn.GELU(), learn_weights=True, n_channels=2,
                 no_activ=False, x_scaler=[0.0, 1.0], y_scaler=[0.0, 1.0]):
        super().__init__()
        self.n_control_points = n_control_points
        self.n_data_points = n_data_points
        self.cp_layers = cp_layers
        self.w_layers = w_layers
        self.auto_batch = auto_batch
        self.batch_size = batch_size
        self.unrestricted = unrestricted
        # Note: cp range must include the point [0, 1]
        self.cpx_bound = cpx_bound
        self.cpy_bound = cpy_bound
        self.w_multiplier = w_multiplier
        self.w_min = w_min
        self.learn_weights = learn_weights

        self.x_scaler = x_scaler
        self.y_scaler = y_scaler
        scale_x = x_scaler[1]
        shift_x = x_scaler[0]
        scale_y = y_scaler[1]
        shift_y = y_scaler[0]
        trailing_point = [scale_x*(1.0 - shift_x), scale_y*(0.0 - shift_y)]

        self.base_intvls_init = torch.ones((1, n_data_points), requires_grad=False)* 1.0 / (n_data_points-1)
        self.base_intvls_init[0, 0] = 0
        self.register_buffer('base_intvls', self.base_intvls_init, persistent=False)
        self.register_buffer('base_intvls_batch', self.base_intvls_init, persistent=False)
        
        if not self.unrestricted:
            # Note: Persistent=False means that the buffer will be deleted from the model's state_dict when calling model.state_dict().
            # set the first and last control points to be the same:
            self.register_buffer('cp_loop_point', torch.tensor(trailing_point, requires_grad=False).view(1, 2, 1), persistent=False)
            self.register_buffer('cp_loop_point_batch', torch.tensor(trailing_point, requires_grad=False).view(1, 2, 1), persistent=False)

        # kept the intvls parameter out of init in case we want to use it as a trainable parameter later
        self.bezier_decoder = BezierLayer(n_control_points=n_control_points, n_data_points=n_data_points)
        # self.activation = nn.Tanh()
        # self.activation_cp = nn.GELU()
        # self.activation_w = nn.GELU()

        self.activation = activation
        self.activation_cp = activation_cp
        self.activation_w = activation_w
        if activation_cp == nn.PReLU():
            self.activation_cp = nn.PReLU(cp_layers[0])

        self.cp_encoder = nn.ModuleList([nn.Linear(n_channels*n_data_points, cp_layers[0]), self.activation_cp])
        # Try a convolutional encoder
        for i in range(len(cp_layers)-1):
            if activation_cp == nn.PReLU():
                self.activation_cp = nn.PReLU(cp_layers[i+1])
            
            self.cp_encoder.extend([nn.Linear(cp_layers[i], cp_layers[i+1]), self.activation_cp])
        # subtract 4 because the first and last control points are fixed 
        if self.unrestricted:
            if no_activ:
                self.cp_encoder.extend([nn.Linear(cp_layers[-1], 2*n_control_points)])
            else:
                self.cp_encoder.extend([nn.Linear(cp_layers[-1], 2*n_control_points), nn.Tanh()])
        else:
            if no_activ:
                self.cp_encoder.extend([nn.Linear(cp_layers[-1], 2*n_control_points - 4)])
            else:
                self.cp_encoder.extend([nn.Linear(cp_layers[-1], 2*n_control_points - 4), nn.Tanh()])

        self.w_encoder = nn.ModuleList([nn.Linear(n_channels*n_data_points, w_layers[0]), self.activation_w])
        for i in range(len(w_layers)-1):
            if activation_w == nn.PReLU():
                self.activation_w = nn.PReLU(w_layers[i+1])
            self.w_encoder.extend([nn.Linear(w_layers[i], w_layers[i+1]), self.activation_w])
        # subtract 2 because the first and last weights are fixed
        if self.unrestricted:
            self.w_encoder.extend([nn.Linear(w_layers[-1], n_control_points), nn.Sigmoid()])
            self.w_size = n_control_points
        else:
            self.w_encoder.extend([nn.Linear(w_layers[-1], n_control_points-2), nn.Sigmoid()])
            self.w_size = n_control_points-2

    def change_batch_size(self, batch_size):
        self.batch_size = batch_size
        self.base_intvls_batch = self.base_intvls.repeat(self.batch_size, 1)
        if not self.unrestricted:
            self.cp_loop_point_batch = self.cp_loop_point.repeat(self.batch_size, 1, 1)

    def change_auto_batch(self, auto_batch):
        self.auto_batch = auto_batch

    def cp_transform(self, cp_ae):
        # Transforms the control points and weights from [-1, 1] to the desired range
        cp_ae = (cp_ae + 1) / 2
        cp_ae = cp_ae * torch.tensor([self.cpx_bound[1] - self.cpx_bound[0], self.cpy_bound[1] - self.cpy_bound[0]], device=cp_ae.device).view(1, 2, 1)
        cp_ae = cp_ae + torch.tensor([self.cpx_bound[0], self.cpy_bound[0]], device=cp_ae.device).view(1, 2, 1)
        return cp_ae
    
    
    def forward(self, x):
        # x: [N, D, DP]; N is the batch size, D is the dimension, DP is the number of data points
        # cp_ae: [N, D, CP-2]; CP is the number of control points, cp_ae is the control points after encoding (the first and last control points are fixed)
        # w_ae: [N, 1, CP-2] ; w_ae is the weights after encoding (the first and last weights are fixed)
        # cp: [N, D, CP]; cp is the control points after concatenating the first and last control points
        # w: [N, 1, CP]; w is the weights after concatenating the first and last weights
        # dp: [N, D, DP]

        cp, w = self.encode(x)

        dp, pv, intvls = self.decode(cp, w)

        return dp, pv, intvls, cp, w
    
    def decode(self, cp, w):
        if self.auto_batch:
            intvl_b = self.base_intvls.repeat(cp.shape[0], 1).to(cp.device)
            dp, pv, intvls = self.bezier_decoder(intvl_b, cp, w)
        else:
            dp, pv, intvls = self.bezier_decoder(self.base_intvls_batch, cp, w)
        return dp, pv, intvls
    
    def decode_z(self, z, z_ae_mode=False, normalized_data=False, denormalize_output=False):
        # z: [N, D, CP]

        w = z[:, 0, :].unsqueeze(1)
        cp = z[:, 1:, :]
        if normalized_data:
            # take [-1, 1] and decode to desired range
            cp = self.cp_transform(cp)
            # w = ((w + 1) / 2)*self.w_multiplier
            # back to [w_min, 1] from [-1, 1]
            w = ((w + 1) / 2)*(self.w_multiplier-self.w_min) + self.w_min

        if z_ae_mode and not self.unrestricted:
            if self.auto_batch:
                cp_loop_point_b = self.cp_loop_point.repeat(cp.shape[0], 1, 1).to(cp.device)
                cp = torch.cat((cp_loop_point_b, cp, cp_loop_point_b), dim=2)
            else:
                cp = torch.cat((self.cp_loop_point_batch, cp, self.cp_loop_point_batch), dim=2)
            # w = nn.ConstantPad1d((1, 1), self.w_multiplier)(w)
            w = nn.ConstantPad1d((1, 1), 1.0)(w)
        
        dp, pv, intvls = self.decode(cp, w)
        if denormalize_output:
            dp[:, 0, :] = dp[:, 0, :] / self.x_scaler[1] + self.x_scaler[0]
            dp[:, 1, :] = dp[:, 1, :] / self.y_scaler[1] + self.y_scaler[0]

        return dp, pv, intvls
    
    def encode(self, x, return_z=False, z_ae_mode=False, normalize_output=False, scale_input=False):

        if scale_input:
            x[:, 0, :] = (x[:, 0, :] - self.x_scaler[0]) * self.x_scaler[1]
            x[:, 1, :] = (x[:, 1, :] - self.y_scaler[0]) * self.y_scaler[1]

        # flatten input points
        x = x.flatten(start_dim=1)
        if self.learn_weights:
            w = x
        else:
            # weights are fixed
            w = torch.ones(x.shape[0], 1, self.w_size, device=x.device)
        cp = x

        # control point encoder
        for layer in self.cp_encoder:
            cp = layer(cp)
        
        if self.unrestricted:
            cp = cp.view(-1, 2, self.n_control_points)
        else:
            cp = cp.view(-1, 2, self.n_control_points-2)

        if return_z and normalize_output:
            cp_out = cp
            if not self.unrestricted:
                if self.auto_batch:
                    cp_loop_point_b = self.cp_loop_point.repeat(cp_out.shape[0], 1, 1)
                    cp_out = torch.cat((cp_loop_point_b, cp_out, cp_loop_point_b), dim=2)
                else:
                    cp_out = torch.cat((self.cp_loop_point_batch, cp_out, self.cp_loop_point_batch), dim=2)

        # extra linear feature layer
        if z_ae_mode:
            if normalize_output:
                # [-1, 1] 
                cp_ae = cp
                cp = self.cp_transform(cp)
            else:
                # custom range
                cp = self.cp_transform(cp)
                cp_ae = cp
        # else:
        #     cp = self.cp_transform(cp)

        if not self.unrestricted:
            if self.auto_batch:
                cp_loop_point_b = self.cp_loop_point.repeat(cp.shape[0], 1, 1)
                cp = torch.cat((cp_loop_point_b, cp, cp_loop_point_b), dim=2)
            else:
                cp = torch.cat((self.cp_loop_point_batch, cp, self.cp_loop_point_batch), dim=2)
        
        if self.learn_weights:
            # weight encoder
            for layer in self.w_encoder:
                w = layer(w)

        w = w*self.w_multiplier

        if self.unrestricted:
            w = w.view(-1, 1, self.n_control_points)
        else:
            w = w.view(-1, 1, self.n_control_points-2)

        # Lower bound for the weights
        w = torch.clamp(w, self.w_min, self.w_multiplier)

        if z_ae_mode:
            if normalize_output:
                # Needs to be on [-1, 1] 
                # w_ae = 2*(w/self.w_multiplier) - 1
                w_ae = 2*(w-self.w_min)/(self.w_multiplier-self.w_min) - 1
            else:
                w_ae = w
        
        if not self.unrestricted:
            # pad the first and last weights to be 1 (the first and last control point weights are fixed)
            # w = nn.ConstantPad1d((1, 1), self.w_multiplier)(w) 
            w = nn.ConstantPad1d((1, 1), 1.0)(w) 

        if z_ae_mode:
            # w_ae (N, 1, CP-2)
            # cp_ae (N, 2, CP-2)
            # z_ae = (N, 3, CP-2)
            z_ae = torch.cat([w_ae, cp_ae], dim=1) 
            return z_ae
        
        elif return_z:
            # w (N, 1, CP)
            # cp (N, 2, CP)
            # z = (N, 3, CP)
            if normalize_output:
                w_out = 2*(w-self.w_min)/(self.w_multiplier-self.w_min) - 1
                z = torch.cat([w_out, cp_out], dim=1)
            else:
                z = torch.cat([w, cp], dim=1)
            
            return z
        else:
            return cp, w

    def train_bae(self, bezier_train, bezier_test, device, 
                  bae_stats=None, save_autoencoder=True,
                  n_epochs=1000, batch_size=32, lr_init=0.001, 
                  reg_fac=0.001, use_scheduler=True, lr_schedule='ReduceLROnPlateau', 
                  mode='min', factor=0.1, patience=10, T_max=10, T_0=10, T_mult=2, 
                  model_save_interval=100, stat_interval=10, animate_bezier=False, 
                  bezier_save_name='bezier_ae', bae_stats_save_name='bezier_ae_stats', use_fourier_features=False,
                  ):

        #  Create the animation folder with the bezier_save_name if it does not exist
        if not os.path.exists(os.path.join('results','videos',bezier_save_name)):
            os.makedirs(os.path.join('results','videos',bezier_save_name))

        animate_path = os.path.join('results','videos',bezier_save_name,'bezier') # Path to save the animation
        bae_save_path = os.path.join('model_data','model_checkpoints',bezier_save_name) # Path to save the model
        bae_stats_save_path = os.path.join('model_data','model_checkpoints',bae_stats_save_name) # Path to save the autoencoder stats

        if bae_stats is not None:
            epoch_start = bae_stats['epoch']
            current_loss = bae_stats['current_loss']
            test_loss = bae_stats['test_loss']
            train_loss = bae_stats['train_loss']
            test_loss_mse = bae_stats['test_loss_mse']
        else:
            epoch_start = 0
            current_loss = 999999
            test_loss = np.array([])
            train_loss = np.array([])
            test_loss_mse = np.array([])
        
        self.change_batch_size(batch_size) 
        self.to(device)

        # MSE loss without regularization
        loss_mse = torch.nn.MSELoss()

        # Define the data loader
        train_loader = torch.utils.data.DataLoader(bezier_train, batch_size=batch_size, shuffle=True)

        # Define the optimizer
        optimizer = torch.optim.Adam(self.parameters(), lr=lr_init, amsgrad=True)

        # Create the learning rate scheduler
        if use_scheduler:
            if lr_schedule == 'ReduceLROnPlateau':
                try:
                    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=mode, factor=factor, patience=patience, verbose=True)
                except TypeError:
                    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=mode, factor=factor, patience=patience)
            elif lr_schedule == 'CosineAnnealingLR':
                try:
                    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, verbose=True)
                except TypeError:
                    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
            elif lr_schedule == 'CosineAnnealingWarmRestarts':
                try:
                    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=T_mult, verbose=True)
                except TypeError:
                    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=T_mult)
            else:
                raise ValueError('Invalid learning rate scheduler')

        self.train()
        for epoch in range(epoch_start, n_epochs+epoch_start+1):
            for batch in train_loader:

                if use_fourier_features:
                    x, x_fourier = batch
                    x = x.to(device)
                    x_fourier = x_fourier.to(device)
                else:
                    x = batch
                    x = x.to(device)

                if x.shape[0] != self.batch_size:
                    self.change_batch_size(x.shape[0])

                # Zero the gradients
                optimizer.zero_grad()
                
                # Forward pass
                if use_fourier_features:
                    y, pv, intvls, cp, w = self.forward(x_fourier)
                else:
                    y, pv, intvls, cp, w = self.forward(x)
                
                # Calculate the loss
                loss = loss_reg_fn(y, x, cp, w, reg_fac=reg_fac)
                
                # Backward pass
                loss.backward()
                
                # Update the weights
                optimizer.step()

            if use_scheduler:
                if lr_schedule == 'ReduceLROnPlateau':
                # Calculate the test loss
                    with torch.no_grad():
                        self.change_auto_batch(True)
                        self.eval()
                        if use_fourier_features:
                            test_vals, test_inp = bezier_test[:]
                        else:
                            test_vals = bezier_test[:]
                            test_inp = test_vals
                        test_vals = test_vals.to(device)
                        test_inp = test_inp.to(device)
                        y0, pv0, intvls0, cp0, w0 = self.forward(test_inp)
                        loss_test = loss_reg_fn(y0, test_vals, cp0, w0, reg_fac=reg_fac)
                        self.change_auto_batch(False)
                        self.train()
                    lr_scheduler.step(loss_test)
                else:
                    lr_scheduler.step()


            if epoch % stat_interval == 0:
                train_loss = np.append(train_loss,[loss.item()])
                with torch.no_grad():
                    self.change_auto_batch(True)
                    self.eval()
                    if use_fourier_features:
                        test_vals, test_inp = bezier_test[:]
                    else:
                        test_vals = bezier_test[:]
                        test_inp = test_vals
                    test_vals = test_vals.to(device)
                    test_inp = test_inp.to(device)
                    y0, pv0, intvls0, cp0, w0 = self(test_inp)
                    test_loss = np.append(test_loss,[loss_reg_fn(y0, test_vals, cp0, w0, reg_fac=reg_fac).item()])
                    # Simple mse without regularization
                    test_loss_mse = np.append(test_loss_mse,[loss_mse(y0, test_vals).item()])
                    
                    self.change_auto_batch(False)
                
                rand_idx = np.random.randint(0, len(bezier_test))
                
                if use_fourier_features:
                    x_plot, x_input = bezier_test[rand_idx]
                    x_plot = x_plot.unsqueeze(0)
                    x_input = x_input.unsqueeze(0)
                else:
                    x_plot = bezier_test[rand_idx].unsqueeze(0)
                    x_input = x_plot
                x_plot = x_plot.to(device)
                x_input = x_input.to(device)

                with torch.no_grad():
                    self.change_auto_batch(True)
                    self.eval()
                    y_plot, pv, intvls, cp_plot, w_plot = self.forward(x_input)
                    self.change_auto_batch(False)
                
                x_plot = x_plot.cpu().detach().numpy()
                y_plot = y_plot.cpu().detach().numpy()
                cp_plot = cp_plot.cpu().detach().numpy()
                w_plot = w_plot.cpu().detach().numpy()

                print('cp shape:', cp_plot.shape)
                plt.clf()
                display.clear_output(wait=True)
                # Change the size of the figure displayed
                plt.rcParams['figure.figsize'] = [10, 8]
                plt.xlim(-0.5, 1.25)
                plt.ylim(-0.5, 0.5)

                subtitle = ' Epoch: ' + str(epoch) + ', Train Loss: ' + f'{train_loss[-1]:.2e}' + ', Test Loss: ' + f'{test_loss[-1]:.2e}' +\
                            ', Test MSE: ' + f'{test_loss_mse[-1]:.2e}' + ', LR: ' + f'{optimizer.param_groups[0]["lr"]:.2e}'
                plt.title(subtitle, fontsize=12)
                plt.suptitle(f'Bezier Autoencoder', fontsize=12, fontweight='bold')
                plt.plot(y_plot[0,0,:], y_plot[0,1,:], 'r.')
                plt.plot(x_plot[0,0,:], x_plot[0,1,:], 'b.', alpha=0.5)
                plt.legend(['Predicted', 'True'], loc='upper right')
                plt.scatter(cp_plot[0,0,:], cp_plot[0,1,:], c=w_plot[0,:], cmap='viridis')
                plt.colorbar(label='Weight')
                display.display(plt.gcf())
                self.train()
                if animate_bezier:
                    plt.savefig(animate_path + f'/bezier_ae_{epoch:04d}.png')

            if epoch % model_save_interval == 0 and save_autoencoder:
                torch.save(self, bae_save_path)
                print('Saved autoencoder to', bae_save_path)
                current_loss = test_loss[-1]
                save_model_stats(epoch, current_loss, test_loss, test_loss_mse, train_loss, bae_stats_save_path)

        if save_autoencoder:
            torch.save(self, bae_save_path)
            print('Saved autoencoder to', bae_save_path)
            current_loss = test_loss[-1]
            save_model_stats(epoch, current_loss, test_loss, test_loss_mse, train_loss, bae_stats_save_path)


def norm_data(data, x_scaler=[0.0, 1.0], y_scaler=[0.0, 1.0]):
    data[:,0,:] = (data[:,0,:] - x_scaler[0]) * x_scaler[1]
    data[:,1,:] = (data[:,1,:] - y_scaler[0]) * y_scaler[1]
    
    return data

def norm_train_test_val(data_train, data_test, data_val, x_scaler=[0.0, 1.0], y_scaler=[0.0, 1.0]):
    data_train = norm_data(data_train, x_scaler, y_scaler)
    data_test = norm_data(data_test, x_scaler, y_scaler)
    data_val = norm_data(data_val, x_scaler, y_scaler)
    
    return data_train, data_test, data_val

def fourier_transform_train_test_val(device, mapping_size=8, fourier_scale=10, airfoils_train=None, airfoils_test=None, airfoils_val=None):
    # Utility function to transform the airfoils to fourier space
    # Initialize the fourier feature transform
    fourier_transform = GaussianFourierFeatureTransform(num_input_channels=2,mapping_size=mapping_size,scale=fourier_scale)
    airfoils_train_fourier = fourier_transform(torch.from_numpy(airfoils_train).float().to(device))
    airfoils_test_fourier = fourier_transform(torch.from_numpy(airfoils_test).float().to(device))
    airfoils_val_fourier = fourier_transform(torch.from_numpy(airfoils_val).float().to(device))

    airfoils_train_fourier = airfoils_train_fourier.cpu().detach().numpy()
    airfoils_test_fourier = airfoils_test_fourier.cpu().detach().numpy()
    airfoils_val_fourier = airfoils_val_fourier.cpu().detach().numpy()

    return airfoils_train_fourier, airfoils_test_fourier, airfoils_val_fourier
                    
def load_model(model_name, model_folder=['model_data','model_checkpoints'], device='cpu'):

    # If it is a string, convert to list
    if isinstance(model_folder, str):
        model_folder = [model_folder]

    load_path = os.path.join(*model_folder, model_name)
    model = torch.load(load_path).to(device)
    print('Loaded model from', load_path)
    model.eval()
    model.change_auto_batch(True)
    return model

def load_stats(stats_name, stats_folder=['model_data','model_checkpoints']):

    # If it is a string, convert to list
    if isinstance(stats_folder, str):
        stats_folder = [stats_folder]

    load_path = os.path.join(*stats_folder, stats_name)
    stats = torch.load(load_path)
    return stats

# def load_train_test_val_pkl(load_name,load_folder='processed_data', output_torch=False, device='cpu'):
#     # Loads from the processed_data
    
#     # If it is a string, convert to list
#     if isinstance(load_folder, str):
#         load_folder = ['processed_data',load_folder]
    
#     load_path = os.path.join(*load_folder,load_name)

#     with open(load_path, 'rb') as f:
#         data_train, data_test, data_val = pd.read_pickle(f)
    
#     if output_torch:
#         data_train = torch.tensor(data_train).float().to(device)
#         data_test = torch.tensor(data_test).float().to(device)
#         data_val = torch.tensor(data_val).float().to(device)
    
#     return data_train, data_test, data_val

def save_encoded_train_test_val_pkl(encoded_airfoils_train, encoded_airfoils_test, encoded_airfoils_val, save_name, save_folder=['processed_data','biased']):
    
    # If it is a string, convert to list
    if isinstance(save_folder, str):
        save_folder = ['processed_data',save_folder] 
    
    # Saves to the processed_data
    save_path = os.path.join(*save_folder,save_name)

    print('Saving to', save_path)

    with open(save_path, 'wb') as f:
        pd.to_pickle([encoded_airfoils_train, encoded_airfoils_test, encoded_airfoils_val], f)

def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)

def loss_reg_fn(y, x, cp, w, reg_fac = 0.001):
    mean_reg = torch.norm(cp[:, :, 1:] - cp[:, :, :-1], dim=1).mean()
    # w_loss = torch.mean(w[:, :, 1:-1])
    # cp_loss = torch.norm(cp[:, :, 1:] - cp[:, :, :-1], dim=1).mean()
    # end_loss = torch.pairwise_distance(cp[:, :, 0], cp[:, :, -1]).mean()
    return F.mse_loss(y, x) + reg_fac*mean_reg

def save_model_stats(epoch, current_loss, test_loss, test_loss_mse, train_loss, stats_save_path):
    torch.save({
        'epoch': epoch,
        'current_loss': current_loss,
        'test_loss': test_loss,
        'train_loss': train_loss,
        'test_loss_mse': test_loss_mse,
        }, stats_save_path)

def encode_train_test_val(bae, device, airfoils_train, airfoils_test, airfoils_val, output_torch=False):
    # Encode the airfoils using the trained autoencoder
    bae.eval()
    bae.to(device)
    bae.change_auto_batch(True)
    encoded_airfoils_train = bae.encode(airfoils_train, z_ae_mode=True, scale_input=True)
    encoded_airfoils_test = bae.encode(airfoils_test, z_ae_mode=True, scale_input=True)
    encoded_airfoils_val = bae.encode(airfoils_val, z_ae_mode=True, scale_input=True)
    # -----------------------------------------------------------

    # Save the encoded data
    if not output_torch:
        # Convert to numpy
        encoded_airfoils_train = encoded_airfoils_train.detach().cpu().numpy()
        encoded_airfoils_test = encoded_airfoils_test.detach().cpu().numpy()
        encoded_airfoils_val = encoded_airfoils_val.detach().cpu().numpy()
    
    return encoded_airfoils_train, encoded_airfoils_test, encoded_airfoils_val

class GaussianFourierFeatureTransform(torch.nn.Module):
    """
    An implementation of Gaussian Fourier feature mapping.

    "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains":
       https://arxiv.org/abs/2006.10739
       https://people.eecs.berkeley.edu/~bmild/fourfeat/index.html

    Given an input of size [batches, num_input_channels, width],
     returns a tensor of size [batches, mapping_size*2, width].
    """

    def __init__(self, num_input_channels, mapping_size=8, scale=10):
        super().__init__()

        self._num_input_channels = num_input_channels
        self._mapping_size = mapping_size
        self._B = torch.randn((num_input_channels, mapping_size)) * scale

    def forward(self, x):

        batches, channels, width = x.shape

        assert channels == self._num_input_channels,\
            "Expected input to have {} channels (got {} channels)".format(self._num_input_channels, channels)

        # Make shape compatible for matmul with _B.
        # From [B, C, W] to [(B*W), C].
        x = x.permute(0, 2, 1).reshape(batches * width, channels)

        x = x @ self._B.to(x.device)

        # From [(B*W), C] to [B, W, C]
        x = x.view(batches, width, self._mapping_size)
        # From [B, W, C] to [B, C, W]
        x = x.permute(0, 2, 1)

        x = 2 * torch.pi * x
        return torch.cat([torch.sin(x), torch.cos(x)], dim=1)
