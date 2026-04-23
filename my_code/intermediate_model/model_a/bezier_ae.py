import torch
import torch.nn as nn
import torch.nn.functional as F
import os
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

    def __init__(self, n_control_points: int, n_data_points: int) -> None:
        super().__init__()
        self.n_control_points = n_control_points
        self.n_data_points = n_data_points

    def forward(self, input: Tensor, control_points: Tensor, weights: Tensor) -> Tensor:
        bs, pv, intvls = self.gen_ploy(input)
        dp = (control_points * weights) @ bs / (weights @ bs + _eps)
        return dp, pv, intvls

    def gen_ploy(self, intvls: Tensor) -> Tensor:
        pv = torch.cumsum(intvls, -1).clamp(0,1).unsqueeze(1) 
        pw1 = torch.arange(0., self.n_control_points, device=intvls.device).view(1, -1, 1) 
        pw2 = torch.flip(pw1, (1,))
        lbs = pw1 * torch.log(pv+_eps) + pw2 * torch.log(1-pv+_eps) \
            + torch.lgamma(torch.tensor(self.n_control_points, device=intvls.device)+_eps).view(1, -1, 1) \
            - torch.lgamma(pw1+1+_eps) - torch.lgamma(pw2+1+_eps) 
        bs = torch.exp(lbs) 
        return bs, pv, intvls

    def extra_repr(self) -> str:
        return 'n_control_points={}, n_data_points={}'.format(
            self.n_control_points, self.n_data_points
        ) 
    

class BezierAutoencoder(nn.Module):
    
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
            self.register_buffer('cp_loop_point', torch.tensor(trailing_point, requires_grad=False).view(1, 2, 1), persistent=False)
            self.register_buffer('cp_loop_point_batch', torch.tensor(trailing_point, requires_grad=False).view(1, 2, 1), persistent=False)

        self.bezier_decoder = BezierLayer(n_control_points=n_control_points, n_data_points=n_data_points)

        self.activation = activation
        self.activation_cp = activation_cp
        self.activation_w = activation_w
        if activation_cp == nn.PReLU():
            self.activation_cp = nn.PReLU(cp_layers[0])

        self.cp_encoder = nn.ModuleList([nn.Linear(n_channels*n_data_points, cp_layers[0]), self.activation_cp])
        
        for i in range(len(cp_layers)-1):
            if activation_cp == nn.PReLU():
                self.activation_cp = nn.PReLU(cp_layers[i+1])
            
            self.cp_encoder.extend([nn.Linear(cp_layers[i], cp_layers[i+1]), self.activation_cp])
        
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
        cp_ae = (cp_ae + 1) / 2
        cp_ae = cp_ae * torch.tensor([self.cpx_bound[1] - self.cpx_bound[0], self.cpy_bound[1] - self.cpy_bound[0]], device=cp_ae.device).view(1, 2, 1)
        cp_ae = cp_ae + torch.tensor([self.cpx_bound[0], self.cpy_bound[0]], device=cp_ae.device).view(1, 2, 1)
        return cp_ae
    
    def forward(self, x):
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
        w = z[:, 0, :].unsqueeze(1)
        cp = z[:, 1:, :]
        if normalized_data:
            cp = self.cp_transform(cp)
            w = ((w + 1) / 2)*(self.w_multiplier-self.w_min) + self.w_min

        if z_ae_mode and not self.unrestricted:
            if self.auto_batch:
                cp_loop_point_b = self.cp_loop_point.repeat(cp.shape[0], 1, 1).to(cp.device)
                cp = torch.cat((cp_loop_point_b, cp, cp_loop_point_b), dim=2)
            else:
                cp = torch.cat((self.cp_loop_point_batch, cp, self.cp_loop_point_batch), dim=2)
            w = nn.ConstantPad1d((1, 1), 1.0)(w)
        
        dp, pv, intvls = self.decode(cp, w)
        if denormalize_output:
            dp[:, 0, :] = dp[:, 0, :] / self.x_scaler[1] + self.x_scaler[0]
            dp[:, 1, :] = dp[:, 1, :] / self.y_scaler[1] + self.y_scaler[0]

        return dp, pv, intvls
    
    def encode(self, x, return_z=False, z_ae_mode=False, normalize_output=False, scale_input=False): #takes x
        #normize input    
        if scale_input:
            x[:, 0, :] = (x[:, 0, :] - self.x_scaler[0]) * self.x_scaler[1]
            x[:, 1, :] = (x[:, 1, :] - self.y_scaler[0]) * self.y_scaler[1]

        x = x.flatten(start_dim=1) #[B, 2, 192] -> [B, 384]

        #MLP for control points
        if self.learn_weights:
            w = x
        else:
            w = torch.ones(x.shape[0], 1, self.w_size, device=x.device)
        cp = x

        #linear -> gelu -> linear -> gelu -> linear -> gelu -> linear -> tanh    
        #[B, 384]->[B, 384]->[B, 384]->[B, 384]->         ...         -> [B, 62]
        for layer in self.cp_encoder:
            cp = layer(cp)
        
        #[B, 62] -> [B, 2, 32] (if unrestricted) or [B, 2, 30] (if restricted)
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

        #transform control points from [-1, 1] (result form tanh) to actual bounds
        if z_ae_mode:
            if normalize_output:
                cp_ae = cp
                cp = self.cp_transform(cp)
            else:
                cp = self.cp_transform(cp)
                cp_ae = cp

        if not self.unrestricted:
            if self.auto_batch:
                cp_loop_point_b = self.cp_loop_point.repeat(cp.shape[0], 1, 1)
                cp = torch.cat((cp_loop_point_b, cp, cp_loop_point_b), dim=2)
            else:
                cp = torch.cat((self.cp_loop_point_batch, cp, self.cp_loop_point_batch), dim=2)
        
        #MLP for weights
        if self.learn_weights:
            for layer in self.w_encoder:
                w = layer(w)

        w = w*self.w_multiplier

        if self.unrestricted:
            w = w.view(-1, 1, self.n_control_points)
        else:
            w = w.view(-1, 1, self.n_control_points-2)

        w = torch.clamp(w, self.w_min, self.w_multiplier)

        if z_ae_mode:
            if normalize_output:
                w_ae = 2*(w-self.w_min)/(self.w_multiplier-self.w_min) - 1
            else:
                w_ae = w
        
        if not self.unrestricted:
            w = nn.ConstantPad1d((1, 1), 1.0)(w) 

        if z_ae_mode:
            z_ae = torch.cat([w_ae, cp_ae], dim=1) 
            return z_ae
        
        elif return_z:
            if normalize_output:
                w_out = 2*(w-self.w_min)/(self.w_multiplier-self.w_min) - 1
                z = torch.cat([w_out, cp_out], dim=1)
            else:
                z = torch.cat([w, cp], dim=1)
            
            return z
        else:
            return cp, w #return control points and weights

    def train_bae(self, bezier_train, bezier_test, device, 
                  bae_stats=None, save_autoencoder=True,
                  n_epochs=1000, batch_size=32, lr_init=0.001, 
                  reg_fac=0.001, use_scheduler=True, T_max=10,
                  model_save_interval=100, stat_interval=10, animate_bezier=False, 
                  bezier_save_name='bezier_ae', bae_stats_save_name='bezier_ae_stats', use_fourier_features=False,
                  ):

        if not os.path.exists(os.path.join('results','videos',bezier_save_name)):
            os.makedirs(os.path.join('results','videos',bezier_save_name))

        animate_path = os.path.join('results','videos',bezier_save_name,'bezier') 
        bae_save_path = os.path.join('model_data','model_checkpoints',bezier_save_name) 
        bae_stats_save_path = os.path.join('model_data','model_checkpoints',bae_stats_save_name) 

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

        train_loader = torch.utils.data.DataLoader(bezier_train, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr_init, amsgrad=True)

        if use_scheduler:
            try:
                lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, verbose=True)
            except TypeError:
                lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)

        self.train()
        #training loop 
        for epoch in range(epoch_start, n_epochs+epoch_start+1):
            for batch in train_loader: #take a batch of data

                #take the batch and make a fourier feature and x 
                #fourier has more form features then x
                if use_fourier_features:
                    x, x_fourier = batch
                    x = x.to(device)
                    x_fourier = x_fourier.to(device)
                else:
                    x = batch
                    x = x.to(device)

                if x.shape[0] != self.batch_size:
                    self.change_batch_size(x.shape[0])

                optimizer.zero_grad()
                
                #forward pass - with the fourier 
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
                
                #plotting the results
                x_plot = x_plot.cpu().detach().numpy()
                y_plot = y_plot.cpu().detach().numpy()
                cp_plot = cp_plot.cpu().detach().numpy()
                w_plot = w_plot.cpu().detach().numpy()
                print('cp shape:', cp_plot.shape)
                plt.clf()
                display.clear_output(wait=True)
                plt.rcParams['figure.figsize'] = [10, 8]
                plt.xlim(-0.5, 1.25)
                plt.ylim(-0.5, 0.5)
                subtitle = ' Epoch: ' + str(epoch) + ', Train Loss: ' + f'{train_loss[-1]:.2e}' + ', Test Loss: ' + f'{test_loss[-1]:.2e}' + ', Test MSE: ' + f'{test_loss_mse[-1]:.2e}' + ', LR: ' + f'{optimizer.param_groups[0]["lr"]:.2e}'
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

def loss_reg_fn(y, x, cp, w, reg_fac = 0.001):
    mean_reg = torch.norm(cp[:, :, 1:] - cp[:, :, :-1], dim=1).mean()
    return F.mse_loss(y, x) + reg_fac*mean_reg #regularization to encourage smoothness in control points

def save_model_stats(epoch, current_loss, test_loss, test_loss_mse, train_loss, stats_save_path):
    torch.save({
        'epoch': epoch,
        'current_loss': current_loss,
        'test_loss': test_loss,
        'train_loss': train_loss,
        'test_loss_mse': test_loss_mse,
        }, stats_save_path)
