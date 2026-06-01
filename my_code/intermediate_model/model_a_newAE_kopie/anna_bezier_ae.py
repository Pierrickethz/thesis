from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_eps = 1e-7


def convert_str_to_activ(activ_str: str):
    activ_str = activ_str.upper()
    if activ_str == "RELU":
        return nn.ReLU()
    if activ_str == "SIGMOID":
        return nn.Sigmoid()
    if activ_str == "TANH":
        return nn.Tanh()
    if activ_str == "LEAKYRELU":
        return nn.LeakyReLU()
    if activ_str == "PRELU":
        return nn.PReLU()
    if activ_str == "SOFTMAX":
        return nn.Softmax(dim=-1)
    if activ_str == "ELU":
        return nn.ELU()
    if activ_str == "SELU":
        return nn.SELU()
    if activ_str == "CELU":
        return nn.CELU()
    if activ_str == "GLU":
        return nn.GLU()
    if activ_str == "GELU":
        return nn.GELU()
    raise ValueError(f"Activation function '{activ_str}' not supported.")


class BezierLayer(nn.Module):
    def __init__(self, n_control_points: int, n_data_points: int) -> None:
        super().__init__()
        self.n_control_points = n_control_points
        self.n_data_points = n_data_points

    def forward(self, input: Tensor, control_points: Tensor, weights: Tensor):
        assert control_points.shape[-1] == self.n_control_points
        assert weights.shape[-1] == self.n_control_points
        assert weights.shape[1] == 1
        bs, pv, intvls = self.generate_bernstein_polynomial(input)
        dp = (control_points * weights) @ bs / (weights @ bs + _eps)
        return dp, pv, intvls

    def generate_bernstein_polynomial(self, intvls: Tensor):
        pv = torch.cumsum(intvls, -1).clamp(0, 1).unsqueeze(1)
        pw1 = torch.arange(0.0, self.n_control_points, device=intvls.device).view(1, -1, 1)
        pw2 = torch.flip(pw1, (1,))
        lbs = (
            pw1 * torch.log(pv + _eps)
            + pw2 * torch.log(1 - pv + _eps)
            + torch.lgamma(torch.tensor(self.n_control_points, device=intvls.device) + _eps).view(1, -1, 1)
            - torch.lgamma(pw1 + 1 + _eps)
            - torch.lgamma(pw2 + 1 + _eps)
        )
        bs = torch.exp(lbs)
        return bs, pv, intvls


class BezierAutoencoder(nn.Module):
    def __init__(
        self,
        n_control_points: int,
        n_data_points: int,
        cp_layers: list = [64, 32],
        w_layers: list = [64, 32],
        batch_size=1,
        auto_batch=False,
        w_multiplier=2,
        w_min=0.1,
        cpx_bound=[-0.75, 1.00],
        cpy_bound=[-0.75, 0.75],
        unrestricted=False,
        activation="tanh",
        activation_cp="gelu",
        activation_w="gelu",
        learn_weights=True,
        n_channels=2,
        no_activ=False,
        x_scaler=[0.0, 1.0],
        y_scaler=[0.0, 1.0],
    ):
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

        trailing_point = [x_scaler[1] * (1.0 - x_scaler[0]), y_scaler[1] * (0.0 - y_scaler[0])]
        self.base_intvls_init = torch.ones((1, n_data_points), requires_grad=False) * 1.0 / (n_data_points - 1)
        self.base_intvls_init[0, 0] = 0
        self.register_buffer("base_intvls", self.base_intvls_init, persistent=False)
        self.register_buffer("base_intvls_batch", self.base_intvls_init, persistent=False)

        if not self.unrestricted:
            base_loop_point = torch.tensor(trailing_point, requires_grad=False).view(1, 2, 1)
            self.register_buffer("cp_loop_point", base_loop_point, persistent=False)
            self.register_buffer("cp_loop_point_batch", base_loop_point.repeat(batch_size, 1, 1), persistent=False)

        self.bezier_decoder = BezierLayer(n_control_points=n_control_points, n_data_points=n_data_points)
        self.activation = convert_str_to_activ(activation)
        self.activation_cp = convert_str_to_activ(activation_cp)
        self.activation_w = convert_str_to_activ(activation_w)

        self.cp_encoder = nn.ModuleList([nn.Linear(n_channels * n_data_points, cp_layers[0]), self.activation_cp])
        for i in range(len(cp_layers) - 1):
            self.cp_encoder.extend([nn.Linear(cp_layers[i], cp_layers[i + 1]), self.activation_cp])
        cp_out = 2 * n_control_points if self.unrestricted else 2 * n_control_points - 4
        self.cp_encoder.append(nn.Linear(cp_layers[-1], cp_out))
        if not no_activ:
            self.cp_encoder.append(nn.Tanh())

        self.w_encoder = nn.ModuleList([nn.Linear(n_channels * n_data_points, w_layers[0]), self.activation_w])
        for i in range(len(w_layers) - 1):
            self.w_encoder.extend([nn.Linear(w_layers[i], w_layers[i + 1]), self.activation_w])
        self.w_size = n_control_points if self.unrestricted else n_control_points - 2
        self.w_encoder.extend([nn.Linear(w_layers[-1], self.w_size), nn.Sigmoid()])

    def change_batch_size(self, batch_size):
        self.batch_size = batch_size
        self.base_intvls_batch = self.base_intvls.repeat(self.batch_size, 1)
        if not self.unrestricted:
            self.cp_loop_point_batch = self.cp_loop_point.repeat(self.batch_size, 1, 1)

    def change_auto_batch(self, auto_batch):
        self.auto_batch = auto_batch

    def cp_transform(self, cp_ae):
        cp_ae = (cp_ae + 1) / 2
        cp_ae = cp_ae * torch.tensor(
            [self.cpx_bound[1] - self.cpx_bound[0], self.cpy_bound[1] - self.cpy_bound[0]],
            device=cp_ae.device,
        ).view(1, 2, 1)
        return cp_ae + torch.tensor([self.cpx_bound[0], self.cpy_bound[0]], device=cp_ae.device).view(1, 2, 1)

    def forward(self, x):
        cp, w = self.encode(x)
        dp, pv, intvls = self.decode(cp, w)
        return dp, pv, intvls, cp, w

    def decode(self, cp, w):
        if self.auto_batch:
            intvl_b = self.base_intvls.repeat(cp.shape[0], 1).to(cp.device)
            return self.bezier_decoder(intvl_b, cp, w)
        return self.bezier_decoder(self.base_intvls_batch, cp, w)

    def decode_z(self, z, z_ae_mode=False, normalized_data=False, denormalize_output=False):
        w = z[:, 0, :].unsqueeze(1)
        cp = z[:, 1:, :]
        if normalized_data:
            cp = self.cp_transform(cp)
            w = ((w + 1) / 2) * (self.w_multiplier - self.w_min) + self.w_min
        if z_ae_mode and not self.unrestricted:
            cp_loop_point_b = self.cp_loop_point.repeat(cp.shape[0], 1, 1).to(cp.device)
            cp = torch.cat((cp_loop_point_b, cp, cp_loop_point_b), dim=2)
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
        x = x.flatten(start_dim=1)
        w = x if self.learn_weights else torch.ones(x.shape[0], 1, self.w_size, device=x.device)
        cp = x
        for layer in self.cp_encoder:
            cp = layer(cp)
        cp = cp.view(-1, 2, self.n_control_points if self.unrestricted else self.n_control_points - 2)

        if return_z and normalize_output:
            cp_out = cp
            if not self.unrestricted:
                cp_loop_point_b = self.cp_loop_point.repeat(cp_out.shape[0], 1, 1).to(cp.device)
                cp_out = torch.cat((cp_loop_point_b, cp_out, cp_loop_point_b), dim=2)

        if z_ae_mode:
            if normalize_output:
                cp_ae = cp
                cp = self.cp_transform(cp)
            else:
                cp = self.cp_transform(cp)
                cp_ae = cp

        if not self.unrestricted:
            cp_loop_point_b = self.cp_loop_point.repeat(cp.shape[0], 1, 1).to(cp.device)
            cp = torch.cat((cp_loop_point_b, cp, cp_loop_point_b), dim=2)

        if self.learn_weights:
            for layer in self.w_encoder:
                w = layer(w)
        w = torch.clamp(w * self.w_multiplier, self.w_min, self.w_multiplier)
        w = w.view(-1, 1, self.n_control_points if self.unrestricted else self.n_control_points - 2)

        if z_ae_mode:
            if normalize_output:
                w_ae = 2 * (w - self.w_min) / (self.w_multiplier - self.w_min) - 1
            else:
                w_ae = w

        if not self.unrestricted:
            w = nn.ConstantPad1d((1, 1), 1.0)(w)

        if z_ae_mode:
            return torch.cat([w_ae, cp_ae], dim=1)
        if return_z:
            if normalize_output:
                w_out = 2 * (w - self.w_min) / (self.w_multiplier - self.w_min) - 1
                z = torch.cat([w_out, cp_out], dim=1)
            else:
                z = torch.cat([w, cp], dim=1)
            return z
        return cp, w


def loss_reg_fn(y, x, cp, w, reg_fac=0.001):
    mean_reg = torch.norm(cp[:, :, 1:] - cp[:, :, :-1], dim=1).mean()
    return F.mse_loss(y, x) + reg_fac * mean_reg
