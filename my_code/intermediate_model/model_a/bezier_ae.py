import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_eps = 1e-7


class Layer(nn.Module):
    def __init__(self, n_control_points: int, n_data_points: int) -> None:
        super().__init__()
        self.n_control_points = n_control_points
        self.n_data_points = n_data_points

    def forward(self, input: Tensor, control_points: Tensor, weights: Tensor) -> Tensor:
        bs, pv, intvls = self.gen_ploy(input)
        dp = (control_points * weights) @ bs / (weights @ bs + _eps)
        return dp, pv, intvls

    def gen_ploy(self, intvls: Tensor) -> Tensor:
        pv = torch.cumsum(intvls, dim=-1).clamp(0, 1).unsqueeze(1)
        pw1 = torch.arange(0.0, self.n_control_points, device=intvls.device).view(1, -1, 1)
        pw2 = torch.flip(pw1, dims=(1,))
        lgamma_n = torch.lgamma(torch.tensor(self.n_control_points, device=intvls.device) + _eps).view(1, -1, 1)
        lbs = (
            pw1 * torch.log(pv + _eps)
            + pw2 * torch.log(1 - pv + _eps)
            + lgamma_n
            - torch.lgamma(pw1 + 1 + _eps)
            - torch.lgamma(pw2 + 1 + _eps)
        )
        bs = torch.exp(lbs)
        return bs, pv, intvls

    def extra_repr(self) -> str:
        return f"n_control_points={self.n_control_points}, n_data_points={self.n_data_points}"


class BAE(nn.Module):
    def __init__(
        self,
        n_control_points: int,
        n_data_points: int,
        cp_layers: list = [64, 32],
        w_layers: list = [64, 32],
        batch_size=1,
        auto_batch=False,
        w_multiplier=2,
        free_w_multiplier=None,
        w_min=0.1,
        cpx_bound=[-0.75, 1.00],
        cpy_bound=[-0.75, 0.75],
        unrestricted=False,
        tip_structure="soft",
        hard_tip_free_shoulders=False,
        hard_tip_duplicate_tip=True,
        hard_tip_use_neighbor_guides=False,
        hard_tip_nose_cap=False,
        hard_tip_fixed_nose_arc=False,
        decoder_mode="global",
        activation=nn.Tanh(),
        activation_cp=nn.GELU(),
        activation_w=nn.GELU(),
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
        self.tip_structure = tip_structure
        self.hard_tip_free_shoulders = hard_tip_free_shoulders
        self.hard_tip_duplicate_tip = hard_tip_duplicate_tip
        self.hard_tip_use_neighbor_guides = hard_tip_use_neighbor_guides
        self.hard_tip_nose_cap = hard_tip_nose_cap
        self.hard_tip_fixed_nose_arc = hard_tip_fixed_nose_arc
        self.decoder_mode = decoder_mode

        self.cpx_bound = cpx_bound
        self.cpy_bound = cpy_bound
        self.w_multiplier = w_multiplier
        self.free_w_multiplier = w_multiplier if free_w_multiplier is None else free_w_multiplier
        self.w_min = w_min
        self.learn_weights = learn_weights

        self.x_scaler = x_scaler
        self.y_scaler = y_scaler
        scale_x = self.x_scaler[1]
        shift_x = self.x_scaler[0]
        scale_y = self.y_scaler[1]
        shift_y = self.y_scaler[0]
        trailing_point = [scale_x * (1.0 - shift_x), scale_y * (0.0 - shift_y)]
        leading_point = [scale_x * (0.0 - shift_x), scale_y * (0.0 - shift_y)]
        self.tip_shoulder_dx_min = max(1e-4, 0.0015 * scale_x)
        self.tip_shoulder_dx_max = max(self.tip_shoulder_dx_min, 0.009 * scale_x)
        self.tip_shoulder_dy_min = max(1e-4, 0.0012 * scale_y)
        self.tip_shoulder_dx_gap = max(1e-4, 0.0045 * scale_x)
        self.tip_shoulder_dy_gap = max(1e-4, 0.0018 * scale_y)
        self.tip_shoulder_dx1_max = max(self.tip_shoulder_dx_min, 0.0025 * scale_x)
        self.tip_shoulder_dx2_max = max(self.tip_shoulder_dx1_max + self.tip_shoulder_dx_gap, 0.0085 * scale_x)
        self.tip_shoulder_dx3_max = max(self.tip_shoulder_dx2_max + self.tip_shoulder_dx_gap, 0.0135 * scale_x)
        self.tip_shoulder_dy1_max = max(self.tip_shoulder_dy_min, 0.0040 * scale_y)
        self.tip_shoulder_dy2_max = max(self.tip_shoulder_dy1_max + self.tip_shoulder_dy_gap, 0.0135 * scale_y)
        self.tip_shoulder_dy3_max = max(self.tip_shoulder_dy2_max + self.tip_shoulder_dy_gap, 0.0210 * scale_y)
        self.tip_cap_dx_min = max(1e-4, 0.0012 * scale_x)
        self.tip_cap_dx_gap = max(1e-4, 0.0018 * scale_x)
        self.tip_cap_dy_min = max(1e-4, 0.0010 * scale_y)
        self.tip_cap_dy_gap = max(1e-4, 0.0016 * scale_y)
        self.tip_landmark_offsets = (9, 6, 3, 1)
        self.hard_tip_weight_profile = (0.55, 1.30, 2.00, 2.00, 1.30, 0.55)
        self.hard_edge_weight = 1.0

        base_intvls_init = torch.ones((1, n_data_points), requires_grad=False) * (1.0 / (n_data_points - 1))
        base_intvls_init[0, 0] = 0
        self.base_intvls_init = base_intvls_init
        self.register_buffer("base_intvls", base_intvls_init, persistent=False)
        self.register_buffer("base_intvls_batch", base_intvls_init, persistent=False)

        if not self.unrestricted:
            loop_point = torch.tensor(trailing_point, requires_grad=False).view(1, 2, 1)
            tip_point = torch.tensor(leading_point, requires_grad=False).view(1, 2, 1)
            self.register_buffer("cp_loop_point", loop_point, persistent=False)
            self.register_buffer("cp_loop_point_batch", loop_point, persistent=False)
            self.register_buffer("cp_tip_point", tip_point, persistent=False)
            self.register_buffer("cp_tip_point_batch", tip_point, persistent=False)
            if self.tip_structure == "hard":
                if self.hard_tip_duplicate_tip:
                    self.restricted_free_cp = 4 if self.hard_tip_free_shoulders else 6
                else:
                    self.restricted_free_cp = 3 if self.hard_tip_free_shoulders else 5
            else:
                self.restricted_free_cp = 3
            if self.tip_structure == "hard":
                self.restricted_free_w = 4 if self.hard_tip_duplicate_tip else 3
            else:
                self.restricted_free_w = 3
        else:
            self.restricted_free_cp = 0
            self.restricted_free_w = 0

        self.bezier_decoder = Layer(n_control_points=n_control_points, n_data_points=n_data_points)

        self.activation = activation
        self.activation_cp = activation_cp
        self.activation_w = activation_w

        self.cp_encoder = self._build_encoder(
            input_dim=n_channels * n_data_points,
            hidden_layers=cp_layers,
            output_dim=2 * n_control_points if self.unrestricted else 2 * n_control_points - 2 * self.restricted_free_cp,
            activation_template=activation_cp,
            final_activation=None if no_activ else nn.Tanh(),
        )

        self.w_size = n_control_points if self.unrestricted else n_control_points - self.restricted_free_w
        self.w_encoder = self._build_encoder(
            input_dim=n_channels * n_data_points,
            hidden_layers=w_layers,
            output_dim=self.w_size,
            activation_template=activation_w,
            final_activation=nn.Sigmoid(),
        )

    def _make_activation(self, activation_template, width):
        if activation_template == nn.PReLU():
            return nn.PReLU(width)
        return activation_template

    def _build_encoder(self, input_dim, hidden_layers, output_dim, activation_template, final_activation):
        layers = []
        prev_dim = input_dim
        for width in hidden_layers:
            layers.append(nn.Linear(prev_dim, width))
            layers.append(self._make_activation(activation_template, width))
            prev_dim = width
        layers.append(nn.Linear(prev_dim, output_dim))
        if final_activation is not None:
            layers.append(final_activation)
        return nn.ModuleList(layers)

    def _apply_layers(self, layers: nn.ModuleList, x: Tensor) -> Tensor:
        for layer in layers:
            x = layer(x)
        return x

    def change_batch_size(self, batch_size):
        self.batch_size = batch_size
        self.base_intvls_batch = self.base_intvls.repeat(self.batch_size, 1)
        if not self.unrestricted:
            self.cp_loop_point_batch = self.cp_loop_point.repeat(self.batch_size, 1, 1)
            self.cp_tip_point_batch = self.cp_tip_point.repeat(self.batch_size, 1, 1)

    def change_auto_batch(self, auto_batch):
        self.auto_batch = auto_batch

    def cp_transform(self, cp_ae):
        cp_ae = (cp_ae + 1) / 2
        cp_ae = cp_ae * torch.tensor(
            [self.cpx_bound[1] - self.cpx_bound[0], self.cpy_bound[1] - self.cpy_bound[0]],
            device=cp_ae.device,
        ).view(1, 2, 1)
        cp_ae = cp_ae + torch.tensor(
            [self.cpx_bound[0], self.cpy_bound[0]],
            device=cp_ae.device,
        ).view(1, 2, 1)
        return cp_ae

    def cp_inverse_transform(self, cp):
        cp = cp - torch.tensor(
            [self.cpx_bound[0], self.cpy_bound[0]],
            device=cp.device,
        ).view(1, 2, 1)
        cp = cp / torch.tensor(
            [self.cpx_bound[1] - self.cpx_bound[0], self.cpy_bound[1] - self.cpy_bound[0]],
            device=cp.device,
        ).view(1, 2, 1)
        return 2 * cp - 1

    def _gather_points(self, contour, idx):
        idx_expanded = idx.view(-1, 1, 1).expand(-1, 2, 1)
        return torch.gather(contour, 2, idx_expanded)

    def _build_hard_contour_landmarks(self, x_ref):
        x_coord = x_ref[:, 0, :]
        n_points = x_ref.shape[2]
        tip_idx = torch.argmin(x_coord, dim=1)
        tail_idx = torch.argmax(x_coord, dim=1)

        tip_point = self._gather_points(x_ref, tip_idx)
        tail_point = self._gather_points(x_ref, tail_idx)

        offsets = torch.tensor(self.tip_landmark_offsets, device=x_ref.device, dtype=tip_idx.dtype).view(1, -1)
        upper_idx = torch.clamp(tip_idx.unsqueeze(1) - offsets, min=0)
        lower_idx = torch.clamp(tip_idx.unsqueeze(1) + torch.flip(offsets, dims=(1,)), max=n_points - 1)

        upper_points = torch.gather(x_ref, 2, upper_idx.unsqueeze(1).expand(-1, 2, -1))
        lower_points = torch.gather(x_ref, 2, lower_idx.unsqueeze(1).expand(-1, 2, -1))

        return {
            "tail_point": tail_point,
            "tip_point": tip_point,
            "upper_point_1": upper_points[:, :, 2:3],
            "lower_point_1": lower_points[:, :, 1:2],
            "upper_point_0": upper_points[:, :, 3:4],
            "lower_point_0": lower_points[:, :, 0:1],
        }

    def _augment_restricted_cp(self, cp, x_ref=None):
        if self.auto_batch:
            cp_loop_point_b = self.cp_loop_point.repeat(cp.shape[0], 1, 1).to(cp.device)
            cp_tip_point_b = self.cp_tip_point.repeat(cp.shape[0], 1, 1).to(cp.device)
        else:
            cp_loop_point_b = self.cp_loop_point_batch
            cp_tip_point_b = self.cp_tip_point_batch

        if self.tip_structure == "hard":
            n_before_tip = (self.n_control_points - (6 if self.hard_tip_duplicate_tip else 5)) // 2
            if self.hard_tip_free_shoulders:
                cp_before_tip = cp[:, :, :n_before_tip]
                cp_tip_upper_raw = cp[:, :, n_before_tip : n_before_tip + 1]
                cp_tip_lower_raw = cp[:, :, n_before_tip + 1 : n_before_tip + 2]
                cp_after_tip = cp[:, :, n_before_tip + 2 :]
                if self.hard_tip_nose_cap and cp_before_tip.shape[2] > 0 and cp_after_tip.shape[2] > 0:
                    cp_tip_upper_0_raw = cp_before_tip[:, :, -1:]
                    cp_tip_lower_0_raw = cp_after_tip[:, :, :1]
                    cp_before_tip = cp_before_tip[:, :, :-1]
                    cp_after_tip = cp_after_tip[:, :, 1:]
                else:
                    cp_tip_upper_0_raw = None
                    cp_tip_lower_0_raw = None
            else:
                cp_before_tip = cp[:, :, :n_before_tip]
                cp_after_tip = cp[:, :, n_before_tip:]
            if x_ref is not None:
                landmarks = self._build_hard_contour_landmarks(x_ref)
                cp_loop_point_b = landmarks["tail_point"]
                cp_tip_point_b = landmarks["tip_point"]
                if self.hard_tip_free_shoulders:
                    tip_x = cp_tip_point_b[:, 0:1, :]
                    tip_y = cp_tip_point_b[:, 1:2, :]
                    upper_dx = torch.clamp(
                        torch.abs(cp_tip_upper_raw[:, 0:1, :] - tip_x),
                        min=self.tip_shoulder_dx_min,
                        max=self.tip_shoulder_dx3_max,
                    )
                    lower_dx = torch.clamp(
                        torch.abs(cp_tip_lower_raw[:, 0:1, :] - tip_x),
                        min=self.tip_shoulder_dx_min,
                        max=self.tip_shoulder_dx3_max,
                    )
                    upper_dy = torch.clamp(
                        torch.abs(cp_tip_upper_raw[:, 1:2, :] - tip_y),
                        min=self.tip_shoulder_dy_min,
                        max=self.tip_shoulder_dy3_max,
                    )
                    lower_dy = torch.clamp(
                        torch.abs(cp_tip_lower_raw[:, 1:2, :] - tip_y),
                        min=self.tip_shoulder_dy_min,
                        max=self.tip_shoulder_dy3_max,
                    )
                    cp_tip_upper_1 = torch.cat((tip_x + upper_dx, tip_y + upper_dy), dim=1)
                    cp_tip_lower_1 = torch.cat((tip_x + lower_dx, tip_y - lower_dy), dim=1)
                    if self.hard_tip_nose_cap and cp_tip_upper_0_raw is not None and cp_tip_lower_0_raw is not None:
                        if self.hard_tip_fixed_nose_arc:
                            cp_tip_upper_0 = landmarks["upper_point_0"]
                            cp_tip_lower_0 = landmarks["lower_point_0"]
                        else:
                            upper0_dx_max = torch.clamp(upper_dx - self.tip_cap_dx_gap, min=self.tip_cap_dx_min)
                            lower0_dx_max = torch.clamp(lower_dx - self.tip_cap_dx_gap, min=self.tip_cap_dx_min)
                            upper0_dy_max = torch.clamp(upper_dy - self.tip_cap_dy_gap, min=self.tip_cap_dy_min)
                            lower0_dy_max = torch.clamp(lower_dy - self.tip_cap_dy_gap, min=self.tip_cap_dy_min)
                            upper0_dx = torch.clamp(
                                torch.abs(cp_tip_upper_0_raw[:, 0:1, :] - tip_x),
                                min=self.tip_cap_dx_min,
                            )
                            upper0_dx = torch.minimum(upper0_dx, upper0_dx_max)
                            lower0_dx = torch.clamp(
                                torch.abs(cp_tip_lower_0_raw[:, 0:1, :] - tip_x),
                                min=self.tip_cap_dx_min,
                            )
                            lower0_dx = torch.minimum(lower0_dx, lower0_dx_max)
                            upper0_dy = torch.clamp(
                                torch.abs(cp_tip_upper_0_raw[:, 1:2, :] - tip_y),
                                min=self.tip_cap_dy_min,
                            )
                            upper0_dy = torch.minimum(upper0_dy, upper0_dy_max)
                            lower0_dy = torch.clamp(
                                torch.abs(cp_tip_lower_0_raw[:, 1:2, :] - tip_y),
                                min=self.tip_cap_dy_min,
                            )
                            lower0_dy = torch.minimum(lower0_dy, lower0_dy_max)
                            cp_tip_upper_0 = torch.cat((tip_x + upper0_dx, tip_y + upper0_dy), dim=1)
                            cp_tip_lower_0 = torch.cat((tip_x + lower0_dx, tip_y - lower0_dy), dim=1)
                else:
                    cp_tip_upper_1 = landmarks["upper_point_1"]
                    cp_tip_lower_1 = landmarks["lower_point_1"]
            else:
                tip_x = cp_tip_point_b[:, 0:1, :]
                tip_y = cp_tip_point_b[:, 1:2, :]
                if self.hard_tip_free_shoulders:
                    upper_dx = torch.clamp(
                        torch.abs(cp_tip_upper_raw[:, 0:1, :] - tip_x),
                        min=self.tip_shoulder_dx_min,
                        max=self.tip_shoulder_dx3_max,
                    )
                    lower_dx = torch.clamp(
                        torch.abs(cp_tip_lower_raw[:, 0:1, :] - tip_x),
                        min=self.tip_shoulder_dx_min,
                        max=self.tip_shoulder_dx3_max,
                    )
                    upper_dy = torch.clamp(
                        torch.abs(cp_tip_upper_raw[:, 1:2, :] - tip_y),
                        min=self.tip_shoulder_dy_min,
                        max=self.tip_shoulder_dy3_max,
                    )
                    lower_dy = torch.clamp(
                        torch.abs(cp_tip_lower_raw[:, 1:2, :] - tip_y),
                        min=self.tip_shoulder_dy_min,
                        max=self.tip_shoulder_dy3_max,
                    )
                    cp_tip_upper_1 = torch.cat((tip_x + upper_dx, tip_y + upper_dy), dim=1)
                    cp_tip_lower_1 = torch.cat((tip_x + lower_dx, tip_y - lower_dy), dim=1)
                    if self.hard_tip_nose_cap and cp_tip_upper_0_raw is not None and cp_tip_lower_0_raw is not None:
                        if self.hard_tip_fixed_nose_arc:
                            upper0_dx = torch.clamp(0.4 * upper_dx, min=self.tip_cap_dx_min)
                            lower0_dx = torch.clamp(0.4 * lower_dx, min=self.tip_cap_dx_min)
                            upper0_dy = torch.clamp(0.4 * upper_dy, min=self.tip_cap_dy_min)
                            lower0_dy = torch.clamp(0.4 * lower_dy, min=self.tip_cap_dy_min)
                            cp_tip_upper_0 = torch.cat((tip_x + upper0_dx, tip_y + upper0_dy), dim=1)
                            cp_tip_lower_0 = torch.cat((tip_x + lower0_dx, tip_y - lower0_dy), dim=1)
                        else:
                            upper0_dx_max = torch.clamp(upper_dx - self.tip_cap_dx_gap, min=self.tip_cap_dx_min)
                            lower0_dx_max = torch.clamp(lower_dx - self.tip_cap_dx_gap, min=self.tip_cap_dx_min)
                            upper0_dy_max = torch.clamp(upper_dy - self.tip_cap_dy_gap, min=self.tip_cap_dy_min)
                            lower0_dy_max = torch.clamp(lower_dy - self.tip_cap_dy_gap, min=self.tip_cap_dy_min)
                            upper0_dx = torch.clamp(
                                torch.abs(cp_tip_upper_0_raw[:, 0:1, :] - tip_x),
                                min=self.tip_cap_dx_min,
                            )
                            upper0_dx = torch.minimum(upper0_dx, upper0_dx_max)
                            lower0_dx = torch.clamp(
                                torch.abs(cp_tip_lower_0_raw[:, 0:1, :] - tip_x),
                                min=self.tip_cap_dx_min,
                            )
                            lower0_dx = torch.minimum(lower0_dx, lower0_dx_max)
                            upper0_dy = torch.clamp(
                                torch.abs(cp_tip_upper_0_raw[:, 1:2, :] - tip_y),
                                min=self.tip_cap_dy_min,
                            )
                            upper0_dy = torch.minimum(upper0_dy, upper0_dy_max)
                            lower0_dy = torch.clamp(
                                torch.abs(cp_tip_lower_0_raw[:, 1:2, :] - tip_y),
                                min=self.tip_cap_dy_min,
                            )
                            lower0_dy = torch.minimum(lower0_dy, lower0_dy_max)
                            cp_tip_upper_0 = torch.cat((tip_x + upper0_dx, tip_y + upper0_dy), dim=1)
                            cp_tip_lower_0 = torch.cat((tip_x + lower0_dx, tip_y - lower0_dy), dim=1)
                else:
                    cp_tip_upper_1 = torch.cat((tip_x + self.tip_shoulder_dx1_max, tip_y + self.tip_shoulder_dy1_max), dim=1)
                    cp_tip_lower_1 = torch.cat((tip_x + self.tip_shoulder_dx1_max, tip_y - self.tip_shoulder_dy1_max), dim=1)
                    cp_tip_upper_0 = None
                    cp_tip_lower_0 = None

            if self.hard_tip_free_shoulders and self.hard_tip_use_neighbor_guides:
                if cp_before_tip.shape[2] > 0:
                    upper2_raw = cp_before_tip[:, :, -1:]
                    upper1_dx = cp_tip_upper_1[:, 0:1, :] - tip_x
                    upper1_dy = cp_tip_upper_1[:, 1:2, :] - tip_y
                    upper2_dx_min = torch.clamp(upper1_dx + self.tip_shoulder_dx_gap, max=self.tip_shoulder_dx2_max)
                    upper2_dy_min = torch.clamp(upper1_dy + self.tip_shoulder_dy_gap, max=self.tip_shoulder_dy2_max)
                    upper2_dx = torch.maximum(
                        torch.abs(upper2_raw[:, 0:1, :] - tip_x),
                        upper2_dx_min,
                    )
                    upper2_dx = torch.clamp(upper2_dx, max=self.tip_shoulder_dx3_max)
                    upper2_dy = torch.maximum(
                        torch.abs(upper2_raw[:, 1:2, :] - tip_y),
                        upper2_dy_min,
                    )
                    upper2_dy = torch.clamp(upper2_dy, max=self.tip_shoulder_dy3_max)
                    cp_before_tip = torch.cat(
                        (
                            cp_before_tip[:, :, :-1],
                            torch.cat((tip_x + upper2_dx, tip_y + upper2_dy), dim=1),
                        ),
                        dim=2,
                    )
                if cp_after_tip.shape[2] > 0:
                    lower2_raw = cp_after_tip[:, :, :1]
                    lower1_dx = cp_tip_lower_1[:, 0:1, :] - tip_x
                    lower1_dy = tip_y - cp_tip_lower_1[:, 1:2, :]
                    lower2_dx_min = torch.clamp(lower1_dx + self.tip_shoulder_dx_gap, max=self.tip_shoulder_dx2_max)
                    lower2_dy_min = torch.clamp(lower1_dy + self.tip_shoulder_dy_gap, max=self.tip_shoulder_dy2_max)
                    lower2_dx = torch.maximum(
                        torch.abs(lower2_raw[:, 0:1, :] - tip_x),
                        lower2_dx_min,
                    )
                    lower2_dx = torch.clamp(lower2_dx, max=self.tip_shoulder_dx3_max)
                    lower2_dy = torch.maximum(
                        torch.abs(lower2_raw[:, 1:2, :] - tip_y),
                        lower2_dy_min,
                    )
                    lower2_dy = torch.clamp(lower2_dy, max=self.tip_shoulder_dy3_max)
                    cp_after_tip = torch.cat(
                        (
                            torch.cat((tip_x + lower2_dx, tip_y - lower2_dy), dim=1),
                            cp_after_tip[:, :, 1:],
                        ),
                        dim=2,
                    )
        else:
            n_before_tip = self.n_control_points // 2 - 3
            cp_before_tip = cp[:, :, :n_before_tip]
            cp_tip_upper = cp[:, :, n_before_tip : n_before_tip + 1]
            cp_tip_lower = cp[:, :, n_before_tip + 1 : n_before_tip + 2]
            cp_after_tip = cp[:, :, n_before_tip + 2 :]

            tip_x = cp_tip_point_b[:, 0:1, :]
            cp_tip_upper_x = tip_x + torch.clamp(
                torch.abs(cp_tip_upper[:, 0:1, :] - tip_x),
                min=self.tip_shoulder_dx_min,
            )
            cp_tip_lower_x = tip_x + torch.clamp(
                torch.abs(cp_tip_lower[:, 0:1, :] - tip_x),
                min=self.tip_shoulder_dx_min,
            )
            cp_tip_upper = torch.cat((cp_tip_upper_x, cp_tip_upper[:, 1:2, :]), dim=1)
            cp_tip_lower = torch.cat((cp_tip_lower_x, cp_tip_lower[:, 1:2, :]), dim=1)

        if self.tip_structure == "hard":
            if self.hard_tip_duplicate_tip:
                return torch.cat(
                    (
                        cp_loop_point_b,
                        cp_before_tip,
                        cp_tip_upper_1,
                        cp_tip_point_b,
                        cp_tip_point_b,
                        cp_tip_lower_1,
                        cp_after_tip,
                        cp_loop_point_b,
                    ),
                    dim=2,
                )
            if self.hard_tip_nose_cap and self.hard_tip_free_shoulders:
                return torch.cat(
                    (
                        cp_loop_point_b,
                        cp_before_tip,
                        cp_tip_upper_1,
                        cp_tip_upper_0,
                        cp_tip_point_b,
                        cp_tip_lower_0,
                        cp_tip_lower_1,
                        cp_after_tip,
                        cp_loop_point_b,
                    ),
                    dim=2,
                )
            return torch.cat(
                (
                    cp_loop_point_b,
                    cp_before_tip,
                    cp_tip_upper_1,
                    cp_tip_point_b,
                    cp_tip_lower_1,
                    cp_after_tip,
                    cp_loop_point_b,
                ),
                dim=2,
            )

        return torch.cat(
            (cp_loop_point_b, cp_before_tip, cp_tip_upper, cp_tip_point_b, cp_tip_lower, cp_after_tip, cp_loop_point_b),
            dim=2,
        )

    def _augment_restricted_w(self, w):
        tip_weight = torch.ones((w.shape[0], 1, 1), device=w.device, dtype=w.dtype)
        edge_weight = torch.ones((w.shape[0], 1, 1), device=w.device, dtype=w.dtype)

        if self.tip_structure == "hard":
            n_before_tip = (self.n_control_points - (6 if self.hard_tip_duplicate_tip else 5)) // 2
            w_before_tip = w[:, :, :n_before_tip]
            w_tip_front = w[:, :, n_before_tip : n_before_tip + 2]
            w_after_tip = w[:, :, n_before_tip + 2 :]
            w_tip_upper_1 = w_tip_front[:, :, 0:1]
            w_tip_lower_1 = w_tip_front[:, :, 1:2]
            if self.hard_tip_nose_cap and not self.hard_tip_duplicate_tip and w_before_tip.shape[2] > 0 and w_after_tip.shape[2] > 0:
                w_tip_upper_0 = w_before_tip[:, :, -1:]
                w_tip_lower_0 = w_after_tip[:, :, :1]
                w_before_tip = w_before_tip[:, :, :-1]
                w_after_tip = w_after_tip[:, :, 1:]
            edge_weight = torch.full((w.shape[0], 1, 1), self.hard_edge_weight, device=w.device, dtype=w.dtype)
            if self.hard_tip_duplicate_tip:
                return torch.cat(
                    (
                        edge_weight,
                        w_before_tip,
                        w_tip_upper_1,
                        tip_weight,
                        tip_weight,
                        w_tip_lower_1,
                        w_after_tip,
                        edge_weight,
                    ),
                    dim=2,
                )
            if self.hard_tip_nose_cap:
                return torch.cat(
                    (
                        edge_weight,
                        w_before_tip,
                        w_tip_upper_1,
                        w_tip_upper_0,
                        tip_weight,
                        w_tip_lower_0,
                        w_tip_lower_1,
                        w_after_tip,
                        edge_weight,
                    ),
                    dim=2,
                )
            return torch.cat(
                (
                    edge_weight,
                    w_before_tip,
                    w_tip_upper_1,
                    tip_weight,
                    w_tip_lower_1,
                    w_after_tip,
                    edge_weight,
                ),
                dim=2,
            )

        n_before_tip = self.n_control_points // 2 - 3
        w_before_tip = w[:, :, :n_before_tip]
        w_tip_upper = w[:, :, n_before_tip : n_before_tip + 1]
        w_tip_lower = w[:, :, n_before_tip + 1 : n_before_tip + 2]
        w_after_tip = w[:, :, n_before_tip + 2 :]
        return torch.cat((edge_weight, w_before_tip, w_tip_upper, tip_weight, w_tip_lower, w_after_tip, edge_weight), dim=2)

    def forward(self, x):
        cp, w = self.encode(x)
        dp, pv, intvls = self.decode(cp, w)
        return dp, pv, intvls, cp, w

    def _decode_segment(self, control_points, weights, n_segment_points):
        if n_segment_points <= 1:
            dp = control_points[:, :, :1]
            pv = torch.zeros((control_points.shape[0], 1, 1), device=control_points.device, dtype=control_points.dtype)
            intvls = torch.zeros((control_points.shape[0], 1), device=control_points.device, dtype=control_points.dtype)
            return dp, pv, intvls

        intvls = torch.ones((control_points.shape[0], n_segment_points), device=control_points.device, dtype=control_points.dtype)
        intvls[:, 0] = 0.0
        intvls[:, 1:] = 1.0 / (n_segment_points - 1)
        pv = torch.cumsum(intvls, dim=-1).clamp(0, 1).unsqueeze(1)
        n_cp = control_points.shape[2]
        pw1 = torch.arange(0.0, n_cp, device=control_points.device, dtype=control_points.dtype).view(1, -1, 1)
        pw2 = torch.flip(pw1, dims=(1,))
        lgamma_n = torch.lgamma(torch.tensor(float(n_cp), device=control_points.device, dtype=control_points.dtype) + _eps).view(1, 1, 1)
        lbs = (
            pw1 * torch.log(pv + _eps)
            + pw2 * torch.log(1 - pv + _eps)
            + lgamma_n
            - torch.lgamma(pw1 + 1 + _eps)
            - torch.lgamma(pw2 + 1 + _eps)
        )
        bs = torch.exp(lbs)
        dp = (control_points * weights) @ bs / (weights @ bs + _eps)
        return dp, pv, intvls

    def decode(self, cp, w):
        if self.decoder_mode == "piecewise" and not self.unrestricted:
            if self.tip_structure == "hard" and not self.hard_tip_duplicate_tip:
                tip_idx = cp.shape[2] // 2 - 1
                cp_upper = cp[:, :, : tip_idx + 1]
                w_upper = w[:, :, : tip_idx + 1]
                cp_lower = cp[:, :, tip_idx:]
                w_lower = w[:, :, tip_idx:]
            else:
                tip_left_idx = cp.shape[2] // 2 - 1
                tip_right_idx = cp.shape[2] // 2
                cp_upper = cp[:, :, : tip_left_idx + 1]
                w_upper = w[:, :, : tip_left_idx + 1]
                cp_lower = cp[:, :, tip_right_idx:]
                w_lower = w[:, :, tip_right_idx:]

            n_upper_points = self.n_data_points // 2 + 1
            n_lower_points = self.n_data_points - n_upper_points + 1

            dp_upper, pv_upper, intvls_upper = self._decode_segment(cp_upper, w_upper, n_upper_points)
            dp_lower, pv_lower, intvls_lower = self._decode_segment(cp_lower, w_lower, n_lower_points)

            dp = torch.cat((dp_upper, dp_lower[:, :, 1:]), dim=2)
            pv = torch.cat((pv_upper, pv_lower[:, :, 1:]), dim=2)
            intvls = torch.cat((intvls_upper, intvls_lower[:, 1:]), dim=1)
            return dp, pv, intvls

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
            w = ((w + 1) / 2) * (self.free_w_multiplier - self.w_min) + self.w_min

        if z_ae_mode and not self.unrestricted and cp.shape[2] != self.n_control_points:
            cp = self._augment_restricted_cp(cp)
            w = self._augment_restricted_w(w)

        dp, pv, intvls = self.decode(cp, w)
        if denormalize_output:
            dp[:, 0, :] = dp[:, 0, :] / self.x_scaler[1] + self.x_scaler[0]
            dp[:, 1, :] = dp[:, 1, :] / self.y_scaler[1] + self.y_scaler[0]
        return dp, pv, intvls

    def encode(self, x, return_z=False, z_ae_mode=False, normalize_output=False, scale_input=False):  # takes x
        #normize input
        x = x.clone()
        if scale_input:
            x[:, 0, :] = (x[:, 0, :] - self.x_scaler[0]) * self.x_scaler[1]
            x[:, 1, :] = (x[:, 1, :] - self.y_scaler[0]) * self.y_scaler[1]

        x_geom = x
        x = x.flatten(start_dim=1)  # [B, 2, 192] -> [B, 384]

        #MLP for control points
        cp = self._apply_layers(self.cp_encoder, x)
        if self.unrestricted:
            cp = cp.view(-1, 2, self.n_control_points)
        else:
            cp = cp.view(-1, 2, self.n_control_points - self.restricted_free_cp)

        if self.learn_weights:
            w = self._apply_layers(self.w_encoder, x)
        else:
            w = torch.ones(x.shape[0], self.w_size, device=x.device)

        cp_raw = cp
        cp = self.cp_transform(cp)
        if not self.unrestricted:
            cp = self._augment_restricted_cp(cp, x_ref=x_geom if self.tip_structure == "hard" else None)

        #MLP for weights
        if self.learn_weights:
            pass

        w = w * self.free_w_multiplier
        if self.unrestricted:
            w = w.view(-1, 1, self.n_control_points)
        else:
            w = w.view(-1, 1, self.n_control_points - self.restricted_free_w)
        w = torch.clamp(w, self.w_min, self.free_w_multiplier)
        w_raw = w

        if not self.unrestricted:
            w = self._augment_restricted_w(w)

        full_latent_hard = (not self.unrestricted) and self.tip_structure == "hard"

        if z_ae_mode:
            if full_latent_hard:
                if normalize_output:
                    cp_ae = self.cp_inverse_transform(cp)
                    w_ae = 2 * (w - self.w_min) / (self.free_w_multiplier - self.w_min) - 1
                else:
                    cp_ae = cp
                    w_ae = w
            else:
                if normalize_output:
                    cp_ae = cp_raw
                    w_ae = 2 * (w_raw - self.w_min) / (self.free_w_multiplier - self.w_min) - 1
                else:
                    cp_ae = self.cp_transform(cp_raw)
                    w_ae = w_raw
            z_ae = torch.cat([w_ae, cp_ae], dim=1)
            return z_ae

        if return_z:
            if normalize_output:
                w_out = 2 * (w - self.w_min) / (self.free_w_multiplier - self.w_min) - 1
                cp_out = self.cp_inverse_transform(cp)
                z = torch.cat([w_out, cp_out], dim=1)
            else:
                z = torch.cat([w, cp], dim=1)
            return z

        return cp, w  #return control points and weights

    def train_bae(
        self,
        bezier_train,
        bezier_test,
        device,
        bae_stats=None,
        save_autoencoder=True,
        n_epochs=1000,
        batch_size=32,
        lr_init=0.001,
        reg_fac=0.001,
        use_scheduler=True,
        T_max=10,
        model_save_interval=100,
        stat_interval=10,
        animate_bezier=False,
        bezier_save_name="bezier_ae",
        bae_stats_save_name="bezier_ae_stats",
        use_fourier_features=False,
        loss_config=None,
    ):
        video_dir = os.path.join("results", "videos", bezier_save_name)
        if not os.path.exists(video_dir):
            os.makedirs(video_dir)

        animate_path = os.path.join(video_dir, "bezier")
        bae_save_path = os.path.join("model_data", "model_checkpoints", bezier_save_name)
        bae_stats_save_path = os.path.join("model_data", "model_checkpoints", bae_stats_save_name)

        if bae_stats is not None:
            epoch_start = bae_stats["epoch"]
            cur_loss = bae_stats.get("cur_loss", bae_stats.get("current_loss"))
            test_loss = bae_stats["test_loss"]
            train_loss = bae_stats["train_loss"]
            test_loss_mse = bae_stats["test_loss_mse"]
        else:
            epoch_start = 0
            cur_loss = 999999
            test_loss = np.array([])
            train_loss = np.array([])
            test_loss_mse = np.array([])

        self.change_batch_size(batch_size)
        self.to(device)

        # MSE loss without regularization
        loss_mse = torch.nn.MSELoss()
        train_loader = torch.utils.data.DataLoader(bezier_train, batch_size=batch_size, shuffle=True)
        opt = torch.optim.Adam(self.parameters(), lr=lr_init, amsgrad=True)

        if use_scheduler:
            try:
                lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T_max, verbose=True)
            except TypeError:
                lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T_max)
        else:
            lr_scheduler = None

        self.train()
        #training loop
        for epoch in range(epoch_start, n_epochs + epoch_start + 1):
            for batch in train_loader:  #take a batch of data
                #take the batch and make a fourier feature and x
                #fourier has more form features then x
                if use_fourier_features:
                    x, x_fourier = batch
                    x = x.to(device)
                    x_fourier = x_fourier.to(device)
                else:
                    x = batch
                    x = x.to(device)
                    x_fourier = None

                if x.shape[0] != self.batch_size:
                    self.change_batch_size(x.shape[0])

                opt.zero_grad()

                #forward pass - with the fourier
                if use_fourier_features:
                    y, pv, intvls, cp, w = self.forward(x_fourier)
                else:
                    y, pv, intvls, cp, w = self.forward(x)

                # Calculate the loss
                loss = loss_reg_fn(y, x, cp, w, reg_fac=reg_fac, loss_config=loss_config)

                # Backward pass
                loss.backward()

                # Update the weights
                opt.step()

            if lr_scheduler is not None:
                lr_scheduler.step()

            if epoch % stat_interval == 0:
                train_loss = np.append(train_loss, [loss.item()])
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
                    test_loss = np.append(
                        test_loss,
                        [loss_reg_fn(y0, test_vals, cp0, w0, reg_fac=reg_fac, loss_config=loss_config).item()],
                    )
                    # Simple mse without regularization
                    test_loss_mse = np.append(test_loss_mse, [loss_mse(y0, test_vals).item()])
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
                plt.clf()
                plt.rcParams["figure.figsize"] = [10, 8]
                plt.xlim(-0.5, 1.25)
                plt.ylim(-0.5, 0.5)
                subtitle = (
                    " Epoch: "
                    + str(epoch)
                    + ", Train Loss: "
                    + f"{train_loss[-1]:.2e}"
                    + ", Test Loss: "
                    + f"{test_loss[-1]:.2e}"
                    + ", Test MSE: "
                    + f"{test_loss_mse[-1]:.2e}"
                    + ", LR: "
                    + f"{opt.param_groups[0]['lr']:.2e}"
                )
                plt.title(subtitle, fontsize=12)
                plt.suptitle("Bezier Autoencoder", fontsize=12, fontweight="bold")
                plt.plot(y_plot[0, 0, :], y_plot[0, 1, :], "r.")
                plt.plot(x_plot[0, 0, :], x_plot[0, 1, :], "b.", alpha=0.5)
                plt.legend(["Predicted", "True"], loc="upper right")
                plt.scatter(cp_plot[0, 0, :], cp_plot[0, 1, :], c=w_plot[0, :], cmap="viridis")
                plt.colorbar(label="Weight")
                print(
                    f"AE[{epoch}] train={train_loss[-1]:.2e}, test={test_loss[-1]:.2e}, "
                    f"mse={test_loss_mse[-1]:.2e}, lr={opt.param_groups[0]['lr']:.2e}"
                )
                self.train()
                if animate_bezier:
                    plt.savefig(animate_path + f"/bezier_ae_{epoch:04d}.png")

            if epoch % model_save_interval == 0 and save_autoencoder:
                torch.save(self, bae_save_path)
                print("Saved autoencoder to", bae_save_path)
                cur_loss = test_loss[-1]
                save_model_stats(epoch, cur_loss, test_loss, test_loss_mse, train_loss, bae_stats_save_path)

        if save_autoencoder:
            torch.save(self, bae_save_path)
            print("Saved autoencoder to", bae_save_path)
            cur_loss = test_loss[-1]
            save_model_stats(epoch, cur_loss, test_loss, test_loss_mse, train_loss, bae_stats_save_path)

        return {
            "epoch": int(epoch),
            "cur_loss": float(cur_loss if np.isscalar(cur_loss) else np.asarray(cur_loss).reshape(-1)[0]),
            "test_loss": np.asarray(test_loss, dtype=np.float32),
            "train_loss": np.asarray(train_loss, dtype=np.float32),
            "test_loss_mse": np.asarray(test_loss_mse, dtype=np.float32),
        }


def _sequence_diff_loss(y, x, order=1):
    if order < 1:
        raise ValueError("order must be >= 1")

    y_diff = y
    x_diff = x
    for _ in range(order):
        y_diff = y_diff[:, :, 1:] - y_diff[:, :, :-1]
        x_diff = x_diff[:, :, 1:] - x_diff[:, :, :-1]

    return F.mse_loss(y_diff, x_diff)


def loss_reg_fn(y, x, cp, w, reg_fac=0.001, loss_config=None):
    if loss_config is None:
        loss_config = {}

    point_weight = float(loss_config.get("point_weight", 1.0))
    diff1_weight = float(loss_config.get("diff1_weight", 0.0))
    diff2_weight = float(loss_config.get("diff2_weight", 0.0))
    tip_structure = str(loss_config.get("tip_structure", "soft"))
    tip_x_alignment_weight = float(loss_config.get("tip_x_alignment_weight", 0.0))
    tip_y_symmetry_weight = float(loss_config.get("tip_y_symmetry_weight", 0.0))
    tip_sharpness_weight = float(loss_config.get("tip_sharpness_weight", 0.0))
    tip_weight_boost_weight = float(loss_config.get("tip_weight_boost_weight", 0.0))
    tip_weight_target = float(loss_config.get("tip_weight_target", 1.5))
    tip_weight_targets_hard = loss_config.get("tip_weight_targets_hard")
    middle_weight_boost_weight = float(loss_config.get("middle_weight_boost_weight", 0.0))
    middle_weight_target = float(loss_config.get("middle_weight_target", 2.0))
    middle_weight_x_start = float(loss_config.get("middle_weight_x_start", 0.2))
    middle_weight_x_end = float(loss_config.get("middle_weight_x_end", 0.8))
    tip_point_enforce_weight = float(loss_config.get("tip_point_enforce_weight", 0.0))
    tip_side_point_enforce_weight = float(loss_config.get("tip_side_point_enforce_weight", 0.0))
    tip_weight_symmetry_weight = float(loss_config.get("tip_weight_symmetry_weight", 0.0))
    tip_weight_order_weight = float(loss_config.get("tip_weight_order_weight", 0.0))
    tip_roundness_curvature_weight = float(loss_config.get("tip_roundness_curvature_weight", 0.0))
    tip_roundness_symmetry_weight = float(loss_config.get("tip_roundness_symmetry_weight", 0.0))
    tip_duplicate_point = bool(loss_config.get("tip_duplicate_point", True))
    tip_exit_min_angle_weight = float(loss_config.get("tip_exit_min_angle_weight", 0.0))
    tip_exit_min_angle_deg = float(loss_config.get("tip_exit_min_angle_deg", 25.0))
    tip_curve_curvature_weight = float(loss_config.get("tip_curve_curvature_weight", 0.0))
    tip_curve_curvature_window = int(loss_config.get("tip_curve_curvature_window", 2))
    tip_min_radius_weight = float(loss_config.get("tip_min_radius_weight", 0.0))
    tip_min_radius = float(loss_config.get("tip_min_radius", 0.01))
    tip_local_convexity_weight = float(loss_config.get("tip_local_convexity_weight", 0.0))
    tip_local_convexity_margin = float(loss_config.get("tip_local_convexity_margin", 0.0))
    tip_local_cp_laplacian_weight = float(loss_config.get("tip_local_cp_laplacian_weight", 0.0))
    tip_local_min_spacing_weight = float(loss_config.get("tip_local_min_spacing_weight", 0.0))
    tip_local_min_spacing = float(loss_config.get("tip_local_min_spacing", 0.0))
    tip_local_outlier_weight = float(loss_config.get("tip_local_outlier_weight", 0.0))
    tip_local_outlier_radius = float(loss_config.get("tip_local_outlier_radius", 0.0))
    tip_first_point_symmetry_weight = float(loss_config.get("tip_first_point_symmetry_weight", 0.0))
    tip_first_point_radius_weight = float(loss_config.get("tip_first_point_radius_weight", 0.0))
    tip_first_point_radius_target = float(loss_config.get("tip_first_point_radius_target", 0.0))
    tip_first_point_tangent_weight = float(loss_config.get("tip_first_point_tangent_weight", 0.0))

    point_loss = F.mse_loss(y, x)
    diff1_loss = _sequence_diff_loss(y, x, order=1) if diff1_weight > 0.0 else torch.zeros((), device=y.device)
    diff2_loss = _sequence_diff_loss(y, x, order=2) if diff2_weight > 0.0 else torch.zeros((), device=y.device)
    mean_reg = torch.norm(cp[:, :, 1:] - cp[:, :, :-1], dim=1).mean()

    if tip_structure == "hard":
        if tip_duplicate_point:
            tip_left_idx = cp.shape[2] // 2 - 1
            tip_right_idx = cp.shape[2] // 2
            tip_x = 0.5 * (cp[:, 0, tip_left_idx] + cp[:, 0, tip_right_idx])
            tip_y = 0.5 * (cp[:, 1, tip_left_idx] + cp[:, 1, tip_right_idx])
        else:
            tip_left_idx = cp.shape[2] // 2 - 1
            tip_right_idx = tip_left_idx
            tip_x = cp[:, 0, tip_left_idx]
            tip_y = cp[:, 1, tip_left_idx]
        tip_upper_idx = tip_left_idx - 1
        tip_lower_idx = tip_right_idx + 1
        tip_zone_weight_idxs = [tip_upper_idx, tip_lower_idx]
    else:
        tip_idx = cp.shape[2] // 2 - 1
        tip_upper_idx = tip_idx - 1
        tip_lower_idx = tip_idx + 1
        tip_x = cp[:, 0, tip_idx]
        tip_y = cp[:, 1, tip_idx]
        tip_zone_weight_idxs = [tip_upper_idx, tip_lower_idx]

    tip_upper_x = cp[:, 0, tip_upper_idx]
    tip_lower_x = cp[:, 0, tip_lower_idx]
    tip_upper_y = cp[:, 1, tip_upper_idx]
    tip_lower_y = cp[:, 1, tip_lower_idx]

    tip_x_alignment_loss = F.mse_loss(tip_upper_x, tip_lower_x) if tip_x_alignment_weight > 0.0 else torch.zeros((), device=y.device)
    tip_y_symmetry_loss = (
        F.mse_loss(tip_upper_y - tip_y, -(tip_lower_y - tip_y)) if tip_y_symmetry_weight > 0.0 else torch.zeros((), device=y.device)
    )
    tip_sharpness_loss = (
        ((tip_upper_x - tip_x).pow(2) + (tip_lower_x - tip_x).pow(2)).mean() if tip_sharpness_weight > 0.0 else torch.zeros((), device=y.device)
    )
    tip_first_upper_dx = tip_upper_x - tip_x
    tip_first_lower_dx = tip_lower_x - tip_x
    tip_first_upper_dy = tip_upper_y - tip_y
    tip_first_lower_dy = tip_lower_y - tip_y
    if tip_first_point_symmetry_weight > 0.0:
        tip_first_point_symmetry_loss = 0.5 * (
            F.mse_loss(tip_first_upper_dx, tip_first_lower_dx)
            + F.mse_loss(tip_first_upper_dy, -tip_first_lower_dy)
        )
    else:
        tip_first_point_symmetry_loss = torch.zeros((), device=y.device)

    if tip_first_point_radius_weight > 0.0:
        target_r = torch.tensor(tip_first_point_radius_target, device=y.device, dtype=y.dtype)
        upper_r = torch.sqrt(tip_first_upper_dx.pow(2) + tip_first_upper_dy.pow(2) + 1e-12)
        lower_r = torch.sqrt(tip_first_lower_dx.pow(2) + tip_first_lower_dy.pow(2) + 1e-12)
        tip_first_point_radius_loss = 0.5 * (
            F.mse_loss(upper_r, torch.full_like(upper_r, target_r))
            + F.mse_loss(lower_r, torch.full_like(lower_r, target_r))
        )
    else:
        tip_first_point_radius_loss = torch.zeros((), device=y.device)

    if tip_first_point_tangent_weight > 0.0 and tip_upper_idx - 1 >= 0 and tip_lower_idx + 1 < cp.shape[2]:
        upper2 = cp[:, :, tip_upper_idx - 1]
        lower2 = cp[:, :, tip_lower_idx + 1]
        upper_first = cp[:, :, tip_upper_idx]
        lower_first = cp[:, :, tip_lower_idx]
        upper_edge_1 = upper_first - torch.stack((tip_x, tip_y), dim=1)
        upper_edge_2 = upper2 - upper_first
        lower_edge_1 = lower2 - lower_first
        lower_edge_2 = lower_first - torch.stack((tip_x, tip_y), dim=1)
        upper_turn = upper_edge_1[:, 0] * upper_edge_2[:, 1] - upper_edge_1[:, 1] * upper_edge_2[:, 0]
        lower_turn = lower_edge_1[:, 0] * lower_edge_2[:, 1] - lower_edge_1[:, 1] * lower_edge_2[:, 0]
        tip_first_point_tangent_loss = 0.5 * (upper_turn.pow(2).mean() + lower_turn.pow(2).mean())
    else:
        tip_first_point_tangent_loss = torch.zeros((), device=y.device)
    if tip_point_enforce_weight > 0.0:
        x_tip_idx = torch.argmin(x[:, 0, :], dim=1)
        x_tip = x[torch.arange(x.shape[0], device=x.device), :, x_tip_idx]
        tip_dist = ((y.transpose(1, 2) - x_tip.unsqueeze(1)) ** 2).sum(dim=2)
        y_tip_idx = torch.argmin(tip_dist, dim=1)
        y_tip = y[torch.arange(y.shape[0], device=y.device), :, y_tip_idx]
        tip_point_enforce_loss = F.mse_loss(y_tip, x_tip)
    else:
        tip_point_enforce_loss = torch.zeros((), device=y.device)

    if tip_structure == "hard" and tip_side_point_enforce_weight > 0.0:
        x_tip_idx = torch.argmin(x[:, 0, :], dim=1)
        upper_true_idx = torch.clamp(x_tip_idx - 3, min=0)
        lower_true_idx = torch.clamp(x_tip_idx + 3, max=x.shape[2] - 1)
        x_upper = x[torch.arange(x.shape[0], device=x.device), :, upper_true_idx]
        x_lower = x[torch.arange(x.shape[0], device=x.device), :, lower_true_idx]

        upper_dist = ((y.transpose(1, 2) - x_upper.unsqueeze(1)) ** 2).sum(dim=2)
        lower_dist = ((y.transpose(1, 2) - x_lower.unsqueeze(1)) ** 2).sum(dim=2)
        y_upper_idx = torch.argmin(upper_dist, dim=1)
        y_lower_idx = torch.argmin(lower_dist, dim=1)
        y_upper = y[torch.arange(y.shape[0], device=y.device), :, y_upper_idx]
        y_lower = y[torch.arange(y.shape[0], device=y.device), :, y_lower_idx]
        tip_side_point_enforce_loss = 0.5 * (F.mse_loss(y_upper, x_upper) + F.mse_loss(y_lower, x_lower))
    else:
        tip_side_point_enforce_loss = torch.zeros((), device=y.device)
    if tip_weight_boost_weight > 0.0:
        tip_zone_w = torch.cat([w[:, :, idx : idx + 1] for idx in tip_zone_weight_idxs], dim=2)
        if tip_structure == "hard":
            if tip_weight_targets_hard is None:
                tip_weight_targets_hard = [2.0, 2.0]
            target = torch.tensor(tip_weight_targets_hard, device=w.device, dtype=w.dtype).view(1, 1, -1).expand_as(tip_zone_w)
            tip_weight_boost_loss = F.mse_loss(tip_zone_w, target)
        else:
            tip_weight_boost_loss = F.mse_loss(tip_zone_w, torch.full_like(tip_zone_w, tip_weight_target))
    else:
        tip_weight_boost_loss = torch.zeros((), device=y.device)
        tip_zone_w = None

    if tip_structure == "hard" and tip_zone_w is not None:
        if tip_weight_symmetry_weight > 0.0:
            tip_weight_symmetry_loss = F.mse_loss(tip_zone_w[:, :, 0:1], tip_zone_w[:, :, 1:2])
        else:
            tip_weight_symmetry_loss = torch.zeros((), device=y.device)

        tip_weight_order_loss = torch.zeros((), device=y.device)
    else:
        tip_weight_symmetry_loss = torch.zeros((), device=y.device)
        tip_weight_order_loss = torch.zeros((), device=y.device)

    if tip_structure == "hard" and (tip_roundness_curvature_weight > 0.0 or tip_roundness_symmetry_weight > 0.0):
        tip_point = 0.5 * (cp[:, :, tip_left_idx] + cp[:, :, tip_right_idx])
        upper_vec = cp[:, :, tip_upper_idx] - tip_point
        lower_vec = cp[:, :, tip_lower_idx] - tip_point
        upper_len = torch.norm(upper_vec, dim=1)
        lower_len = torch.norm(lower_vec, dim=1)
        bridge_vec = cp[:, :, tip_lower_idx] - cp[:, :, tip_upper_idx]
        bridge_len = torch.norm(bridge_vec, dim=1)

        twice_area = torch.abs(
            upper_vec[:, 0] * lower_vec[:, 1]
            - upper_vec[:, 1] * lower_vec[:, 0]
        )
        discrete_curvature = (2.0 * twice_area) / torch.clamp(upper_len * lower_len * bridge_len, min=1e-8)
        tip_roundness_curvature_loss = discrete_curvature.pow(2).mean()

        tip_roundness_symmetry_loss = (
            F.mse_loss(upper_vec[:, 0], lower_vec[:, 0])
            + F.mse_loss(upper_vec[:, 1], -lower_vec[:, 1])
            + F.mse_loss(upper_len, lower_len)
        ) / 3.0
    else:
        tip_roundness_curvature_loss = torch.zeros((), device=y.device)
        tip_roundness_symmetry_loss = torch.zeros((), device=y.device)

    if tip_structure == "hard" and tip_exit_min_angle_weight > 0.0:
        if "tip_point" not in locals():
            tip_point = 0.5 * (cp[:, :, tip_left_idx] + cp[:, :, tip_right_idx])
            upper_vec = cp[:, :, tip_upper_idx] - tip_point
            lower_vec = cp[:, :, tip_lower_idx] - tip_point
        upper_dx = torch.clamp(upper_vec[:, 0], min=1e-8)
        upper_dy = torch.clamp(upper_vec[:, 1], min=0.0)
        lower_dx = torch.clamp(lower_vec[:, 0], min=1e-8)
        lower_dy = torch.clamp(-lower_vec[:, 1], min=0.0)
        upper_angle = torch.atan2(upper_dy, upper_dx)
        lower_angle = torch.atan2(lower_dy, lower_dx)
        min_angle = torch.tensor(
            np.deg2rad(tip_exit_min_angle_deg),
            device=y.device,
            dtype=y.dtype,
        )
        tip_exit_min_angle_loss = 0.5 * (
            torch.relu(min_angle - upper_angle).pow(2).mean()
            + torch.relu(min_angle - lower_angle).pow(2).mean()
        )
    else:
        tip_exit_min_angle_loss = torch.zeros((), device=y.device)

    if tip_curve_curvature_weight > 0.0 and y.shape[2] >= 3:
        x_tip_idx_curve = torch.argmin(x[:, 0, :], dim=1)
        d2_curve = y[:, :, 2:] - 2.0 * y[:, :, 1:-1] + y[:, :, :-2]
        d2_center_idx = torch.clamp(x_tip_idx_curve - 1, min=0, max=d2_curve.shape[2] - 1)
        offsets = torch.arange(
            -tip_curve_curvature_window,
            tip_curve_curvature_window + 1,
            device=y.device,
            dtype=d2_center_idx.dtype,
        ).view(1, -1)
        gather_idx = torch.clamp(
            d2_center_idx.unsqueeze(1) + offsets,
            min=0,
            max=d2_curve.shape[2] - 1,
        )
        gather_idx = gather_idx.unsqueeze(1).expand(-1, d2_curve.shape[1], -1)
        d2_tip = torch.gather(d2_curve, 2, gather_idx)
        tip_curve_curvature_loss = d2_tip.pow(2).mean()
    else:
        tip_curve_curvature_loss = torch.zeros((), device=y.device)

    if tip_structure == "hard" and tip_min_radius_weight > 0.0:
        if "tip_point" not in locals():
            tip_point = 0.5 * (cp[:, :, tip_left_idx] + cp[:, :, tip_right_idx])
        upper_radius = torch.norm(cp[:, :, tip_upper_idx] - tip_point, dim=1)
        lower_radius = torch.norm(cp[:, :, tip_lower_idx] - tip_point, dim=1)
        min_radius_t = torch.tensor(tip_min_radius, device=y.device, dtype=y.dtype)
        tip_min_radius_loss = (
            torch.relu(min_radius_t - upper_radius).pow(2).mean()
            + torch.relu(min_radius_t - lower_radius).pow(2).mean()
        ) * 0.5
    else:
        tip_min_radius_loss = torch.zeros((), device=y.device)

    if (
        tip_structure == "hard"
        and (tip_local_convexity_weight > 0.0 or tip_local_cp_laplacian_weight > 0.0 or tip_local_min_spacing_weight > 0.0)
        and tip_upper_idx - 1 >= 0
        and tip_lower_idx + 1 < cp.shape[2]
    ):
        if "tip_point" not in locals():
            tip_point = 0.5 * (cp[:, :, tip_left_idx] + cp[:, :, tip_right_idx])
        upper2_idx = tip_upper_idx - 1
        lower2_idx = tip_lower_idx + 1
        local_cp = torch.stack(
            (
                cp[:, :, upper2_idx],
                cp[:, :, tip_upper_idx],
                tip_point,
                cp[:, :, tip_lower_idx],
                cp[:, :, lower2_idx],
            ),
            dim=1,
        )

        local_edges = local_cp[:, 1:, :] - local_cp[:, :-1, :]
        local_turns = (
            local_edges[:, :-1, 0] * local_edges[:, 1:, 1]
            - local_edges[:, :-1, 1] * local_edges[:, 1:, 0]
        )

        sign_consistency = (
            torch.relu(-(local_turns[:, 0] * local_turns[:, 1]))
            + torch.relu(-(local_turns[:, 1] * local_turns[:, 2]))
            + torch.relu(-(local_turns[:, 0] * local_turns[:, 2]))
        ) / 3.0
        if tip_local_convexity_margin > 0.0:
            margin_t = torch.tensor(tip_local_convexity_margin, device=y.device, dtype=y.dtype)
            magnitude_term = torch.relu(margin_t - torch.abs(local_turns)).pow(2).mean(dim=1)
        else:
            magnitude_term = torch.zeros_like(sign_consistency)
        tip_local_convexity_loss = (sign_consistency + magnitude_term).mean()

        local_d2 = local_cp[:, 2:, :] - 2.0 * local_cp[:, 1:-1, :] + local_cp[:, :-2, :]
        tip_local_cp_laplacian_loss = local_d2.pow(2).mean()
        local_d2_norm = torch.norm(local_d2, dim=2)
        outlier_radius_t = torch.tensor(tip_local_outlier_radius, device=y.device, dtype=y.dtype)
        tip_local_outlier_loss = torch.relu(local_d2_norm - outlier_radius_t).pow(2).mean()

        local_seg_lengths = torch.norm(local_edges, dim=2)
        min_spacing_t = torch.tensor(tip_local_min_spacing, device=y.device, dtype=y.dtype)
        tip_local_min_spacing_loss = torch.relu(min_spacing_t - local_seg_lengths).pow(2).mean()
    else:
        tip_local_convexity_loss = torch.zeros((), device=y.device)
        tip_local_cp_laplacian_loss = torch.zeros((), device=y.device)
        tip_local_min_spacing_loss = torch.zeros((), device=y.device)
        tip_local_outlier_loss = torch.zeros((), device=y.device)

    if middle_weight_boost_weight > 0.0:
        cp_x = cp[:, 0, :]
        cp_x_min = cp_x.min(dim=1, keepdim=True).values
        cp_x_max = cp_x.max(dim=1, keepdim=True).values
        cp_x_norm = (cp_x - cp_x_min) / torch.clamp(cp_x_max - cp_x_min, min=1e-8)
        middle_mask = (cp_x_norm >= middle_weight_x_start) & (cp_x_norm <= middle_weight_x_end)
        if middle_mask.any():
            middle_target = torch.full_like(w, middle_weight_target)
            middle_weight_boost_loss = ((w - middle_target) ** 2 * middle_mask.unsqueeze(1).to(w.dtype)).sum() / torch.clamp(
                middle_mask.sum(), min=1
            ).to(w.dtype)
        else:
            middle_weight_boost_loss = torch.zeros((), device=y.device)
    else:
        middle_weight_boost_loss = torch.zeros((), device=y.device)

    return (
        point_weight * point_loss
        + diff1_weight * diff1_loss
        + diff2_weight * diff2_loss
        + reg_fac * mean_reg
        + tip_x_alignment_weight * tip_x_alignment_loss
        + tip_y_symmetry_weight * tip_y_symmetry_loss
        + tip_sharpness_weight * tip_sharpness_loss
        + tip_first_point_symmetry_weight * tip_first_point_symmetry_loss
        + tip_first_point_radius_weight * tip_first_point_radius_loss
        + tip_first_point_tangent_weight * tip_first_point_tangent_loss
        + tip_point_enforce_weight * tip_point_enforce_loss
        + tip_side_point_enforce_weight * tip_side_point_enforce_loss
        + tip_weight_boost_weight * tip_weight_boost_loss
        + tip_weight_symmetry_weight * tip_weight_symmetry_loss
        + tip_weight_order_weight * tip_weight_order_loss
        + tip_roundness_curvature_weight * tip_roundness_curvature_loss
        + tip_roundness_symmetry_weight * tip_roundness_symmetry_loss
        + tip_exit_min_angle_weight * tip_exit_min_angle_loss
        + tip_curve_curvature_weight * tip_curve_curvature_loss
        + tip_min_radius_weight * tip_min_radius_loss
        + tip_local_convexity_weight * tip_local_convexity_loss
        + tip_local_cp_laplacian_weight * tip_local_cp_laplacian_loss
        + tip_local_min_spacing_weight * tip_local_min_spacing_loss
        + tip_local_outlier_weight * tip_local_outlier_loss
        + middle_weight_boost_weight * middle_weight_boost_loss
    )


def save_model_stats(epoch, cur_loss, test_loss, test_loss_mse, train_loss, stats_save_path):
    torch.save(
        {
            "epoch": epoch,
            "cur_loss": cur_loss,
            "test_loss": test_loss,
            "train_loss": train_loss,
            "test_loss_mse": test_loss_mse,
        },
        stats_save_path,
    )
