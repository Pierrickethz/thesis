import importlib.util
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

_plot_file = Path(__file__).resolve().parents[1] / "plotting.py"
_plot_spec = importlib.util.spec_from_file_location("model_a_plotting_file", _plot_file)
_plot_mod = importlib.util.module_from_spec(_plot_spec)
assert _plot_spec.loader is not None
_plot_spec.loader.exec_module(_plot_mod)
sample_plot_image = _plot_mod.sample_plot_image


def denormalize_array(x, mean_std):
    mean, std = mean_std
    return x * np.asarray(std, dtype=np.float32) + np.asarray(mean, dtype=np.float32)


def denormalize_tensor(x, mean_std):
    mean, std = mean_std
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=x.device)
    std_t = torch.as_tensor(std, dtype=torch.float32, device=x.device)
    return x * std_t + mean_t


class DDM:

    def __init__(
        self,
        unet: nn.Module,
        sampler,
        bae_model: nn.Module,
        params_mean_std=None,
        aoas_mean_std=None,
        name: str | None = None,
        weights: tuple = (1, 1),
        apply_reg: bool = False,
        reg_factor: float = 1e-3,
        reg_exp: float = 2,
        punish_tail_crossing: bool = False,
        geom_reg_weight: float = 0.0,
        lower_surface_weight: float = 1.0,
        leading_edge_weight: float = 0.0,
        leading_edge_frac: float = 0.08,
        trailing_edge_tangent_weight: float = 0.0,
        trailing_edge_tangent_points: int = 4,
        loss_type: str = "mse",
        huber_delta: float = 1.0,
        opt_lr: float = 1e-3,
        opt_betas: tuple = (0.5, 0.99),
        opt_eps: float = 1e-8,
        lr_scheduler: str = "None",
        ReduceLROnPlateau_mode: str = "min",
        ReduceLROnPlateau_factor: float = 0.1,
        ReduceLROnPlateau_patience: int = 10,
        checkpoint: str | None = None,
        train_mode: bool = True,
    ):
        self.unet = unet
        self.sampler = sampler
        self.bae_model = bae_model
        self.bae_model.eval()
        self.name = name

        self.weights = weights
        self.apply_reg = apply_reg
        self.reg_factor = reg_factor
        self.reg_exp = reg_exp
        self.punish_tail_crossing = punish_tail_crossing
        self.geom_reg_weight = geom_reg_weight
        self.lower_surface_weight = lower_surface_weight
        self.leading_edge_weight = leading_edge_weight
        self.leading_edge_frac = leading_edge_frac
        self.trailing_edge_tangent_weight = trailing_edge_tangent_weight
        self.trailing_edge_tangent_points = trailing_edge_tangent_points
        self.loss_type = loss_type
        self.huber_delta = huber_delta
        self.elapsed_time = 0.0

        self.stats = self._init_stats()
        self.params_mean_std = None
        self.aoas_mean_std = None

        self.opt = torch.optim.Adam(self.unet.parameters(), lr=opt_lr, betas=opt_betas, eps=opt_eps)
        self.lr_scheduler = lr_scheduler
        self.scheduler = self._build_scheduler(
            scheduler_name=lr_scheduler,
            ReduceLROnPlateau_mode=ReduceLROnPlateau_mode,
            ReduceLROnPlateau_factor=ReduceLROnPlateau_factor,
            ReduceLROnPlateau_patience=ReduceLROnPlateau_patience,
        )

        if checkpoint:
            self.load(checkpoint, train_mode)

        if self.params_mean_std is None:
            self._setup_stats(params_mean_std, aoas_mean_std)

    def _init_stats(self):
        return {
            "epoch": 0,
            "current_loss": 0,
            "test_loss": np.array([]),
            "train_loss": np.array([]),
            "test_loss_x": np.array([]),
            "test_loss_AoA": np.array([]),
            "test_loss_mean_reg": np.array([]),
            "test_loss_epoch": np.array([]),
            "train_loss_epoch": np.array([]),
        }

    def _build_scheduler(self, scheduler_name: str, **kwargs):
        if scheduler_name == "None":
            return None

        if scheduler_name == "ReduceLROnPlateau":
            try:
                return torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.opt,
                    mode=kwargs["ReduceLROnPlateau_mode"],
                    factor=kwargs["ReduceLROnPlateau_factor"],
                    patience=kwargs["ReduceLROnPlateau_patience"],
                    verbose=True,
                )
            except TypeError:
                return torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.opt,
                    mode=kwargs["ReduceLROnPlateau_mode"],
                    factor=kwargs["ReduceLROnPlateau_factor"],
                    patience=kwargs["ReduceLROnPlateau_patience"],
                )

        raise ValueError("Invalid learning rate scheduler")

    def _setup_stats(self, params_mean_std, aoas_mean_std):
        if params_mean_std is None:
            params_mean_std = (0, 1)
            print("Warning: Using the default (0,1) mean and std for the parameters. Make sure this is what you want.")
        if aoas_mean_std is None:
            aoas_mean_std = (0, 1)
            print("Warning: Using the default (0,1) mean and std for the AoA. Make sure this is what you want.")
        self.params_mean_std = params_mean_std
        self.aoas_mean_std = aoas_mean_std

    #returns huber or mse loss. 
    def _base_loss(self, pred, target):
        if self.loss_type == "huber":
            return F.huber_loss(pred, target, delta=self.huber_delta)
        return F.mse_loss(pred, target)

    def _decode_latent(self, latent, target_latent=None):
        old_auto_batch = getattr(self.bae_model, "auto_batch", False)
        try:
            self.bae_model.change_auto_batch(True)
        except Exception:
            pass

        try:
            decoded = self.bae_model.decode_z(
                latent,
                z_ae_mode=True,
                denormalize_output=True,
                normalized_data=False,
            )[0]
            target_decoded = None
            if target_latent is not None:
                target_decoded = self.bae_model.decode_z(
                    target_latent,
                    z_ae_mode=True,
                    denormalize_output=True,
                    normalized_data=False,
                )[0]
        finally:
            try:
                self.bae_model.change_auto_batch(old_auto_batch)
            except Exception:
                pass

        return decoded, target_decoded

    def _compute_reg_term(self, x_noisy, x_noise_pred, t, x_target):
        need_decode = (
            self.apply_reg
            or self.punish_tail_crossing
            or self.geom_reg_weight > 0
            or self.leading_edge_weight > 0
            or self.trailing_edge_tangent_weight > 0
        )
        if not need_decode:
            return torch.tensor(0.0, device=x_noisy.device)

        x_denoised = self.sampler.schedule_x.diffusion_step_sample(x_noise_pred, x_noisy, t, x_noisy.device)
        target_for_geom = x_target if (self.geom_reg_weight > 0 or self.leading_edge_weight > 0) else None
        x_decoded, target_decoded = self._decode_latent(x_denoised, target_for_geom)

        reg_term = torch.tensor(0.0, device=x_noisy.device)

        if self.apply_reg:
            reg_term = (
                torch.norm((x_decoded[:, 1:, 1:] - x_decoded[:, 1:, :-1]), dim=1)
                * torch.exp(-self.reg_exp * (t.unsqueeze(-1) / self.sampler.T))
            ).mean()

        if self.geom_reg_weight > 0 and target_decoded is not None:
            target_y = target_decoded[:, 1, :]
            y_mid = 0.5 * (
                target_y.max(dim=1, keepdim=True).values
                + target_y.min(dim=1, keepdim=True).values
            )
            point_weights = torch.where(
                target_y <= y_mid,
                torch.full_like(target_y, self.lower_surface_weight),
                torch.ones_like(target_y),
            ).unsqueeze(1)
            # Geometry supervision is only meaningful once the latent is fairly denoised.
            # Applying it at large timesteps can explode because decoded intermediate latents
            # are far outside the AE manifold.
            geom_mask = (t < 0.15 * self.sampler.T).float().view(-1, 1, 1)
            geom_diff = F.huber_loss(x_decoded, target_decoded, delta=0.05, reduction="none")
            geom_per_sample = (geom_diff * point_weights * geom_mask).mean(dim=(1, 2))
            geom_active = torch.clamp(geom_mask.mean(dim=(1, 2)), min=0.0, max=1.0)
            geom_denom = torch.clamp(geom_active.sum(), min=1.0)
            geom_term = (geom_per_sample.sum() / geom_denom)
            reg_term = reg_term + self.geom_reg_weight * geom_term

        if self.leading_edge_weight > 0 and target_decoded is not None:
            target_x = target_decoded[:, 0, :]
            pred_x = x_decoded[:, 0, :]
            chord_min = target_x.min(dim=1, keepdim=True).values
            chord_max = target_x.max(dim=1, keepdim=True).values
            chord = torch.clamp(chord_max - chord_min, min=1e-6)
            le_cutoff = chord_min + self.leading_edge_frac * chord
            le_mask = (target_x <= le_cutoff).float().unsqueeze(1)

            # Only enforce local tip geometry late in the reverse process.
            time_mask = (t < 0.10 * self.sampler.T).float().view(-1, 1, 1)
            active_mask = le_mask * time_mask
            active_count = torch.clamp(active_mask.sum(dim=(1, 2)), min=1.0)

            xy_diff = F.huber_loss(x_decoded, target_decoded, delta=0.02, reduction="none")
            x_focus = torch.where(
                target_decoded[:, 0:1, :] <= le_cutoff.unsqueeze(1),
                torch.full_like(target_decoded[:, 0:1, :], 2.0),
                torch.ones_like(target_decoded[:, 0:1, :]),
            )
            le_weight_map = torch.cat([x_focus, torch.ones_like(x_focus)], dim=1)
            le_loss_per_sample = ((xy_diff * le_weight_map * active_mask).sum(dim=(1, 2)) / active_count)
            le_active = (active_mask.sum(dim=(1, 2)) > 0).float()
            le_denom = torch.clamp(le_active.sum(), min=1.0)
            le_term = le_loss_per_sample.sum() / le_denom
            reg_term = reg_term + self.leading_edge_weight * le_term

        if self.trailing_edge_tangent_weight > 0:
            n_pts = int(max(2, min(self.trailing_edge_tangent_points, max(2, x_decoded.shape[2] // 16))))
            te_mid = 0.5 * (x_decoded[:, :, 0] + x_decoded[:, :, -1])
            upper_anchor = x_decoded[:, :, 1 : n_pts + 1].mean(dim=2)
            lower_anchor = x_decoded[:, :, -(n_pts + 1) : -1].mean(dim=2)

            # Tangents from both sides oriented toward the common trailing-edge midpoint.
            upper_vec = te_mid - upper_anchor
            lower_vec = te_mid - lower_anchor
            upper_norm = torch.clamp(torch.linalg.vector_norm(upper_vec, dim=1, keepdim=True), min=1e-6)
            lower_norm = torch.clamp(torch.linalg.vector_norm(lower_vec, dim=1, keepdim=True), min=1e-6)
            upper_dir = upper_vec / upper_norm
            lower_dir = lower_vec / lower_norm
            te_cos = torch.sum(upper_dir * lower_dir, dim=1).clamp(-1.0, 1.0)

            # Only enforce this near the end of reverse diffusion where geometry is meaningful.
            te_active = (t < 0.10 * self.sampler.T).float()
            te_loss_per_sample = (1.0 - te_cos) * te_active
            te_denom = torch.clamp(te_active.sum(), min=1.0)
            te_tangent_term = te_loss_per_sample.sum() / te_denom
            reg_term = reg_term + self.trailing_edge_tangent_weight * te_tangent_term

        if self.punish_tail_crossing:
            lead_slice = int(x_decoded.shape[2] / 8)
            y_diff = x_decoded[:, 1, 1:lead_slice] - torch.flip(x_decoded, [2])[:, 1, 1:lead_slice]
            tail_term = torch.where(y_diff < 0, torch.pow(y_diff, 2), torch.zeros_like(y_diff)).mean(axis=1)
            tail_term = torch.where(t < 0.25 * self.sampler.T, tail_term, torch.zeros_like(tail_term)).mean()
            reg_term = reg_term + tail_term

        return reg_term

    def _step_epoch_scheduler(self):
        if self.scheduler is not None and self.lr_scheduler != "ReduceLROnPlateau":
            self.scheduler.step()

    def _step_plateau_scheduler(self, metric):
        if self.scheduler is not None and self.lr_scheduler == "ReduceLROnPlateau":
            self.scheduler.step(metric)

    def _plot_samples(self, epoch, dataloader_test, save_plots, plot_intvl, save_dir_plots, device, **kwargs):
        if epoch % plot_intvl != 0:
            return

        self.unet.eval()
        try:
            idx = kwargs.get("idx")
            if idx is None:
                plot_seed = kwargs.get("plot_seed", 0)
                np.random.seed(plot_seed)
                idx = np.random.randint(0, len(dataloader_test))

            plot_images = kwargs.get("plot_images", 3)
            modeled = kwargs.get("modeled", False)
            batch = next(iter(dataloader_test))
            save_path_plots = os.path.join(save_dir_plots, f"epoch_{epoch}")

            with torch.no_grad():
                cond = batch[2][idx].unsqueeze(0).to(device).float()
                x_init = batch[3][idx].unsqueeze(0).to(device)
                cond_raw = denormalize_array(cond.cpu().numpy(), self.params_mean_std)
                print(
                    f"Parameters: Mach = {cond_raw[0,0]:.2f}, Re = {cond_raw[0,1]:.2f}, "
                    f"Cl = {cond_raw[0,2]:.2f}, Area = {cond_raw[0,3]:.2f}"
                )
                sample_plot_image(
                    self.unet,
                    epoch,
                    self.sampler.sample_timestep,
                    self.bae_model,
                    num_images=plot_images,
                    T=self.sampler.T,
                    dims=(1, x_init.shape[1], x_init.shape[2]),
                    save=save_plots,
                    save_path=save_path_plots,
                    c=cond,
                    device=device,
                    alpha_mean_std=self.aoas_mean_std,
                    airfoil_init=x_init,
                    xlim_dec=[-0.005, 1.005],
                    ylim_dec=[-0.125, 0.125],
                    modeled=modeled,
                )
        finally:
            self.unet.train()

    def save(self, save_dir, **kwargs):
        torch.save(
            {
                "unet": self.unet,
                "sampler": self.sampler,
                "bae_model": self.bae_model,
                "optimizer": self.opt.state_dict(),
                "stats": self.stats,
                "scheduler": None if self.scheduler is None else self.scheduler.state_dict(),
                "params_mean_std": self.params_mean_std,
                "aoas_mean_std": self.aoas_mean_std,
            },
            os.path.join(save_dir, self.name + ".pth"),
        )

    def load(self, checkpoint, train_mode):
        ckp = torch.load(checkpoint)
        print(ckp.keys())
        self.unet = ckp["unet"]
        if train_mode:
            self.unet.train()
        else:
            self.unet.eval()

        self.opt.load_state_dict(ckp["optimizer"])
        if self.scheduler is not None and ckp.get("scheduler") is not None:
            self.scheduler.load_state_dict(ckp["scheduler"])

        self.stats = ckp["stats"]
        try:
            self.params_mean_std = ckp["params_mean_std"]
            self.aoas_mean_std = ckp["aoas_mean_std"]
        except Exception:
            print("Warning: Could not load the mean and std values from the checkpoint. Make sure to set them manually.")
        print(f"Loaded model from {checkpoint}")

    #-----------------------training of the ddm model---------------------------------------------------------------------------------------------
    def train(self,dataset_train,dataset_test,device,epochs,save,save_intvl,save_dir,save_plots,plot_intvl,stats_intvl,batch_train="full",batch_test="full",**kwargs,):
        if isinstance(save_dir, list):
            save_dir = os.path.join(*save_dir)

        save_dir_plots = os.path.join(save_dir, self.name + "_plots")
        if save_plots and not os.path.exists(save_dir_plots):
            os.makedirs(save_dir_plots)

        batch_size_train = len(dataset_train) if batch_train == "full" else batch_train
        batch_size_test = len(dataset_test) if batch_test == "full" else batch_test

        train_loader = DataLoader(dataset_train, batch_size=batch_size_train, shuffle=True)
        test_loader = DataLoader(dataset_test, batch_size=batch_size_test, shuffle=False)

        #for each epoches
        for epoch in range(self.stats["epoch"], epochs):
            last_t_mean = 0.0

            #take a training batch
            for batch in train_loader:
                start_time = time.time()
                x_target, alpha_target, cond, x_init = batch
                x_target = x_target.to(device)
                alpha_target = alpha_target.to(device)
                cond = cond.to(device).float()
                x_init = x_init.to(device)
                batch_size = x_target.shape[0]

                # add noise
                t = torch.randint(0, self.sampler.T, (batch_size,), device=device).long()
                last_t_mean = float(t.detach().float().mean().cpu().item())
                x_noisy, x_noise = self.sampler.schedule_x.forward_diffusion_sample(x_target, t, device)
                alpha_noisy, alpha_noise = self.sampler.schedule_AoA.forward_diffusion_sample(alpha_target, t, device)

                # predict noise
                x_noise_pred, alpha_noise_pred = self.unet(x_noisy,alpha_noisy,cond,x_init,t,)

                # compute loss
                loss_x = self._base_loss(x_noise_pred, x_noise)
                loss_aoa = self._base_loss(alpha_noise_pred, alpha_noise)
                reg_core = self._compute_reg_term(x_noisy, x_noise_pred, t, x_target)
                reg_loss = self.reg_factor * reg_core
                total_loss = self.weights[0] * loss_x + self.weights[1] * loss_aoa + reg_loss

                self.opt.zero_grad()
                total_loss.backward()
                self.opt.step()

                self.elapsed_time += time.time() - start_time
                self.stats["current_loss"] = total_loss.item()

            self.stats["train_loss"] = np.append(self.stats["train_loss"], self.stats["current_loss"])
            self.stats["train_loss_epoch"] = np.append(self.stats["train_loss_epoch"], epoch)
            self.stats["epoch"] = epoch
            self._step_epoch_scheduler()

            if epoch % stats_intvl == 0:
                self.unet.eval()
                current_lr = self.opt.param_groups[0]["lr"]
                print(
                    f"DDM[{epoch}] train={self.stats['current_loss']:.6f} | "
                    f"dt={self.elapsed_time:.2f}s | t_mean={last_t_mean:.2f} | lr={current_lr:.2e}"
                )

                with torch.no_grad():
                    val_batch = next(iter(test_loader))
                    x_target, alpha_target, cond, x_init = val_batch
                    x_target = x_target.to(device)
                    alpha_target = alpha_target.to(device)
                    cond = cond.to(device).float()
                    x_init = x_init.to(device)
                    batch_size = x_target.shape[0]

                    # add noise
                    t = torch.randint(0, self.sampler.T, (batch_size,), device=device).long()
                    val_t_mean = float(t.detach().float().mean().cpu().item())
                    x_noisy, x_noise = self.sampler.schedule_x.forward_diffusion_sample(x_target, t, device)
                    alpha_noisy, alpha_noise = self.sampler.schedule_AoA.forward_diffusion_sample(alpha_target, t, device)

                    # predict noise
                    x_noise_pred, alpha_noise_pred = self.unet(
                        x_noisy,
                        alpha_noisy,
                        cond,
                        x_init,
                        t,
                    )

                    # compute loss
                    loss_x = self._base_loss(x_noise_pred, x_noise)
                    loss_aoa = self._base_loss(alpha_noise_pred, alpha_noise)
                    reg_core = self._compute_reg_term(x_noisy, x_noise_pred, t, x_target)
                    reg_loss = self.reg_factor * reg_core
                    total_loss = self.weights[0] * loss_x + self.weights[1] * loss_aoa + reg_loss

                self.stats["test_loss"] = np.append(self.stats["test_loss"], total_loss.item())
                self.stats["test_loss_x"] = np.append(self.stats["test_loss_x"], loss_x.item())
                self.stats["test_loss_AoA"] = np.append(self.stats["test_loss_AoA"], loss_aoa.item())
                self.stats["test_loss_mean_reg"] = np.append(self.stats["test_loss_mean_reg"], reg_loss.item())
                self.stats["test_loss_epoch"] = np.append(self.stats["test_loss_epoch"], epoch)

                self.unet.train()
                self._step_plateau_scheduler(total_loss)

                print(
                    f"DDM[{epoch}] val total={total_loss.item():.6f} | "
                    f"x={loss_x.item():.6f} | aoa={loss_aoa.item():.6f} | "
                    f"reg={reg_loss.item():.6f} | t_mean={val_t_mean:.2f}"
                )

            if save and (epoch % save_intvl == 0 or epoch == epochs - 1):
                print(f"Saving model at epoch {epoch}")
                self.save(save_dir, **kwargs)

            self._plot_samples(
                epoch=epoch,
                dataloader_test=test_loader,
                save_plots=save_plots,
                plot_intvl=plot_intvl,
                save_dir_plots=save_dir_plots,
                device=device,
                **kwargs,
            )

    def __call__(self, noise_list, params, encoded_init, output_decoded=False, T=None):
        noise_x, noise_alpha = noise_list
        self.bae_model.to(noise_x.device)

        gen_airfoil, gen_alpha = self.sampler.sample_airfoil(
            self.unet,
            noise_x,
            noise_alpha,
            params,
            encoded_init,
            T=T,
        )

        if output_decoded:
            gen_airfoil = self.bae_model.decode_z(
                gen_airfoil,
                z_ae_mode=True,
                denormalize_output=True,
                normalized_data=False,
            )[0]
            gen_alpha = denormalize_tensor(gen_alpha, self.aoas_mean_std)

        return gen_airfoil, gen_alpha
