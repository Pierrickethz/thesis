"""
debugging.py — model_b_onestep diagnostic suite
================================================
Sieben gezielte Checks die amplitude-collapse / conditioning-ignore
Probleme diagnostizieren, ohne einen vollen Cluster-Run.

Standalone (synthetische Daten):  python debugging.py
Mit echten Daten:                  python debugging.py --real
Trainierter DDM-Checkpoint:        python debugging.py --real --load-ddm

Checks
------
1  Noise-schedule sanity     — terminal SNR, noise_std_x Skala, train/sample Mismatch
2  Direct Δz-regressor       — MLP ohne DDPM; erkennt amplitude collapse upstream
3  ε vs x0 prediction sprint — 50-Epoch Vergleich: welche Parametrisierung lernt schneller
3b Loss punishment audit     — MSE/Huber/L1/SNR-weighted penalty scale auf echten Δz
4  Conditioning overfit test — gleiche z_curr, verschiedene c → Output muss sich ändern
5  Forward→reverse round-trip — erholt der chain das delta überhaupt?
6  DDPM formula + norm probe — Formel-Korrektheit; aktuelle Norm/Conditioning-Architektur
7  Terminal x0 one-shot      — realer Prior ohne iterative Reverse-Kette
8  Paired terminal audit     — q(true,t=999) vs reiner Prior bei gleichem Noise
9  Terminal x0 ensemble      — stabilisiert Mehrfach-Prior-Mittelung die Ausgabe?
10 Held-out direct delta     — deterministische Transition train-only gegen denselben Testsplit

Quellen
-------
Ho et al. 2020 (DDPM)            — forward/reverse formulas
Nichol & Dhariwal 2021           — schedule improvements
Karras et al. 2022 (EDM)         — warum amplitude collapse entsteht
Lin et al. 2023 (SNR schedules)  — non-zero terminal SNR Problem
Ho & Salimans 2022 (v-prediction)— warum x0/v besser als ε bei kleinem noise_std
Dhariwal & Nichol 2021 (ADM)     — GroupNorm + FiLM statt BN in Diffusion UNets
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model as M
from ddm.samplers import BaselineSampler_AoA, get_index_from_list

# ── helpers ──────────────────────────────────────────────────────────────────
SEP  = "=" * 70
SEP2 = "-" * 60

def _hdr(t): print(f"\n{SEP}\n  {t}\n{SEP}")
def _ok(m):  print(f"  ✔  PASS  {m}")
def _bad(m): print(f"  ✘  FAIL  {m}")
def _info(m):print(f"     {m}")


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 1 — Noise-schedule sanity
# ─────────────────────────────────────────────────────────────────────────────

def check_schedule(sampler: BaselineSampler_AoA) -> dict:
    """
    Prüft:
    a) Terminal SNR < 0.01  (forward process erreicht ~pure noise)
    b) Training terminal std ≈ sampling start std  (kein Mismatch)
    c) Warnung wenn noise_std_x << 1 (amplitude-collapse Risiko)

    Quelle: Lin et al. 2023 §3 — non-zero terminal SNR verursacht sample drift.
    """
    _hdr("1 · Noise-Schedule Sanity")

    s    = sampler.schedule_x
    T    = sampler.T
    nstd = sampler.noise_std_x
    ab   = s.alphas_cumprod.cpu().numpy()
    betas = s.betas.cpu().numpy()

    _info(f"T={T}, noise_std_x={nstd}, β=[{betas[0]:.2e} → {betas[-1]:.2e}]")
    print()

    print(f"  {'step':<24}  {'ᾱ':>12}  {'SNR':>12}  {'noise amp':>12}")
    print(f"  {SEP2}")
    for idx, label in [
        (0,        "t=0"),
        (T // 4,   f"t=T/4={T//4}"),
        (T // 2,   f"t=T/2={T//2}"),
        (3*T // 4, f"t=3T/4={3*T//4}"),
        (T - 1,    f"t=T-1={T-1} (terminal)"),
    ]:
        a   = float(ab[idx])
        snr = a / max((1.0 - a) * nstd**2, 1e-30)
        na  = float(np.sqrt(max(1.0 - a, 0.0))) * nstd
        print(f"  {label:<24}  {a:>12.4e}  {snr:>12.4e}  {na:>12.4e}")

    terminal_snr       = float(ab[-1]) / max((1.0 - float(ab[-1])) * nstd**2, 1e-30)
    std_train_terminal = float(np.sqrt(max(1.0 - float(ab[-1]), 0.0))) * nstd
    std_sample_start   = nstd   # _build_initial_noise = nstd * randn
    ratio = std_sample_start / max(std_train_terminal, 1e-12)

    print()
    _info(f"Training terminal noise std : {std_train_terminal:.5f}")
    _info(f"Sampling start noise std    : {std_sample_start:.5f}  (_build_initial_noise)")
    _info(f"Ratio sample/train          : {ratio:.4f}")
    print()

    (terminal_snr < 0.01 and _ok or _bad)(
        f"Terminal SNR = {terminal_snr:.3e}" +
        (" < 0.01 → near-pure noise bei T-1" if terminal_snr < 0.01
         else " ≥ 0.01 → residual signal leckt in x_T"))

    (abs(ratio - 1.0) < 0.02 and _ok or _bad)(
        f"train/sample noise ratio = {ratio:.4f}" +
        (" ≈ 1 → konsistente starting distribution" if abs(ratio - 1.0) < 0.02
         else " ≠ 1 → MISMATCH. _build_initial_noise sollte sqrt(1-ᾱ_{{T-1}})*nstd*randn sein."))

    if nstd < 0.5:
        _bad(
            f"noise_std_x={nstd} ist sehr klein. Das Modell lernt noise der Amplitude ~{nstd:.3f} "
            f"statt unit Gaussian. Bei Inference operiert die gesamte Chain auf dieser winzigen Skala "
            f"— jeder numerische Fehler (BN-Statistiken, Clamping) dominiert. "
            f"Empfehlung: noise_std_x=1.0 (standard DDPM). "
            f"Quelle: Karras et al. 2022 §C."
        )
    else:
        _ok(f"noise_std_x={nstd} ist in einem vernünftigen Bereich.")

    return {"terminal_snr": terminal_snr, "ratio": ratio, "nstd": nstd}


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 2 — Direct Δz-regressor (kein DDPM)
# ─────────────────────────────────────────────────────────────────────────────

class _Regressor(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x): return self.net(x)


def check_delta_regressor(
    z_curr, z_next, c, delta_mean, delta_scale, device,
    n_epochs=60, batch_size=128,
) -> dict:
    """
    Trainiert MLP: concat(z_curr, c) → delta_norm direkt (kein DDPM).

    mag_ratio is reported robustly because tiny true deltas can make the raw
    mean ratio explode. Use mag_med / mag_filt instead of mag_all_mean.

    Wenn FAIL → z latent enthält nicht genug Info für den Step,
               unabhängig von DDPM. Erst AE/Trajectory fixen.
    Wenn PASS aber DDPM FAIL → Diffusion-Parametrisierung ist das Problem.
    """
    _hdr("2 · Direct Δz-Regressor Baseline  (kein DDPM)")

    delta_raw  = (z_next - z_curr).to(device)
    delta_norm = M.normalize_delta(delta_raw, delta_mean, delta_scale)

    z_flat = int(np.prod(z_curr.shape[1:]))
    c_dim  = int(c.shape[1])
    d_flat = int(np.prod(delta_raw.shape[1:]))

    _info(f"z_flat={z_flat}, c_dim={c_dim}, delta_flat={d_flat}")
    _info(f"delta_raw L2 (mean/sample): {delta_raw.flatten(1).norm(dim=1).mean():.5f}")
    _info(f"delta_norm range: [{float(delta_norm.min()):.4f}, {float(delta_norm.max()):.4f}]")
    clamp_frac = ((delta_norm < 0) | (delta_norm > 1)).float().mean().item()
    _info(f"delta_norm clamp fraction: {clamp_frac:.4f}  (>0.05 → scale zu eng)")
    print()

    model  = _Regressor(z_flat + c_dim, d_flat).to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=3e-4)
    zc, cc = z_curr.to(device).float(), c.to(device).float()
    dn, dr = delta_norm.float(), delta_raw.float()
    zn     = z_next.to(device).float()

    loader = DataLoader(TensorDataset(zc, cc, dn, dr, zn),
                        batch_size=batch_size, shuffle=True, drop_last=False)

    true_l2_all = delta_raw.flatten(1).norm(dim=1)
    tiny_floor = torch.quantile(true_l2_all, 0.10).item()
    _info(
        f"true_delta_l2 quantiles: p10={tiny_floor:.5f}, "
        f"p50={torch.quantile(true_l2_all, 0.50).item():.5f}, "
        f"p90={torch.quantile(true_l2_all, 0.90).item():.5f}"
    )
    print()

    print(f"  {'ep':>4}  {'loss':>10}  {'mag_med':>9}  {'mag_filt':>9}  {'mag_all':>9}  {'cos_sim':>10}  {'closer':>8}")
    print(f"  {SEP2}")

    mag_ratio = mag_mean_all = mag_median = cos_sim = closer = 0.0
    for ep in range(1, n_epochs + 1):
        model.train()
        ep_loss, n_items = 0.0, 0
        for zc_b, cc_b, dn_b, _, _ in loader:
            pred = model(torch.cat([zc_b.flatten(1), cc_b], dim=1))
            loss = F.mse_loss(pred, dn_b.flatten(1))
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item() * zc_b.shape[0]; n_items += zc_b.shape[0]

        if ep % 10 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                pred_n   = model(torch.cat([zc.flatten(1), cc], dim=1))
                pred_raw = M.denormalize_delta(
                    torch.clamp(pred_n, 0.0, 1.0).view_as(dr), delta_mean, delta_scale)
                pf, tf   = pred_raw.flatten(1), dr.flatten(1)
                p_l2     = pf.norm(dim=1)
                t_l2     = tf.norm(dim=1)
                ratio = p_l2 / t_l2.clamp(min=1e-8)
                non_tiny = t_l2 >= float(tiny_floor)
                mag_mean_all = ratio.mean().item()
                mag_median = torch.median(ratio).item()
                mag_ratio = ratio[non_tiny].mean().item() if bool(non_tiny.any()) else float("nan")
                cos_sim   = F.cosine_similarity(pf, tf, dim=1).mean().item()
                z_pn      = zc + pred_raw.view_as(zc)
                d_pred    = (z_pn - zn).flatten(1).norm(dim=1) ** 2
                d_curr_v  = (zc   - zn).flatten(1).norm(dim=1) ** 2
                closer    = (d_pred < d_curr_v).float().mean().item()
            print(f"  {ep:>4}  {ep_loss/n_items:>10.5f}  {mag_median:>9.3f}  {mag_ratio:>9.3f}"
                  f"  {mag_mean_all:>9.1f}  {cos_sim:>10.4f}  {closer:>7.1%}")

    print()
    (0.5 <= mag_ratio <= 2.0 and _ok or _bad)(
        f"filtered mag_ratio={mag_ratio:.4f}, median={mag_median:.4f}, all_mean={mag_mean_all:.1f}" +
        (" ∈ [0.5,2.0] → delta amplitude roughly calibrated on non-tiny steps"
         if 0.5 <= mag_ratio <= 2.0
         else " — amplitude not calibrated on non-tiny steps; inspect direct-regressor baseline before DDPM tuning"))
    (cos_sim > 0.3 and _ok or _bad)(
        f"cos_sim={cos_sim:.4f}" +
        (" → Richtung lernbar" if cos_sim > 0.3 else " → Richtung nicht lernbar (zufälliges δ?)"))

    return {
        "mag_ratio": mag_ratio,
        "mag_filtered_mean": mag_ratio,
        "mag_median": mag_median,
        "mag_mean_all": mag_mean_all,
        "true_delta_l2_p10": float(tiny_floor),
        "cos_sim": cos_sim,
        "closer": closer,
    }


def check_holdout_direct_regressor(prepared, device, n_epochs=60, batch_size=256) -> dict:
    """Train a deterministic delta predictor on train only and score decoded test pairs."""
    _hdr("11 · Held-Out Direct Delta Baseline")
    _info("Trainiere f(z_curr, c) -> delta_norm nur auf Train; Auswertung auf vollem Testsplit.")

    train_split = prepared["train"]
    norm_stats = prepared["norm_stats"]
    z_shape = tuple(np.asarray(train_split["z_curr"]).shape[1:])
    z_flat = int(np.prod(z_shape))
    c_dim = int(M.UNET_CFG["c_dim"])
    M.set_seed(M.SEED)
    model = _Regressor(z_flat + c_dim, z_flat).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    delta_mean = torch.from_numpy(np.asarray(norm_stats["delta_mean"], dtype=np.float32)).to(device)
    delta_scale = torch.from_numpy(np.asarray(norm_stats["delta_scale"], dtype=np.float32)).to(device)
    train_loader = M.make_loader(
        train_split,
        shuffle=True,
        batch_size=min(int(batch_size), len(train_split["z_curr"])),
        max_slice=int(norm_stats["max_slice"]),
    )

    print(f"\n  {'ep':>4}  {'train_mse':>12}")
    print(f"  {SEP2}")
    for ep in range(1, int(n_epochs) + 1):
        model.train()
        running_loss, n_items = 0.0, 0
        for z_curr, z_next, _, _, c_input, _, _ in train_loader:
            z_curr = z_curr.to(device).float()
            z_next = z_next.to(device).float()
            c_input = c_input.to(device).float()
            target = M.normalize_delta(z_next - z_curr, delta_mean, delta_scale).flatten(1)
            pred = model(torch.cat([z_curr.flatten(1), c_input], dim=1))
            loss = F.mse_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running_loss += float(loss.item()) * int(z_curr.shape[0])
            n_items += int(z_curr.shape[0])
        if ep == 1 or ep % 20 == 0 or ep == int(n_epochs):
            print(f"  {ep:>4}  {running_loss / max(n_items, 1):>12.5e}")

    pair_indices = np.arange(len(prepared["test_trajectory"]["pair_curr_airfoils_np"]), dtype=np.int64)
    rows, _ = M.evaluate_pair_indices(
        bae_model=prepared["bae_model"],
        unet=None,
        sampler=None,
        trajectory=prepared["test_trajectory"],
        norm_stats=norm_stats,
        device=device,
        pair_indices=pair_indices,
        sampling_mode="direct_delta",
        direct_predictor=model,
    )
    summary = M.summarize_one_step_metrics(rows, total_requested_pairs=len(pair_indices))
    breakdown = M.compute_phase_a_breakdown(rows)
    print("\n     phase     n      cos   mag_med  mag_filt  close_raw  close_ae   close_z   xy_rmse  thick_over")
    print(f"  {'-' * 105}")
    for bucket, metrics in breakdown.get("by_slice_bucket", {}).items():
        if metrics.get("n", 0):
            print(
                f"  {bucket:>8}  {metrics['n']:>4}  {metrics['cos_mean']:>+7.3f}  "
                f"{metrics['mag_ratio_raw_median']:>8.2f}  {metrics['mag_ratio_raw_filtered_mean']:>8.2f}  "
                f"{metrics['closer_raw_xy_frac']:>9.2f}  {metrics['closer_ae_xy_frac']:>8.2f}  "
                f"{metrics['closer_latent_frac']:>8.2f}  {metrics['xy_rmse']:>8.4f}  "
                f"{metrics['thick_overshoot_mean']:>+10.4f}"
            )
    _info(
        "Dieser Hold-out-Vergleich ist eine Kontrollbaseline: das DDM sollte auf den "
        "relevanten Zielmetriken einen belegbaren Mehrwert gegenueber ihr liefern."
    )
    return {"summary": summary, "phase_breakdown": breakdown}


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 3 — ε vs x0 prediction sprint
# ─────────────────────────────────────────────────────────────────────────────

class _TinyNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        h, t_half = 256, 32
        self.t_proj = nn.Linear(t_half * 2, 64)
        self.body = nn.Sequential(
            nn.Linear(in_dim + 64, h), nn.GELU(),
            nn.Linear(h, h), nn.GELU(),
            nn.Linear(h, out_dim),
        )
        freq = torch.exp(torch.arange(t_half).float() * -(np.log(10000) / (t_half - 1)))
        self.register_buffer("freq", freq)

    def forward(self, xf, zf, c, t):
        te  = t.float().unsqueeze(1) * self.freq.unsqueeze(0)
        te  = self.t_proj(torch.cat([te.sin(), te.cos()], dim=1))
        return self.body(torch.cat([xf, zf, c, te], dim=1))


def _one_sprint(mode, z_curr, z_next, c, delta_mean, delta_scale,
                sampler, device, n_epochs, clean_weight=0.0):
    z_flat = int(np.prod(z_curr.shape[1:]))
    c_dim  = int(c.shape[1])
    net    = _TinyNet(z_flat * 2 + c_dim, z_flat).to(device)
    opt    = torch.optim.Adam(net.parameters(), lr=3e-4)

    delta_raw  = (z_next - z_curr).to(device).float()
    delta_norm = M.normalize_delta(delta_raw, delta_mean, delta_scale)
    sched, nstd, T_s = sampler.schedule_x, sampler.noise_std_x, sampler.T

    loader = DataLoader(
        TensorDataset(z_curr.to(device).float(), delta_norm, delta_raw,
                      c.to(device).float()),
        batch_size=min(128, len(z_curr)), shuffle=True, drop_last=False)

    for _ in range(n_epochs):
        net.train()
        for zc_b, dn_b, dr_b, cc_b in loader:
            bs = zc_b.shape[0]
            t  = torch.randint(0, T_s, (bs,), device=device).long()
            dn_noisy, dn_noise = sched.forward_diffusion_sample(dn_b, t, device=device, noise_std=nstd)
            pred = net(dn_noisy.flatten(1), zc_b.flatten(1), cc_b, t)
            if mode == "eps":
                loss = F.mse_loss(pred, dn_noise.flatten(1))
                if clean_weight > 0:
                    ab_t = get_index_from_list(sched.alphas_cumprod, t, dn_noisy.shape).to(device)
                    pc   = (dn_noisy - torch.sqrt(1.0 - ab_t) * pred.view_as(dn_noisy)) / torch.sqrt(ab_t.clamp(min=1e-8))
                    loss = loss + clean_weight * F.mse_loss(pc, dn_b)
            else:
                loss = F.mse_loss(pred, dn_b.flatten(1))
            opt.zero_grad(); loss.backward(); opt.step()

    net.eval()
    with torch.no_grad():
        all_zc, all_cc = z_curr.to(device).float(), c.to(device).float()
        all_dr, all_dn = delta_raw, delta_norm
        t_e  = torch.full((all_zc.shape[0],), T_s // 2, device=device, dtype=torch.long)
        ab_e = get_index_from_list(sched.alphas_cumprod, t_e, all_dn.shape).to(device)
        dn_e, _ = sched.forward_diffusion_sample(all_dn, t_e, device=device, noise_std=nstd)
        pred_e  = net(dn_e.flatten(1), all_zc.flatten(1), all_cc, t_e)
        if mode == "eps":
            pc = (dn_e - torch.sqrt(1.0 - ab_e) * pred_e.view_as(dn_e)) / torch.sqrt(ab_e.clamp(min=1e-8))
        else:
            pc = pred_e.view_as(all_dn)
        pred_raw = M.denormalize_delta(torch.clamp(pc, 0, 1), delta_mean, delta_scale)
        pf, tf   = pred_raw.flatten(1), all_dr.flatten(1)
        p_l2 = pf.norm(dim=1)
        t_l2 = tf.norm(dim=1)
        ratio = p_l2 / t_l2.clamp(min=1e-8)
        non_tiny = t_l2 >= torch.quantile(t_l2, 0.10)
        mag_mean = ratio.mean().item()
        mag_median = torch.median(ratio).item()
        mag_filtered_mean = ratio[non_tiny].mean().item() if bool(non_tiny.any()) else float("nan")
        cosm = F.cosine_similarity(pf, tf, dim=1).mean().item()
    return {
        "mag_ratio": mag_filtered_mean,
        "mag_mean_all": mag_mean,
        "mag_median": mag_median,
        "mag_filtered_mean": mag_filtered_mean,
        "cos_sim": cosm,
    }


def check_eps_vs_x0(z_curr, z_next, c, delta_mean, delta_scale,
                    sampler, device, n_epochs=50) -> dict:
    """
    Trainiert 3 tiny Nets für n_epochs auf dem gleichen Dataset:
      A) ε-prediction  (aktuelles Setup, DELTA_CLEAN_LOSS_WEIGHT=0)
      B) x0-prediction (predict delta_norm direkt)
      C) ε + x0 auxiliary (DELTA_CLEAN_LOSS_WEIGHT=1.0)

    Quelle: Karras et al. 2022 §B — bei niedrigem SNR dominiert ε-loss
    durch Noise-Varianz statt Signal-Gehalt.
    """
    _hdr("3 · ε-Prediction vs x0-Prediction Sprint")
    _info(f"Trainiere {n_epochs} Epochs je, gleicher Mini-Datensatz.")
    _info(f"Eval: reconstruct clean delta bei t=T//2, messe robuste mag_ratio.")
    print()

    r_eps    = _one_sprint("eps", z_curr, z_next, c, delta_mean, delta_scale, sampler, device, n_epochs, 0.0)
    r_x0     = _one_sprint("x0",  z_curr, z_next, c, delta_mean, delta_scale, sampler, device, n_epochs)
    r_eps_x0 = _one_sprint("eps", z_curr, z_next, c, delta_mean, delta_scale, sampler, device, n_epochs, 1.0)

    print(f"  {'Modus':<28}  {'mag_med':>10}  {'mag_filt':>10}  {'mag_all':>10}  {'cos_sim':>10}")
    print(f"  {SEP2}")
    print(f"  {'ε-prediction (aktuell)':<28}  {r_eps['mag_median']:>10.4f}  {r_eps['mag_filtered_mean']:>10.4f}  {r_eps['mag_mean_all']:>10.1f}  {r_eps['cos_sim']:>10.4f}")
    print(f"  {'x0-prediction':<28}  {r_x0['mag_median']:>10.4f}  {r_x0['mag_filtered_mean']:>10.4f}  {r_x0['mag_mean_all']:>10.1f}  {r_x0['cos_sim']:>10.4f}")
    print(f"  {'ε + x0-aux (λ=1.0)':<28}  {r_eps_x0['mag_median']:>10.4f}  {r_eps_x0['mag_filtered_mean']:>10.4f}  {r_eps_x0['mag_mean_all']:>10.1f}  {r_eps_x0['cos_sim']:>10.4f}")
    print()

    candidates = [("ε-prediction", r_eps), ("x0-prediction", r_x0), ("ε+x0-aux", r_eps_x0)]

    def _objective_score(metrics):
        mag = max(float(metrics["mag_ratio"]), 1e-8)
        mag_error = abs(np.log(mag))  # symmetric: 0.5x and 2x are equally bad.
        cos_bonus = float(metrics["cos_sim"])
        return cos_bonus - mag_error

    best_name, best = max(candidates, key=lambda kv: _objective_score(kv[1]))
    _info(
        f"Bestes Sprint-Setup nach cosine + |log(mag)|: {best_name} "
        f"(mag_filt={best['mag_ratio']:.4f}, cos={best['cos_sim']:.4f})"
    )

    if best_name != "ε-prediction":
        _bad(
            f"Aktuelles ε-only Setup ist NICHT das beste. Teste {best_name}; "
            f"overshootende mag_filt-Werte >> 1 sind schlecht, nicht gut."
        )
    else:
        _ok("ε-only ist konkurrenzfähig auf dieser Datengröße.")

    if _objective_score(r_x0) > _objective_score(r_eps) + 0.05:
        _bad(
            f"x0-prediction ist klar besser. Ursache: bei noise_std_x={sampler.noise_std_x:.2f} "
            f"dominiert der ε-loss durch Noise-Varianz statt Signal "
            f"(Karras et al. 2022 §B, Lin et al. 2023 §3.1). "
            f"Fix: PRED_MODE='x0' beibehalten; nicht zu ε oder ε+x0-aux zurück."
        )

    return {"eps": r_eps, "x0": r_x0, "eps_x0": r_eps_x0}


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 3b — Loss punishment scale audit
# ─────────────────────────────────────────────────────────────────────────────

def _huber_scalar(abs_err: float, delta: float) -> float:
    abs_err = float(abs_err)
    delta = float(delta)
    if abs_err <= delta:
        return 0.5 * abs_err * abs_err
    return delta * (abs_err - 0.5 * delta)


def _loss_summary(pred_norm, target_norm, snr_weight=None) -> dict:
    err = pred_norm - target_norm
    flat_abs = err.detach().abs().flatten()
    mse = torch.mean(err ** 2).item()
    out = {
        "mse": float(mse),
        "mae": float(torch.mean(torch.abs(err)).item()),
        "rmse": float(np.sqrt(mse)),
        "huber_0.50": float(F.huber_loss(pred_norm, target_norm, delta=0.50).item()),
        "huber_0.10": float(F.huber_loss(pred_norm, target_norm, delta=0.10).item()),
        "huber_0.05": float(F.huber_loss(pred_norm, target_norm, delta=0.05).item()),
        "abs_err_p50": float(torch.quantile(flat_abs, 0.50).item()),
        "abs_err_p90": float(torch.quantile(flat_abs, 0.90).item()),
        "abs_err_p99": float(torch.quantile(flat_abs, 0.99).item()),
    }
    if snr_weight is not None:
        out["snr_weighted_mse"] = float(torch.mean(snr_weight * (err ** 2)).item())
    return out


def check_loss_punishment(z_curr, z_next, delta_mean, delta_scale, sampler, device,
                          n_samples=2048) -> dict:
    """
    Quantifiziert wie stark verschiedene Losses typische Fehler bestrafen.

    Wichtig fuer model_b_onestep:
      - Bei PRED_MODE="x0" verwendet model.py aktuell SNR-weighted MSE auf delta_norm.
      - DDM_LOSS_TYPE="huber" greift nur im eps-Zweig.

    Dieser Check beantwortet:
      1) Wie gross sind typische delta_norm-Werte/Fehler?
      2) Wie gross ist die Strafe von MSE, Huber(delta), L1 und SNR-weighted MSE?
      3) Wie stark wird Underprediction pred_delta = gain * true_delta bestraft?
    """
    _hdr("3b · Loss Punishment Scale Audit")

    n = min(int(n_samples), int(z_curr.shape[0]))
    zc = z_curr[:n].to(device).float()
    zn = z_next[:n].to(device).float()
    delta_raw = zn - zc
    target_norm = M.normalize_delta(delta_raw, delta_mean, delta_scale)

    flat_target = target_norm.detach().flatten()
    centered = flat_target - torch.mean(flat_target)
    raw_l2 = delta_raw.flatten(1).norm(dim=1)

    sched = sampler.schedule_x
    T = sampler.T
    snr = sched.alphas_cumprod.to(device) / (1.0 - sched.alphas_cumprod.to(device) + 1e-8)
    snr_weight_1d = torch.clamp(snr, min=float(M.SNR_MIN_WEIGHT), max=float(M.SNR_GAMMA))
    mean_snr_weight = float(torch.mean(snr_weight_1d).item())
    rep_steps = [0, T // 4, T // 2, 3 * T // 4, T - 1]

    _info(f"n={n}, target=normalized delta_z, PRED_MODE={getattr(M, 'PRED_MODE', 'unknown')}")
    _info(
        "delta_norm stats: "
        f"mean={float(torch.mean(flat_target)):.4f}, std={float(torch.std(flat_target)):.4f}, "
        f"min={float(torch.min(flat_target)):.4f}, max={float(torch.max(flat_target)):.4f}"
    )
    _info(
        "|delta_norm - mean|: "
        f"p50={float(torch.quantile(centered.abs(), 0.50)):.4f}, "
        f"p90={float(torch.quantile(centered.abs(), 0.90)):.4f}, "
        f"p99={float(torch.quantile(centered.abs(), 0.99)):.4f}"
    )
    _info(
        "delta_raw L2/sample: "
        f"mean={float(torch.mean(raw_l2)):.4f}, p50={float(torch.quantile(raw_l2, 0.50)):.4f}, "
        f"p90={float(torch.quantile(raw_l2, 0.90)):.4f}"
    )
    _info(
        f"SNR-weight clamp: min={M.SNR_MIN_WEIGHT}, max={M.SNR_GAMMA}, "
        f"mean_weight_over_uniform_t={mean_snr_weight:.4f}"
    )
    print()

    print(f"  {'t':>6}  {'alpha_bar':>12}  {'snr_weight':>12}")
    print(f"  {SEP2}")
    snr_weight_by_step = {}
    for step in rep_steps:
        ab = float(sched.alphas_cumprod[int(step)].item())
        w = float(snr_weight_1d[int(step)].item())
        snr_weight_by_step[str(int(step))] = w
        print(f"  {int(step):>6}  {ab:>12.4e}  {w:>12.4e}")

    print()
    print("  Element-wise penalty for a single normalized residual e")
    print(f"  {'|e|':>8}  {'MSE':>10}  {'L1':>10}  {'Huber .50':>10}  {'Huber .10':>10}  {'Huber .05':>10}  {'SNR-MSE(avg)':>13}")
    print(f"  {SEP2}")
    residual_table = []
    for e in [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00]:
        row = {
            "abs_error": float(e),
            "mse": float(e * e),
            "l1": float(e),
            "huber_0.50": _huber_scalar(e, 0.50),
            "huber_0.10": _huber_scalar(e, 0.10),
            "huber_0.05": _huber_scalar(e, 0.05),
            "snr_weighted_mse_avg_t": float(mean_snr_weight * e * e),
        }
        residual_table.append(row)
        print(
            f"  {e:>8.3f}  {row['mse']:>10.3e}  {row['l1']:>10.3e}  "
            f"{row['huber_0.50']:>10.3e}  {row['huber_0.10']:>10.3e}  "
            f"{row['huber_0.05']:>10.3e}  {row['snr_weighted_mse_avg_t']:>13.3e}"
        )

    print()
    print("  Under/over-prediction audit: pred_delta_raw = gain * true_delta_raw")
    print(f"  {'gain':>6}  {'raw_l2_ratio':>12}  {'MSE':>10}  {'Huber .10':>10}  {'L1':>10}  {'SNR-MSE(avg)':>13}  {'err_p90':>10}")
    print(f"  {SEP2}")
    gain_rows = []
    snr_weight_avg_tensor = torch.full_like(target_norm, mean_snr_weight)
    for gain in [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50]:
        pred_raw = float(gain) * delta_raw
        pred_norm = 0.5 * (((pred_raw - delta_mean) / delta_scale) + 1.0)
        stats = _loss_summary(pred_norm, target_norm, snr_weight=snr_weight_avg_tensor)
        row = {"gain": float(gain), "raw_l2_ratio": float(gain), **stats}
        gain_rows.append(row)
        print(
            f"  {gain:>6.2f}  {gain:>12.2f}  {stats['mse']:>10.3e}  "
            f"{stats['huber_0.10']:>10.3e}  {stats['mae']:>10.3e}  "
            f"{stats['snr_weighted_mse']:>13.3e}  {stats['abs_err_p90']:>10.3e}"
        )

    print()
    typical_p90 = residual_table[3]["abs_error"]  # 0.05 row, a useful anchor
    huber05_vs_mse_at_005 = residual_table[3]["huber_0.05"] / max(residual_table[3]["mse"], 1e-12)
    huber50_vs_mse_at_010 = residual_table[4]["huber_0.50"] / max(residual_table[4]["mse"], 1e-12)
    _info(
        f"Interpretation: Huber(delta=0.50) ist fuer |e|<=0.50 nur 0.5*e^2; "
        f"bei |e|=0.10 ist es {huber50_vs_mse_at_010:.2f}x MSE."
    )
    _info(
        f"Huber(delta=0.05) wird ab |e|>{typical_p90:.2f} linear; "
        f"bei |e|=0.05 ist es {huber05_vs_mse_at_005:.2f}x MSE."
    )
    if getattr(M, "PRED_MODE", "eps") == "x0":
        _info("Aktuell benutzt der x0-Zweig diese Huber-Werte nicht; relevant ist SNR-weighted MSE.")
        if mean_snr_weight < 1.0:
            _bad(
                f"mean SNR weight={mean_snr_weight:.3f} < 1.0: x0-Fehler werden im Mittel weicher "
                "bestraft als plain MSE. Falls Amplitude/Richtung zu schwach bleibt, SNR_MIN_WEIGHT "
                "oder Gewichtung testen."
            )
        else:
            _ok(f"mean SNR weight={mean_snr_weight:.3f}: x0-Fehler werden mindestens MSE-stark bestraft.")
    else:
        _info("Im eps-Zweig wirkt DDM_LOSS_TYPE direkt auf noise_pred; Huber(delta=0.50) ist eher sanft.")

    return {
        "target_stats": {
            "delta_norm_mean": float(torch.mean(flat_target).item()),
            "delta_norm_std": float(torch.std(flat_target).item()),
            "delta_norm_min": float(torch.min(flat_target).item()),
            "delta_norm_max": float(torch.max(flat_target).item()),
            "raw_l2_mean": float(torch.mean(raw_l2).item()),
            "raw_l2_p50": float(torch.quantile(raw_l2, 0.50).item()),
            "raw_l2_p90": float(torch.quantile(raw_l2, 0.90).item()),
        },
        "snr_weight": {
            "mean_uniform_t": mean_snr_weight,
            "by_step": snr_weight_by_step,
        },
        "residual_penalty_table": residual_table,
        "gain_underprediction_table": gain_rows,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 4 — Conditioning overfit test
# ─────────────────────────────────────────────────────────────────────────────

def check_conditioning(z_curr, z_next, c, delta_mean, delta_scale,
                       sampler, unet, device, n_samples=32) -> dict:
    """
    4a — Mit trainiertem UNet: gleiche z_curr, zero/shuffled/random c.
         Misst relativen L2-Unterschied im Output. Soll > 5% sein.

    4b — Overfit-Test auf 32 Samples: MLP mit vs ohne c.
         c_uplift < 0 → c trägt kein Signal für δ; Modell ignoriert es zu Recht.

    Quelle: Ho et al. 2020 §3.3 (classifier guidance).
    """
    _hdr("4 · Conditioning Overfit Test")

    n  = min(n_samples, z_curr.shape[0])
    zc = z_curr[:n].to(device).float()
    cc = c[:n].to(device).float()
    dr = (z_next - z_curr)[:n].to(device).float()
    dn = M.normalize_delta(dr, delta_mean, delta_scale)
    bs = zc.shape[0]

    d_zero = d_shuffle = float("nan")

    # 4a: UNet Reaktion auf c-Perturbation
    if unet is not None:
        _info("4a: UNet forward response — gleiche z_curr, verschiedene c")
        unet.eval()
        t_mid = torch.full((bs,), sampler.T // 2, device=device, dtype=torch.long)
        dn_noisy, _ = sampler.schedule_x.forward_diffusion_sample(
            dn, t_mid, device=device, noise_std=sampler.noise_std_x)
        alpha_in = sampler.noise_std_alpha * torch.randn(bs, 1, device=device)
        with torch.no_grad():
            pt, _ = unet(dn_noisy, alpha_in, cc,                     zc, t_mid)
            pz, _ = unet(dn_noisy, alpha_in, torch.zeros_like(cc),   zc, t_mid)
            ps, _ = unet(dn_noisy, alpha_in, cc[torch.randperm(bs)], zc, t_mid)

        def _rd(a, b):
            return ((a-b).flatten(1).norm(dim=1) /
                    a.flatten(1).norm(dim=1).clamp(min=1e-8)).mean().item()

        d_zero    = _rd(pt, pz)
        d_shuffle = _rd(pt, ps)
        _info(f"  Δ(true, zero-c)    = {d_zero:.4f}")
        _info(f"  Δ(true, shuffled-c)= {d_shuffle:.4f}")
        print()
        (d_zero > 0.05 and _ok or _bad)(
            f"zero-c diff={d_zero:.4f}" +
            (" > 5% → UNet reagiert auf Conditioning" if d_zero > 0.05
             else " ≤ 5% → CONDITIONING COLLAPSE (Modell ignoriert c)"))
        if d_shuffle < 0.02:
            _bad("UNet unterscheidet kaum verschiedene c-Werte (shuffle diff zu klein). "
                 "Mögliche Ursache: BN entfernt per-channel mean shift von c → siehe Check 6.")
    else:
        _info("4a: Kein UNet vorhanden — überspringe forward response test.")

    # 4b: MLP Overfit auf 32 Samples
    _info("\n4b: MLP overfit auf 32 Samples — bringt c etwas?")
    z_flat = int(np.prod(zc.shape[1:]))
    c_dim  = int(cc.shape[1])
    d_flat = int(np.prod(dr.shape[1:]))
    target = dn.flatten(1)

    def _train_mlp(use_c, epochs=300):
        in_d = z_flat + (c_dim if use_c else 0)
        net  = nn.Sequential(
            nn.Linear(in_d, 256), nn.GELU(), nn.LayerNorm(256),
            nn.Linear(256, 256),  nn.GELU(), nn.LayerNorm(256),
            nn.Linear(256, d_flat),
        ).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(epochs):
            inp  = torch.cat([zc.flatten(1),
                              cc if use_c else torch.empty(bs, 0, device=device)], dim=1)
            loss = F.mse_loss(net(inp), target)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            inp = torch.cat([zc.flatten(1),
                             cc if use_c else torch.empty(bs, 0, device=device)], dim=1)
            return F.mse_loss(net(inp), target).item()

    loss_with_c = _train_mlp(True)
    loss_no_c   = _train_mlp(False)
    c_uplift    = (loss_no_c - loss_with_c) / max(loss_no_c, 1e-12)
    _info(f"  loss_with_c={loss_with_c:.5f}, loss_no_c={loss_no_c:.5f}, uplift={c_uplift:.2%}")
    print()
    if c_uplift > 0.10:
        _ok(f"c_uplift={c_uplift:.2%} → c reduziert Loss; c trägt nützliches Signal")
    elif c_uplift > 0.0:
        _info(f"  c bringt marginalen uplift ({c_uplift:.2%}). Features überprüfen.")
    else:
        _bad(f"c_uplift={c_uplift:.2%} ≤ 0 → c trägt kein Signal für δ. "
             f"Modell ignoriert es zu Recht. Conditioning-Features überarbeiten.")

    return {"d_zero": d_zero, "d_shuffle": d_shuffle, "c_uplift": c_uplift}


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 5 — Forward → reverse round-trip
# ─────────────────────────────────────────────────────────────────────────────

def check_round_trip(z_curr, z_next, c, delta_mean, delta_scale,
                     sampler, unet, device, warm_mlp=None, n_samples=32) -> dict:
    """
    Startet von _build_initial_noise und führt die volle Reverse-Kette exakt
    wie die Modell-Inferenz aus. Ein partieller Lauf darf nicht als clean
    delta bewertet werden, weil sein Zustand weiterhin x_t ist.

    Quelle: Ho et al. 2020 Algorithm 2 (sampling).
    """
    _hdr("5 · Forward → Reverse Round-Trip")

    if unet is None:
        _info("Kein UNet vorhanden — überspringe."); return {}

    n  = min(n_samples, z_curr.shape[0])
    if warm_mlp is not None and getattr(M, "USE_WARM_START", False):
        _info(
            "Führe die konfigurierte Warm-Start-Kette "
            f"(WarmStartMLP -> q(delta_rough,t={M.WARM_START_T - 1}) -> "
            f"{M.WARM_START_T} Reverse-Schritte) auf {n} Samples aus."
        )
    else:
        _info(f"Führe volle Reverse-Kette mit T={sampler.T} auf {n} Samples aus.")

    unet.eval()
    zc = z_curr[:n].to(device).float()
    zn = z_next[:n].to(device).float()
    cc = c[:n].to(device).float()
    bs = zc.shape[0]

    # Startpunkt: genau wie _build_initial_noise
    x = sampler.noise_std_x      * torch.randn_like(zc)
    a = sampler.noise_std_alpha  * torch.randn(bs, 1, device=device)

    with torch.no_grad():
        x, a = M._sample_reverse(unet, sampler, x, a, cc, zc, T=sampler.T, warm_mlp=warm_mlp)

    pred_raw = M.denormalize_delta(torch.clamp(x, 0.0, 1.0), delta_mean, delta_scale)
    true_dr  = (zn - zc)
    pf, tf   = pred_raw.flatten(1), true_dr.flatten(1)
    p_l2, t_l2 = pf.norm(dim=1), tf.norm(dim=1).clamp(min=1e-8)
    ratio = p_l2 / t_l2
    non_tiny = t_l2 >= torch.quantile(t_l2, 0.10)
    mag = ratio[non_tiny].mean().item() if bool(non_tiny.any()) else float("nan")
    mag_median = torch.median(ratio).item()
    cosm = F.cosine_similarity(pf, tf, dim=1).mean().item()
    z_pn    = zc + pred_raw.view_as(zc)
    d_pred  = (z_pn - zn).flatten(1).norm(dim=1) ** 2
    d_curr  = (zc   - zn).flatten(1).norm(dim=1) ** 2
    closer  = (d_pred < d_curr).float().mean().item()

    _info(f"mag_filt={mag:.4f}  mag_median={mag_median:.4f}  cos_sim={cosm:.4f}  closer={closer:.3f}")
    print()
    mag_ok = 0.3 <= mag <= 3.0
    (mag_ok and _ok or _bad)(
        f"mag_filt={mag:.4f}" +
        (" ∈ [0.3,3.0] → brauchbare Groessenordnung" if mag_ok else " ausserhalb [0.3,3.0] → amplitude collapse/overshoot in Chain")
    )
    (cosm > 0.2 and _ok or _bad)(f"cos_sim={cosm:.4f}"  + (" > 0.2" if cosm > 0.2 else " ≤ 0.2 → falsche Richtung"))
    (closer > 0.55 and _ok or _bad)(f"closer={closer:.3f}" + (" → z_pred näher am Ziel" if closer > 0.55 else " → kein Fortschritt Richtung Ziel"))

    return {"mag_ratio": mag, "mag_filtered_mean": mag, "mag_median": mag_median, "cos_sim": cosm, "closer": closer}


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 6 — DDPM formula + norm/conditioning probe
# ─────────────────────────────────────────────────────────────────────────────

def check_ddpm_formula_and_bn(sampler, unet, device) -> dict:
    """
    6a — Verifiziert dass sample_timestep die korrekte DDPM ε-Formel implementiert:
         μ_θ = (1/√αt) * (xt − βt/√(1−ᾱt) * ε_θ(xt,t))
         Mit noise_std_x Skalierung: Formel-Fehler soll < 1e-5 sein.

    6b — Prüft die aktuelle Norm-Architektur und zeigt als Vergleich, warum
         BatchNorm1d für additive Conditioning-Biases ungünstig wäre.

    Quellen:
      Ho et al. 2020 Eq. 11  (reverse process mean)
      Dhariwal & Nichol 2021 §3  (GroupNorm in Diffusion UNets)
      Perez et al. 2018  (FiLM conditioning)
    """
    _hdr("6 · DDPM Formula Verification + Norm/Conditioning Probe")

    sched = sampler.schedule_x
    T, nstd = sampler.T, sampler.noise_std_x

    # ── 6a ───────────────────────────────────────────────────────────────────
    _info("6a: Verifiziere sample_timestep DDPM ε-Formel")

    t_test = torch.tensor([T // 2]).to(device).long()
    x0     = torch.full((1, 3, 10), 0.5, device=device)
    eps    = torch.randn(1, 3, 10, device=device)

    ab_t  = get_index_from_list(sched.alphas_cumprod,            t_test, x0.shape).to(device)
    b_t   = get_index_from_list(sched.betas,                     t_test, x0.shape).to(device)
    a_t   = get_index_from_list(sched.alphas,                    t_test, x0.shape).to(device)
    ab_p  = get_index_from_list(sched.alphas_cumprod_prev,       t_test, x0.shape).to(device)
    s1mab = get_index_from_list(sched.sqrt_one_minus_alphas_cumprod, t_test, x0.shape).to(device)
    sra   = get_index_from_list(sched.sqrt_recip_alphas,         t_test, x0.shape).to(device)

    x_t          = torch.sqrt(ab_t) * x0 + torch.sqrt(1.0 - ab_t) * nstd * eps
    noise_target = nstd * eps
    mu_deriv     = torch.sqrt(1.0 / a_t) * (x_t - b_t * noise_target / torch.sqrt(1.0 - ab_t))
    mu_code      = sra * (x_t - b_t * noise_target / s1mab)
    formula_err  = (mu_deriv - mu_code).abs().max().item()

    pv_deriv = b_t * (1.0 - ab_p) / (1.0 - ab_t)
    pv_code  = get_index_from_list(sched.posterior_variance, t_test, x0.shape).to(device)
    var_err  = (pv_deriv - pv_code).abs().max().item()
    stoch_std = float(nstd * torch.sqrt(pv_code).mean())

    _info(f"  Posterior mean Fehler (Herleitung vs Code): {formula_err:.2e}")
    _info(f"  Posterior variance Fehler:                  {var_err:.2e}")
    _info(f"  Stochastische noise std bei t=T//2:         {stoch_std:.4e}")
    _info(f"  (Sehr klein → Sampling ist fast deterministisch auch ohne t_mask=0)")
    print()

    (formula_err < 1e-4 and _ok or _bad)(f"Posterior mean Formel korrekt (err={formula_err:.2e})")
    (var_err     < 1e-6 and _ok or _bad)(f"Posterior variance Formel korrekt (err={var_err:.2e})")

    if stoch_std < 1e-3:
        _bad(
            f"Stochastische noise std = {stoch_std:.2e} ist vernachlässigbar. "
            "Die reverse Chain ist eine deterministische Funktion des Startrauschens. "
            "Wenn das Startrauschen falsch ist (Check 1), ist jedes Sample falsch."
        )

    # ── 6b ───────────────────────────────────────────────────────────────────
    print()
    _info("6b: Norm/Conditioning Probe")
    _info("    Erst prüfen wir die aktuelle UNet-Norm. Danach folgt ein generischer BN-vs-GN+FiLM Vergleich.")
    _info("    Wichtig: der aktuelle model_b_onestep UNet verwendet GroupNorm; die BN-Warnung ist nur eine Kontrollprobe.")
    print()

    class _BNBlock(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.conv1 = nn.Conv1d(d, d, 1)
            self.bn1   = nn.BatchNorm1d(d)
            self.cond  = nn.Linear(4, d)
            self.conv2 = nn.Conv1d(d, d, 1)
            self.bn2   = nn.BatchNorm1d(d)
        def forward(self, x, c):
            h = self.bn1(self.conv1(x))
            h = h + self.cond(c).unsqueeze(-1)   # cond nach bn1 addiert
            return self.bn2(self.conv2(h))        # bn2 löscht conditioning mean

    class _GNFiLMBlock(nn.Module):
        def __init__(self, d):
            super().__init__()
            ng = min(4, d)
            self.conv1 = nn.Conv1d(d, d, 1)
            self.gn1   = nn.GroupNorm(ng, d, affine=False)
            self.film1 = nn.Linear(4, 2 * d)
            self.conv2 = nn.Conv1d(d, d, 1)
            self.gn2   = nn.GroupNorm(ng, d, affine=False)
            self.film2 = nn.Linear(4, 2 * d)
        def forward(self, x, c):
            h = self.gn1(self.conv1(x))
            sc, sh = self.film1(c).chunk(2, dim=1)
            h = (1 + sc.unsqueeze(-1)) * h + sh.unsqueeze(-1)
            h = self.gn2(self.conv2(h))
            sc, sh = self.film2(c).chunk(2, dim=1)
            return (1 + sc.unsqueeze(-1)) * h + sh.unsqueeze(-1)

    torch.manual_seed(1)
    d, B = 32, 16
    x_in = torch.randn(B, d, 20).to(device)
    c_in = torch.eye(B, 4, device=device) * 5.0   # stark diverse conditions

    bn_block = _BNBlock(d).to(device);     bn_block.train()
    gn_block = _GNFiLMBlock(d).to(device); gn_block.train()

    with torch.no_grad():
        out_bn = bn_block(x_in, c_in)
        out_gn = gn_block(x_in, c_in)

    cv_bn = out_bn.std(dim=0).mean().item()
    cv_gn = out_gn.std(dim=0).mean().item()
    _info(f"  BN Block:      Batch-std über {B} diverse c = {cv_bn:.4f}")
    _info(f"  GN+FiLM Block: Batch-std über {B} diverse c = {cv_gn:.4f}")
    print()

    if cv_gn > cv_bn * 1.5:
        _ok(f"GN+FiLM hat {cv_gn/max(cv_bn,1e-8):.1f}× mehr Conditioning-Sensitivität als BN in dieser Kontrollprobe.")
    else:
        _info("  BN vs GN+FiLM Unterschied bei random init nicht dramatisch — "
              "die Lücke kann während Training wachsen, wenn FiLM-Weights sich spezialisieren.")

    has_bn = has_gn = False
    conditioning_mode = getattr(M, "UNET_CFG", {}).get("conditioning_mode", "unknown")
    probe_unet = unet
    if probe_unet is None:
        try:
            from ddm.unets import UNET
            probe_unet = UNET(**M.UNET_CFG).to(device)
        except Exception as exc:
            _info(f"\n  Aktuelle UNET-Architektur konnte nicht instanziiert werden: {exc}")
    if unet is not None:
        probe_unet = unet
    if probe_unet is not None:
        has_bn = any(isinstance(m, nn.BatchNorm1d) for m in probe_unet.modules())
        has_gn = any(isinstance(m, nn.GroupNorm) for m in probe_unet.modules())
        _info(
            f"\n  Aktuelles UNET: has_BatchNorm1d={has_bn}, has_GroupNorm={has_gn}, "
            f"conditioning_mode={conditioning_mode}"
        )
        if has_bn and not has_gn:
            _bad(
                "UNET verwendet BatchNorm1d ohne GroupNorm. "
                "BN löscht additive Conditioning-Biases über den Batch. "
                "Fix: BN durch affine-free GroupNorm(num_groups=8) ersetzen + "
                "FiLM (scale+shift von concat([t_emb, cond_emb])) nach der Norm. "
                "FiLM-Linear mit zeros_ initialisieren für stabiles Training. "
                "Quelle: Dhariwal & Nichol 2021 (ADM) §3."
            )
        elif has_gn:
            _ok("UNET verwendet GroupNorm — BN-Collapse ist hier nicht das aktuelle Model-B Problem.")
            if conditioning_mode != "film":
                _info("  Wenn Conditions weiter ignoriert werden, ist der nächste Test stärkeres FiLM-Conditioning.")
            else:
                _ok("UNET ist auf FiLM-Conditioning konfiguriert — dieser Run testet direkt den stärkeren Conditioning-Pfad.")

    return {"formula_err": formula_err, "cv_bn": cv_bn, "cv_gn": cv_gn,
            "has_bn": has_bn, "has_gn": has_gn, "conditioning_mode": conditioning_mode}


# ─────────────────────────────────────────────────────────────────────────────
# Synthetische Daten
# ─────────────────────────────────────────────────────────────────────────────

def _make_synthetic(device, n=1024):
    """
    Synthetische (z_curr, z_next, c, delta_mean, delta_scale) die
    model_b_onestep Tensor-Shapes aus UNET_CFG matchen.
    Delta ist schwach mit c korreliert.
    """
    M.update_condition_dim()
    c_dim = int(M.UNET_CFG["c_dim"])
    N_dim = int(M.UNET_CFG["N_dim"])
    z_ch  = int(M.UNET_CFG["latent_channels"]) - 1

    torch.manual_seed(42); np.random.seed(42)
    z_curr     = torch.randn(n, z_ch, N_dim) * 0.3
    c_np       = np.random.randn(n, c_dim).astype(np.float32)
    c          = torch.from_numpy(c_np)
    W          = torch.from_numpy(np.random.randn(c_dim, z_ch * N_dim).astype(np.float32)) * 0.03
    delta_flat = c @ W + 0.05 * torch.randn(n, z_ch * N_dim)
    delta      = delta_flat.view(n, z_ch, N_dim)
    z_next     = z_curr + delta

    dm, ds      = M.compute_delta_normalization(z_curr.numpy(), z_next.numpy())
    delta_mean  = torch.from_numpy(dm).to(device)
    delta_scale = torch.from_numpy(ds).to(device)
    print(f"  [synthetisch] z={tuple(z_curr.shape)}, c_dim={c_dim}")
    print(f"  [synthetisch] delta_raw L2 mean/sample: {delta.flatten(1).norm(dim=1).mean():.5f}")
    return z_curr, z_next, c, delta_mean, delta_scale


def build_real_debug_prepared(device):
    """
    Build the real latent splits used by model_b_onestep, without training the DDM.

    Returns the small dict shape expected by run_all_checks(prepared=...):
      prepared["train"]["z_curr"], ["z_next"], ["c_input"], plus test and norm_stats.
    """
    import pipeline

    M.LOADING_AE = True
    prepared_raw = pipeline.prepare_data_b(step=M.STEP_COMPRESSION)

    train_traj = prepared_raw["train_trajectory"]
    val_traj = prepared_raw["val_trajectory"]
    test_traj = prepared_raw["test_trajectory"]

    n_train = max(1, int(len(train_traj["pair_curr_airfoils_np"]) * float(M.TRAIN_FRACTION) / 100.0))
    for key in list(train_traj.keys()):
        if (
            key.startswith("pair_")
            and hasattr(train_traj[key], "__len__")
            and len(train_traj[key]) == len(train_traj["pair_curr_airfoils_np"])
        ):
            train_traj[key] = train_traj[key][:n_train]

    bae_model = M.build_ae(device)
    bae_model, _, _ = M.train_or_load_ae(
        bae_model,
        np.asarray(prepared_raw["airfoils_train_np"], dtype=np.float32),
        np.asarray(prepared_raw["airfoils_val_np"], dtype=np.float32),
        device=device,
    )

    train_split = M.build_latent_split(bae_model, train_traj, device, filter_small_steps=True)
    test_split = M.build_latent_split(bae_model, test_traj, device, filter_small_steps=False)
    max_slice = int(
        max(
            np.max(train_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),
            np.max(val_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),
            np.max(test_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),
        )
    )

    condition_mean, condition_std = M.compute_condition_normalization(
        train_split["c_curr"],
        train_split["c_next"],
    )
    M.set_condition_norm_stats(condition_mean, condition_std)
    c_input = M.build_condition_inputs(
        train_split["c_curr"],
        train_split["c_next"],
        train_split["slice_curr"],
        train_split["slice_next"],
        max_slice,
        step_compressions_np=train_split.get("step_compressions"),
    )
    train_split = dict(train_split)
    train_split["c_input"] = c_input
    delta_mean, delta_scale = M.compute_delta_normalization(train_split["z_curr"], train_split["z_next"])
    alpha_mean, alpha_scale = M.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    norm_stats = {
        "condition_mean": condition_mean,
        "condition_std": condition_std,
        "delta_mean": delta_mean,
        "delta_scale": delta_scale,
        "alpha_mean": alpha_mean,
        "alpha_scale": alpha_scale,
        "max_slice": max_slice,
    }

    print(
        "\n  Echte Model-B Daten vorbereitet: "
        f"pairs={len(train_split['z_curr'])}, z={train_split['z_curr'].shape[1:]}, "
        f"c_dim={train_split['c_input'].shape[1]}, condition_preset={M.CONDITION_PRESET}"
    )
    return {
        "train": train_split,
        "test": test_split,
        "norm_stats": norm_stats,
        "bae_model": bae_model,
        "test_trajectory": test_traj,
    }


def load_real_ddm_checkpoint(device, prepared=None):
    from ddm.unets import UNET

    M.update_condition_dim()
    M.refresh_checkpoint_paths()
    if not M.DDM_STATE_PATH.exists():
        raise FileNotFoundError(
            f"DDM checkpoint fehlt fuer die aktive Konfiguration: {M.DDM_STATE_PATH}"
        )
    unet = UNET(**M.UNET_CFG).to(device)
    unet.load_state_dict(torch.load(M.DDM_STATE_PATH, map_location=device))
    unet.eval()
    print(f"Loading model_b_onestep DDM checkpoint: {M.DDM_STATE_PATH}")
    warm_mlp = None
    if getattr(M, "USE_WARM_START", False):
        if prepared is None:
            raise ValueError("USE_WARM_START=True requires prepared real data when loading the DDM.")
        if M.WARM_START_STATE_PATH is None or not M.WARM_START_STATE_PATH.exists():
            raise FileNotFoundError(
                "WarmStartMLP checkpoint fehlt fuer die aktive Konfiguration: "
                f"{M.WARM_START_STATE_PATH}"
            )
        z_flat_dim = int(np.prod(np.asarray(prepared["train"]["z_curr"]).shape[1:]))
        warm_mlp = M.WarmStartMLP(
            z_flat_dim,
            int(M.UNET_CFG["c_dim"]),
            int(M.WARM_START_HIDDEN),
        ).to(device)
        warm_mlp.load_state_dict(torch.load(M.WARM_START_STATE_PATH, map_location=device))
        warm_mlp.eval()
        print(f"Loading model_b_onestep WarmStartMLP checkpoint: {M.WARM_START_STATE_PATH}")
    return unet, warm_mlp


# ─────────────────────────────────────────────────────────────────────────────
# Hauptfunktion
# ─────────────────────────────────────────────────────────────────────────────

def run_all_checks(prepared=None, unet=None, warm_mlp=None) -> dict:
    """
    Führt alle Diagnostic-Checks aus.

    Args
    ----
    prepared : dict | None
        Dict von pipeline.py (echte Daten). Benötigte Keys:
          prepared["train"]["z_curr"], ["z_next"], ["c_input"]
        Wenn None → synthetische Daten.
    unet : nn.Module | None
        Geladenes UNET. Checks 4a, 5, 6b brauchen es; andere laufen ohne.
    warm_mlp : nn.Module | None
        Geladener WarmStartMLP fuer konfigurierte Warm-Start-Inferenz.
    """
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    sampler = BaselineSampler_AoA(**M.SAMPLER_CFG)

    print(f"\n{'#'*70}")
    print(f"  model_b_onestep — DIAGNOSTIC SUITE")
    print(f"  device={device}  T={sampler.T}  noise_std_x={sampler.noise_std_x}")
    print(f"{'#'*70}")

    if prepared is not None:
        tr          = prepared["train"]
        z_curr_np   = np.asarray(tr["z_curr"],   dtype=np.float32)
        z_next_np   = np.asarray(tr["z_next"],   dtype=np.float32)
        c_np        = np.asarray(tr["c_input"],  dtype=np.float32)
        dm, ds      = M.compute_delta_normalization(z_curr_np, z_next_np)
        z_curr      = torch.from_numpy(z_curr_np)
        z_next      = torch.from_numpy(z_next_np)
        c           = torch.from_numpy(c_np)
        delta_mean  = torch.from_numpy(dm).to(device)
        delta_scale = torch.from_numpy(ds).to(device)
        print(f"\n  Echte Daten: {z_curr.shape[0]} Pairs, z={tuple(z_curr.shape[1:])}, c_dim={c.shape[1]}")
    else:
        print("\n  Kein prepared dict → verwende synthetische Daten.")
        z_curr, z_next, c, delta_mean, delta_scale = _make_synthetic(device)

    N   = min(4096, z_curr.shape[0])
    idx = torch.randperm(z_curr.shape[0])[:N]
    z_curr, z_next, c = z_curr[idx], z_next[idx], c[idx]

    results = {}
    results["schedule"]    = check_schedule(sampler)
    N2 = min(2048, N)
    results["regressor"]   = check_delta_regressor(
        z_curr[:N2], z_next[:N2], c[:N2], delta_mean, delta_scale,
        device, n_epochs=60, batch_size=128)
    N3 = min(1024, N)
    results["eps_vs_x0"]   = check_eps_vs_x0(
        z_curr[:N3], z_next[:N3], c[:N3], delta_mean, delta_scale,
        sampler, device, n_epochs=50)
    results["loss_punishment"] = check_loss_punishment(
        z_curr[:N2], z_next[:N2], delta_mean, delta_scale,
        sampler, device, n_samples=N2)
    results["conditioning"]= check_conditioning(
        z_curr, z_next, c, delta_mean, delta_scale, sampler, unet, device)
    results["round_trip"]  = check_round_trip(
        z_curr, z_next, c, delta_mean, delta_scale, sampler, unet, device, warm_mlp=warm_mlp)
    results["ddpm"]        = check_ddpm_formula_and_bn(sampler, unet, device)
    if unet is not None and prepared is not None and "test" in prepared and "norm_stats" in prepared:
        test_split = prepared["test"]
        test_loader = M.make_loader(
            test_split,
            shuffle=False,
            batch_size=min(512, len(test_split["z_curr"])),
            max_slice=int(prepared["norm_stats"]["max_slice"]),
        )
        results["fixed_t_trained_ddm"] = M.evaluate_fixed_t_denoising(
            unet=unet,
            sampler=sampler,
            loader=test_loader,
            norm_stats=prepared["norm_stats"],
            device=device,
            max_samples=len(test_split["z_curr"]),
        )
        M.print_fixed_t_denoising_audit(results["fixed_t_trained_ddm"])
        results["terminal_prior_robustness"] = M.evaluate_terminal_prior_robustness(
            unet=unet,
            sampler=sampler,
            loader=test_loader,
            norm_stats=prepared["norm_stats"],
            device=device,
            seeds=tuple(M.SEED + i for i in range(5)),
            max_samples=len(test_split["z_curr"]),
        )
        _hdr("8 · Paired Terminal Prior Robustness")
        M.print_terminal_prior_robustness(results["terminal_prior_robustness"])
        if M.PRED_MODE == "x0" and "bae_model" in prepared and "test_trajectory" in prepared:
            M.set_seed(M.SEED)
            pair_indices = np.arange(len(prepared["test_trajectory"]["pair_curr_airfoils_np"]), dtype=np.int64)
            terminal_rows, _ = M.evaluate_pair_indices(
                bae_model=prepared["bae_model"],
                unet=unet,
                sampler=sampler,
                trajectory=prepared["test_trajectory"],
                norm_stats=prepared["norm_stats"],
                device=device,
                pair_indices=pair_indices,
                sampling_mode="terminal_x0",
            )
            results["terminal_x0_one_shot"] = {
                "summary": M.summarize_one_step_metrics(terminal_rows, total_requested_pairs=len(pair_indices)),
                "phase_breakdown": M.compute_phase_a_breakdown(terminal_rows),
            }
            _hdr("7 · Terminal x0 One-Shot From Random Prior")
            _info("Ein terminaler UNet-x0-Call; keine iterative Reverse-Kette.")
            phases = results["terminal_x0_one_shot"]["phase_breakdown"].get("by_slice_bucket", {})
            print(
                f"\n  {'phase':>8}  {'n':>4}  {'cos':>7}  {'mag_med':>8}  "
                f"{'mag_filt':>8}  {'close_raw':>9}  {'close_ae':>8}  {'close_z':>8}  "
                f"{'xy_rmse':>8}  {'thick_over':>10}"
            )
            print(f"  {'-' * 105}")
            for bucket, metrics in phases.items():
                if metrics.get("n", 0):
                    print(
                        f"  {bucket:>8}  {metrics['n']:>4}  {metrics['cos_mean']:>+7.3f}  "
                        f"{metrics['mag_ratio_raw_median']:>8.2f}  {metrics['mag_ratio_raw_filtered_mean']:>8.2f}  "
                        f"{metrics['closer_raw_xy_frac']:>9.2f}  {metrics['closer_ae_xy_frac']:>8.2f}  "
                        f"{metrics['closer_latent_frac']:>8.2f}  {metrics['xy_rmse']:>8.4f}  "
                        f"{metrics['thick_overshoot_mean']:>+10.4f}"
                    )
            _info(
                "close_raw nutzt das echte Daten-Airfoil; close_ae entfernt den AE-Rekonstruktionsboden; "
                "close_z misst den Latentraum wie der Fixed-t-Audit."
            )
            ensemble_rows, _ = M.evaluate_pair_indices(
                bae_model=prepared["bae_model"],
                unet=unet,
                sampler=sampler,
                trajectory=prepared["test_trajectory"],
                norm_stats=prepared["norm_stats"],
                device=device,
                pair_indices=pair_indices,
                sampling_mode="terminal_x0_ensemble",
                terminal_ensemble_seeds=tuple(M.SEED + i for i in range(5)),
            )
            results["terminal_x0_ensemble"] = {
                "summary": M.summarize_one_step_metrics(ensemble_rows, total_requested_pairs=len(pair_indices)),
                "phase_breakdown": M.compute_phase_a_breakdown(ensemble_rows),
            }
            _hdr("9 · Terminal x0 Ensemble From 5 Random Priors")
            _info("Mittelwert von fünf terminalen UNet-x0-Calls; keine iterative Reverse-Kette.")
            phases = results["terminal_x0_ensemble"]["phase_breakdown"].get("by_slice_bucket", {})
            print(
                f"\n  {'phase':>8}  {'n':>4}  {'cos':>7}  {'mag_med':>8}  "
                f"{'mag_filt':>8}  {'close_raw':>9}  {'close_ae':>8}  {'close_z':>8}  "
                f"{'xy_rmse':>8}  {'thick_over':>10}"
            )
            print(f"  {'-' * 105}")
            for bucket, metrics in phases.items():
                if metrics.get("n", 0):
                    print(
                        f"  {bucket:>8}  {metrics['n']:>4}  {metrics['cos_mean']:>+7.3f}  "
                        f"{metrics['mag_ratio_raw_median']:>8.2f}  {metrics['mag_ratio_raw_filtered_mean']:>8.2f}  "
                        f"{metrics['closer_raw_xy_frac']:>9.2f}  {metrics['closer_ae_xy_frac']:>8.2f}  "
                        f"{metrics['closer_latent_frac']:>8.2f}  {metrics['xy_rmse']:>8.4f}  "
                        f"{metrics['thick_overshoot_mean']:>+10.4f}"
                    )
            _info(
                "Nur eine deutliche Verbesserung von close_z und close_ae/raw wuerde "
                "Ensemble-Inferenz als naechsten Hebel rechtfertigen."
            )
            if warm_mlp is not None:
                warm_only_rows, _ = M.evaluate_pair_indices(
                    bae_model=prepared["bae_model"],
                    unet=unet,
                    sampler=sampler,
                    trajectory=prepared["test_trajectory"],
                    norm_stats=prepared["norm_stats"],
                    device=device,
                    pair_indices=pair_indices,
                    sampling_mode="warm_start_mlp",
                    warm_mlp=warm_mlp,
                )
                warm_ddm_rows, _ = M.evaluate_pair_indices(
                    bae_model=prepared["bae_model"],
                    unet=unet,
                    sampler=sampler,
                    trajectory=prepared["test_trajectory"],
                    norm_stats=prepared["norm_stats"],
                    device=device,
                    pair_indices=pair_indices,
                    sampling_mode="reverse_chain",
                    warm_mlp=warm_mlp,
                )
                results["warm_start_ablation"] = {
                    "mlp_alone": {
                        "summary": M.summarize_one_step_metrics(warm_only_rows, total_requested_pairs=len(pair_indices)),
                        "phase_breakdown": M.compute_phase_a_breakdown(warm_only_rows),
                    },
                    "ddm_refined": {
                        "summary": M.summarize_one_step_metrics(warm_ddm_rows, total_requested_pairs=len(pair_indices)),
                        "phase_breakdown": M.compute_phase_a_breakdown(warm_ddm_rows),
                    },
                }
                _hdr("10 · WarmStartMLP Alone vs Warm-Start DDM")
                _info(
                    "Gleiche Testpaare: der erste Lauf ist nur die Initialisierung; "
                    "der zweite laesst das DDM daraus den Reverse-Prozess ausfuehren."
                )
                print(
                    f"\n  {'model':>14}  {'phase':>8}  {'n':>4}  {'cos':>7}  {'mag_filt':>8}  "
                    f"{'close_raw':>9}  {'close_ae':>8}  {'close_z':>8}  {'xy_rmse':>8}"
                )
                print(f"  {'-' * 86}")
                for label, key in (("MLP only", "mlp_alone"), ("MLP + DDM", "ddm_refined")):
                    phases = results["warm_start_ablation"][key]["phase_breakdown"].get("by_slice_bucket", {})
                    for bucket, metrics in phases.items():
                        if metrics.get("n", 0):
                            print(
                                f"  {label:>14}  {bucket:>8}  {metrics['n']:>4}  {metrics['cos_mean']:>+7.3f}  "
                                f"{metrics['mag_ratio_raw_filtered_mean']:>8.2f}  "
                                f"{metrics['closer_raw_xy_frac']:>9.2f}  {metrics['closer_ae_xy_frac']:>8.2f}  "
                                f"{metrics['closer_latent_frac']:>8.2f}  {metrics['xy_rmse']:>8.4f}"
                            )
                _info(
                    "Der Warm-Start-Pfad ist wissenschaftlich nur dann ein DDM-Gewinn, "
                    "wenn MLP + DDM die MLP-only-Baseline auf Held-out-Daten verbessert."
                )
            results["holdout_direct_delta"] = check_holdout_direct_regressor(prepared, device)

    _hdr("FERTIG — alle Checks abgeschlossen")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run model_b_onestep diagnostics.")
    parser.add_argument(
        "--real",
        action="store_true",
        help="Build the real Model-B latent train split instead of using synthetic data.",
    )
    parser.add_argument(
        "--load-ddm",
        action="store_true",
        help="Load the checkpoint for the active Model-B variant and run fixed-t diagnostics (requires --real).",
    )
    args = parser.parse_args()
    if args.load_ddm and not args.real:
        parser.error("--load-ddm requires --real so checkpoint metrics use real latent pairs.")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prepared = build_real_debug_prepared(dev) if args.real else None
    if args.load_ddm:
        unet, warm_mlp = load_real_ddm_checkpoint(dev, prepared=prepared)
    else:
        unet, warm_mlp = None, None
    run_all_checks(prepared=prepared, unet=unet, warm_mlp=warm_mlp)
