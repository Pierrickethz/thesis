"""
evaluate_cfd.py — Post-training CFD evaluation via EngiBench ADflow.

For each trained model run (regime × seed × model), generates airfoils for
N_CFD_CASES fixed test cases and evaluates them with EngiBench's RANS solver.

Run on Euler cluster (Apptainer auto-detected by EngiBench):
    cd my_code/intermediate_model/dataefficiency
    python evaluate_cfd.py                           # all regimes/seeds/models
    python evaluate_cfd.py --regime 100 --seed 1     # single run
    python evaluate_cfd.py --regime full --seed 2 --model a
    python evaluate_cfd.py --plot-only               # regenerate plots from cached results
    python evaluate_cfd.py --skip-cfd                # generate airfoils only (no CFD, for testing)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# ── Paths ────────────────────────────────────────────────────────────────────────

SCRIPT_DIR           = Path(__file__).resolve().parent
INTERMEDIATE_DIR     = SCRIPT_DIR.parent
ENGIBENCH_DIR        = INTERMEDIATE_DIR / "EngiBench-main"
OUTPUT_DIR           = SCRIPT_DIR / "outputs"
RUNS_DIR             = OUTPUT_DIR / "runs"
CFD_DIR              = OUTPUT_DIR / "cfd"
FIXED_CASES_PATH     = CFD_DIR / "fixed_cases.npz"
RESULTS_DIR          = CFD_DIR / "results"
WORKSPACE_DIR        = CFD_DIR / "engibench_workspace"   # EngiBench base_directory

for _p in [str(INTERMEDIATE_DIR), str(ENGIBENCH_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ── Experiment config ────────────────────────────────────────────────────────────

REGIME_SIZES: list[int | str] = ["full", 700, 500, 300, 200, 100, 50]
SEEDS                         = [1, 2, 3]
N_CFD_CASES                   = 10   # always same 10 test cases across all runs

MODEL_LABELS = {
    "model_a": "Model A (Direct)",
    "model_b": "Model B (Trajectory)",
}
MODEL_STYLES = {
    "model_a": {"color": "#ff7f0e", "marker": "o"},   # orange / circle
    "model_b": {"color": "#1f77b4", "marker": "s"},   # blue   / square
}


def regime_label(regime: int | str) -> str:
    return "full" if regime == "full" else str(int(regime))


# ── Fixed test cases (created once, reused for all runs) ─────────────────────────

def load_or_create_fixed_cases() -> dict:
    """Load (or create once) the N_CFD_CASES fixed test cases for CFD evaluation.

    Cases are drawn from model_a's test split.  The same case_nums are used for
    both model_a and model_b so comparisons are fair.
    """
    if FIXED_CASES_PATH.exists():
        data = np.load(FIXED_CASES_PATH, allow_pickle=True)
        cases = {k: data[k] for k in data.files}
        print(f"[cfd_eval] Loaded {len(cases['case_nums'])} fixed cases from {FIXED_CASES_PATH}")
        return cases

    from model_a_newAE_kopie import pipeline as pipe_a
    prepared = pipe_a.prepare_data_a()

    n = min(N_CFD_CASES, len(prepared["case_nums_test_np"]))
    idx = np.arange(n, dtype=np.int64)

    # c_test_np columns: [mach, reynolds, cl_target, area_min]
    cases = {
        "case_nums":       np.asarray(prepared["case_nums_test_np"],       dtype=np.int64)[idx],
        "init_airfoils":   np.asarray(prepared["init_airfoils_test_np"],   dtype=np.float32)[idx],
        "target_airfoils": np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)[idx],
        "c":               np.asarray(prepared["c_test_np"],               dtype=np.float32)[idx],
        "alpha":           np.asarray(prepared["alpha_test_np"],           dtype=np.float32)[idx],
    }

    CFD_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(FIXED_CASES_PATH, **cases)

    info = {
        "n_cases":    int(n),
        "case_nums":  cases["case_nums"].tolist(),
        "c_columns":  ["mach", "reynolds", "cl_target", "area_min"],
        "description": f"Fixed {n} test cases for CFD evaluation (always same subset).",
    }
    with (CFD_DIR / "fixed_cases_info.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"[cfd_eval] Created fixed cases: {cases['case_nums'].tolist()}")
    return cases


# ── Model A: encode → sample → decode ────────────────────────────────────────────

def generate_with_model_a(
    run_dir: Path,
    cases: dict,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (gen_xy, gen_alpha) arrays of shape (N, 2, 192) and (N, 1).

    Loads AE + DDM checkpoints from run_dir and performs a standalone
    generation pass for the fixed test cases.
    """
    import torch
    from model_a_newAE_kopie import model as mod_a

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ae_path   = mod_a.AE_STATE_PATH                                     # shared AE
    ddm_path  = run_dir / "checkpoint_ddm" / "ddm_unet_state_dict.pt"
    stats_path = run_dir / "checkpoint_ddm" / "ddm_stats.pt"

    for p, name in [(ae_path, "AE checkpoint"),
                    (ddm_path, "DDM checkpoint"),
                    (stats_path, "DDM stats")]:
        if not p.exists():
            print(f"[cfd_eval] model_a: {name} not found: {p}")
            return None

    try:
        # Load DDM stats and restore global normalization constants
        ddm_stats = torch.load(stats_path, map_location="cpu", weights_only=False)
        if isinstance(ddm_stats, dict):
            if "params_mean_std" in ddm_stats:
                m, s = ddm_stats["params_mean_std"]
                mod_a.PARAMS_MEAN_STD = (np.asarray(m, dtype=np.float32),
                                         np.asarray(s, dtype=np.float32))
            if "aoas_mean_std" in ddm_stats:
                v = ddm_stats["aoas_mean_std"]
                mod_a.AOAS_MEAN_STD = (float(v[0]), float(v[1]))
        latent_mean_std = mod_a.latent_mean_std_from_ddm_stats(ddm_stats)

        # Build + load AE
        bae = mod_a.build_ae().to(device)
        bae.load_state_dict(torch.load(ae_path, map_location=device, weights_only=False))
        bae.eval()

        # Build + load DDM UNet
        unet = mod_a.build_unet().to(device)
        unet.load_state_dict(torch.load(ddm_path, map_location=device, weights_only=False))
        unet.eval()

        sampler = mod_a.build_sampler()

        init_xy  = np.asarray(cases["init_airfoils"], dtype=np.float32)
        c_np     = np.asarray(cases["c"],             dtype=np.float32)
        alpha_np = np.asarray(cases["alpha"],         dtype=np.float32).reshape(-1, 1)
        c_scaled = mod_a.normalize_with_stats(c_np, mod_a.PARAMS_MEAN_STD)

        with torch.no_grad():
            bae.change_auto_batch(True)
            init_t   = torch.from_numpy(init_xy).to(device)
            c_t      = torch.from_numpy(c_scaled).to(device)
            alpha_t  = torch.from_numpy(alpha_np).to(device)

            z_init = bae.encode(init_t, return_z=True, normalize_output=False, scale_input=True)
            if latent_mean_std is not None:
                z_init_model = torch.from_numpy(
                    mod_a.normalize_latents_np(z_init.cpu().numpy(), latent_mean_std)
                ).to(device)
            else:
                z_init_model = z_init

            noise_x     = torch.randn_like(z_init_model)
            noise_alpha = torch.randn_like(alpha_t)

            gen_z_model, alpha_scaled = sampler.sample_airfoil(
                unet, noise_x, noise_alpha, c_t, z_init_model, T=sampler.T
            )
            gen_z   = mod_a.denormalize_latents_tensor(gen_z_model, latent_mean_std)
            gen_xy_t, _, _ = bae.decode_z(
                gen_z, z_ae_mode=False, denormalize_output=True, normalized_data=False
            )
            alpha_pred_t = mod_a.denormalize_tensor_with_stats(alpha_scaled, mod_a.AOAS_MEAN_STD)

        gen_xy_np    = gen_xy_t.cpu().numpy().astype(np.float32)       # (N, 2, 192)
        gen_alpha_np = alpha_pred_t.cpu().numpy().astype(np.float32)   # (N, 1)
        return gen_xy_np, gen_alpha_np

    except Exception:
        import traceback
        print(f"[cfd_eval] model_a generation failed:")
        traceback.print_exc()
        return None


# ── Model B: recompute norm_stats + rollout ──────────────────────────────────────

def generate_with_model_b(
    run_dir: Path,
    train_case_nums: np.ndarray,
    fixed_case_nums: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (gen_xy, gen_alpha) via rollout for model_b.

    norm_stats are recomputed from the training split (same case_nums as during
    training) because model_b does not persist them to disk.
    """
    import torch
    from model_b_newAE_kopie import model  as mod_b
    from model_b_newAE_kopie import pipeline as pipe_b

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Locate DDM checkpoint (filename contains the variant tag hash)
    ckpt_dir  = run_dir / "checkpoint_ddm"
    ddm_files = sorted(ckpt_dir.glob("ddm_model_b_*_unet_state_dict.pt"))
    if not ddm_files:
        print(f"[cfd_eval] model_b: no DDM checkpoint in {ckpt_dir}")
        return None
    ddm_path = ddm_files[-1]

    try:
        # Load shared AE (same as model_a's AE)
        ae_path = mod_b.AE_STATE_PATH
        if not ae_path.exists():
            ae_path = mod_b.MODEL_A_AE_STATE_PATH
        if not ae_path.exists():
            print(f"[cfd_eval] model_b: AE checkpoint not found")
            return None

        bae = mod_b.build_ae(device)
        bae.load_state_dict(torch.load(ae_path, map_location=device, weights_only=False))
        bae.eval()

        # Reload training trajectory subsetted to the same case_nums as the trained model
        print(f"[cfd_eval] model_b: recomputing norm_stats "
              f"(train_cases={len(train_case_nums)})…")
        prepared_b = pipe_b.prepare_data_b(step=5)
        train_traj = pipe_b._subset_trajectory_cases(
            prepared_b["train_trajectory"], train_case_nums
        )
        test_traj = pipe_b._subset_trajectory_cases(
            prepared_b["test_trajectory"], fixed_case_nums
        )

        # Recompute norm_stats — mirrors model_b.main() exactly
        train_split = mod_b.build_latent_split(bae, train_traj, device, filter_small_steps=True)
        _sl = np.asarray([1], dtype=np.int64)
        max_slice = int(max(
            np.max(train_traj.get("pair_slice_next_np", _sl)),
            np.max(prepared_b["val_trajectory"].get("pair_slice_next_np", _sl)),
            np.max(prepared_b["test_trajectory"].get("pair_slice_next_np", _sl)),
        ))

        cond_mean, cond_std = mod_b.compute_condition_normalization(
            train_split["c_curr"], train_split["c_next"]
        )
        mod_b.set_condition_norm_stats(cond_mean, cond_std)

        delta_mean,  delta_scale  = mod_b.compute_delta_normalization(
            train_split["z_curr"], train_split["z_next"]
        )
        alpha_mean,  alpha_scale  = mod_b.compute_alpha_normalization(
            train_split["alpha_curr"], train_split["alpha_next"]
        )
        alpha_d_mean, alpha_d_scale = mod_b.compute_alpha_delta_normalization(
            train_split["alpha_curr"], train_split["alpha_next"]
        )
        norm_stats = {
            "condition_mean":   cond_mean,
            "condition_std":    cond_std,
            "delta_mean":       delta_mean,
            "delta_scale":      delta_scale,
            "alpha_mean":       alpha_mean,
            "alpha_scale":      alpha_scale,
            "alpha_delta_mean": alpha_d_mean,
            "alpha_delta_scale": alpha_d_scale,
            "max_slice":        max_slice,
        }

        # Build + load DDM
        unet = mod_b.build_unet_from_cfg(device)
        unet.load_state_dict(torch.load(ddm_path, map_location=device, weights_only=False))
        unet.eval()

        sampler = mod_b.BaselineSampler_AoA(**mod_b.SAMPLER_CFG)

        # Rollout using the configured geometry sampler
        gen_xy, _, gen_alpha = mod_b.rollout_cases(
            bae_model=bae,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            seed=42,
            geometry_sampling_mode=mod_b.ROLLOUT_GEOMETRY_SAMPLING_MODE,
            geometry_delta_gain=mod_b.ROLLOUT_GEOMETRY_DELTA_GAIN,
            ddim_steps=mod_b.ROLLOUT_GEOMETRY_DDIM_STEPS,
        )
        return (
            np.asarray(gen_xy,   dtype=np.float32),    # (N, 2, 192)
            np.asarray(gen_alpha, dtype=np.float32),   # (N, 1)
        )

    except Exception:
        import traceback
        print(f"[cfd_eval] model_b generation failed:")
        traceback.print_exc()
        return None


# ── CFD simulation via EngiBench ─────────────────────────────────────────────────

def _simulate_one(
    gen_xy: np.ndarray,
    alpha_deg: float,
    mach: float,
    reynolds: float,
    cl_target: float,
    problem,
    seed: int,
) -> dict:
    """Run one EngiBench RANS simulation. Returns a metrics dict (empty on failure)."""
    alpha_clipped = float(np.clip(alpha_deg, 0.0, 10.0))
    try:
        problem.reset(seed=seed)
        design = {
            "coords": np.asarray(gen_xy, dtype=np.float32),
            "angle_of_attack": alpha_clipped,
        }
        config = {"mach": float(mach), "reynolds": float(reynolds)}
        t0 = time.time()
        result = problem.simulate(design, config=config, mpicores=4)
        elapsed = time.time() - t0
        cd, cl = float(result[0]), float(result[1])
        return {
            "cd": cd,
            "cl": cl,
            "cl_target": float(cl_target),
            "cl_violation": abs(cl - cl_target),
            "alpha_used_deg": alpha_clipped,
            "sim_time_s": round(elapsed, 1),
            "ok": True,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}


def run_cfd_batch(
    gen_xy_np: np.ndarray,
    gen_alpha_np: np.ndarray,
    cases: dict,
    workspace_dir: Path,
) -> list[dict]:
    """Run CFD for all N generated airfoils. Returns list of per-airfoil result dicts."""
    from engibench.problems.airfoil.v0 import Airfoil

    workspace_dir.mkdir(parents=True, exist_ok=True)
    problem = Airfoil(base_directory=str(workspace_dir))

    c_np = np.asarray(cases["c"], dtype=np.float32)   # (N, 4): mach, reynolds, cl_target, area_min
    n    = len(gen_xy_np)
    results = []

    for i in range(n):
        mach      = float(c_np[i, 0])
        reynolds  = float(c_np[i, 1])
        cl_target = float(c_np[i, 2])
        alpha_deg = float(np.asarray(gen_alpha_np[i]).ravel()[0])
        case_num  = int(np.asarray(cases["case_nums"]).ravel()[i])

        print(f"[cfd_eval]   [{i+1}/{n}] case={case_num} "
              f"mach={mach:.2f} Re={reynolds:.1e} "
              f"cl_target={cl_target:.3f} alpha={alpha_deg:.2f}°", flush=True)

        r = _simulate_one(gen_xy_np[i], alpha_deg, mach, reynolds, cl_target,
                          problem, seed=1000 + i)
        if r.get("ok"):
            print(f"              → cd={r['cd']:.5f}  cl={r['cl']:.4f}  "
                  f"cl_viol={r['cl_violation']:.4f}  t={r['sim_time_s']:.0f}s")
        else:
            print(f"              → FAILED: {r.get('error', '?')}")
        results.append(r)

    return results


# ── Per-run evaluation ───────────────────────────────────────────────────────────

def evaluate_run(
    regime: int | str,
    seed: int,
    model: str,
    cases: dict,
    skip_cfd: bool = False,
    force: bool = False,
) -> dict | None:
    """Evaluate one trained run. Caches result to RESULTS_DIR. Returns payload dict."""
    lbl      = regime_label(regime)
    run_dir  = RUNS_DIR / f"train{lbl}_seed{seed}" / f"model_{model}"
    out_path = RESULTS_DIR / f"cfd_{lbl}_seed{seed}_model_{model}.json"

    if not force and out_path.exists():
        print(f"[cfd_eval] cached  regime={lbl} seed={seed} model_{model}")
        with out_path.open(encoding="utf-8") as f:
            return json.load(f)

    if not run_dir.exists():
        print(f"[cfd_eval] skip   regime={lbl} seed={seed} model_{model} — run_dir missing")
        return None

    print(f"\n[cfd_eval] ── regime={lbl}  seed={seed}  model_{model} ──", flush=True)

    # For model_b we need the training case_nums to recompute norm_stats
    train_case_nums = _load_train_case_nums(lbl, seed)

    fixed_case_nums = np.asarray(cases["case_nums"], dtype=np.int64)

    # ─ Generate airfoils ─
    if model == "a":
        gen_result = generate_with_model_a(run_dir, cases)
    else:
        if train_case_nums is None:
            print(f"[cfd_eval] model_b: train_case_nums not found — cannot recompute norm_stats")
            return None
        gen_result = generate_with_model_b(run_dir, train_case_nums, fixed_case_nums)

    if gen_result is None:
        return None
    gen_xy_np, gen_alpha_np = gen_result

    # ─ CFD simulation (or skip) ─
    if skip_cfd:
        payload = {
            "regime": lbl, "seed": seed, "model": f"model_{model}",
            "n_generated": int(len(gen_xy_np)),
            "cfd_results": [], "skip_cfd": True,
            "cd_mean": None, "cd_std": None,
            "cl_violation_mean": None, "cl_violation_std": None,
        }
    else:
        ws_dir = WORKSPACE_DIR / f"{lbl}_seed{seed}_model_{model}"
        cfd_results = run_cfd_batch(gen_xy_np, gen_alpha_np, cases, ws_dir)

        ok_results = [r for r in cfd_results if r.get("ok")]
        cd_vals  = [r["cd"]           for r in ok_results]
        clv_vals = [r["cl_violation"] for r in ok_results]
        payload = {
            "regime": lbl, "seed": seed, "model": f"model_{model}",
            "n_generated":       int(len(gen_xy_np)),
            "n_ok":              int(len(ok_results)),
            "cfd_results":       cfd_results,
            "cd_mean":           float(np.mean(cd_vals))          if cd_vals  else None,
            "cd_std":            float(np.std(cd_vals,  ddof=1))  if len(cd_vals)  > 1 else 0.0,
            "cl_violation_mean": float(np.mean(clv_vals))         if clv_vals else None,
            "cl_violation_std":  float(np.std(clv_vals, ddof=1))  if len(clv_vals) > 1 else 0.0,
        }
        print(f"[cfd_eval] done  regime={lbl} seed={seed} model_{model} | "
              f"n_ok={len(ok_results)}/{len(gen_xy_np)} | "
              f"cd_mean={payload['cd_mean']:.5f}" if payload["cd_mean"] else "cd_mean=n/a")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def _load_train_case_nums(regime_lbl: str, seed: int) -> np.ndarray | None:
    """Read train_case_nums for a specific regime/seed from the stored regime summary."""
    summary_path = OUTPUT_DIR / f"metric_summary_{regime_lbl}.json"
    if not summary_path.exists():
        return None
    try:
        with summary_path.open(encoding="utf-8") as f:
            rs = json.load(f)
        seed_key = f"seed_{seed}"
        raw = rs.get("seeds", {}).get(seed_key, {}).get("train_case_nums")
        return np.asarray(raw, dtype=np.int64) if raw is not None else None
    except Exception:
        return None


# ── Plotting ─────────────────────────────────────────────────────────────────────

def collect_results() -> list[dict]:
    if not RESULTS_DIR.exists():
        return []
    rows = []
    for p in sorted(RESULTS_DIR.glob("cfd_*.json")):
        try:
            with p.open(encoding="utf-8") as f:
                rows.append(json.load(f))
        except Exception:
            pass
    return rows


def _n_train_for_label(lbl: str, n_full: int) -> int:
    return n_full if lbl == "full" else int(lbl)


def _apply_paper_style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "#e8e8e8",
        "axes.grid":        True,
        "grid.color":       "white",
        "grid.linewidth":   1.2,
        "grid.alpha":       1.0,
        "axes.axisbelow":   True,
        "axes.spines.top":  False,
        "axes.spines.right": False,
        "font.size":        11,
        "axes.labelsize":   12,
        "axes.titlesize":   12,
        "legend.fontsize":  10,
    })


def plot_cfd_curves(all_results: list[dict]) -> None:
    """Generate CFD metric plots (cd and cl_violation vs dataset size)."""
    import matplotlib.pyplot as plt

    if not all_results:
        print("[cfd_eval] No CFD results to plot.")
        return

    # Determine full-regime n_train
    try:
        from model_a_newAE_kopie import pipeline as pipe_a
        n_full = int(len(np.unique(pipe_a.prepare_data_a()["case_nums_train_np"])))
    except Exception:
        n_full = 748  # fallback

    # Group results: (model, regime_lbl) → lists of per-seed means
    from collections import defaultdict
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: {"cd": [], "cl_violation": []}
    )
    for r in all_results:
        if r.get("skip_cfd"):
            continue
        model_key = r["model"]                        # "model_a" or "model_b"
        lbl       = r["regime"]
        for metric in ["cd", "cl_violation"]:
            key    = f"{metric}_mean"
            val    = r.get(key)
            if val is not None and math.isfinite(val):
                grouped[(model_key, lbl)][metric].append(val)

    # Aggregate to mean±std per (model, n_train)
    agg: dict[str, dict[int, dict[str, float]]] = {
        "model_a": {}, "model_b": {},
    }
    for (model_key, lbl), vals_by_metric in grouped.items():
        n_train = _n_train_for_label(lbl, n_full)
        if model_key not in agg:
            continue
        for metric, vals in vals_by_metric.items():
            if not vals:
                continue
            agg[model_key].setdefault(metric, {})[n_train] = {
                "mean": float(np.mean(vals)),
                "std":  float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n":    len(vals),
            }

    def _make_plot(metric: str, ylabel: str, title: str, fname: str, log_scale: bool = False):
        _apply_paper_style()
        fig, ax = plt.subplots(figsize=(8.0, 5.2))
        any_data = False

        for model_key in ["model_a", "model_b"]:
            data = agg.get(model_key, {}).get(metric, {})
            if not data:
                continue
            x_sorted = sorted(data.keys())
            x    = np.array(x_sorted, dtype=np.float64)
            y    = np.array([data[k]["mean"] for k in x_sorted], dtype=np.float64)
            yerr = np.array([data[k]["std"]  for k in x_sorted], dtype=np.float64)
            style = MODEL_STYLES.get(model_key, {})
            ax.errorbar(
                x, y, yerr=yerr,
                marker=style.get("marker", "o"),
                color=style.get("color"),
                linewidth=2.0, markersize=7,
                capsize=4, capthick=1.5, elinewidth=1.2,
                label=MODEL_LABELS.get(model_key, model_key),
            )
            any_data = True

        if not any_data:
            plt.close(fig)
            return

        xticks = sorted({_n_train_for_label(r["regime"], n_full)
                         for r in all_results if not r.get("skip_cfd")})
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(t) for t in xticks])
        if log_scale:
            ax.set_yscale("log")
        ax.set_xlabel("Dataset Size (training optimization runs)", labelpad=6)
        ax.set_ylabel(ylabel, labelpad=6)
        ax.set_title(title)
        ax.legend(loc="upper right", framealpha=0.9)
        CFD_DIR.mkdir(parents=True, exist_ok=True)
        out_path = CFD_DIR / fname
        fig.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[cfd_eval] wrote {out_path}")

    _make_plot(
        "cd",
        ylabel="Drag Coefficient (cd)",
        title="CFD Drag vs. Dataset Size",
        fname="cfd_cd_vs_regime.png",
        log_scale=False,
    )
    _make_plot(
        "cl_violation",
        ylabel="|cl − cl_target|",
        title="Lift Constraint Violation vs. Dataset Size",
        fname="cfd_cl_violation_vs_regime.png",
        log_scale=False,
    )


# ── CLI ──────────────────────────────────────────────────────────────────────────

def _parse_regime(value: str) -> int | str:
    v = str(value).strip().lower()
    return "full" if v == "full" else int(v)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Post-training CFD evaluation of generated airfoils via EngiBench ADflow."
    )
    parser.add_argument("--regimes", type=_parse_regime, nargs="*", default=REGIME_SIZES,
                        help="Regime sizes to evaluate (default: all).")
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS,
                        help="Seeds to evaluate (default: 1 2 3).")
    parser.add_argument("--model", choices=["a", "b", "both"], default="both",
                        help="Which model to evaluate.")
    parser.add_argument("--plot-only", action="store_true",
                        help="Skip evaluation, only regenerate plots from cached results.")
    parser.add_argument("--skip-cfd", action="store_true",
                        help="Generate airfoils but skip CFD (useful for testing the inference code).")
    parser.add_argument("--force", action="store_true",
                        help="Re-evaluate even when a cached result file exists.")
    args = parser.parse_args()

    if args.plot_only:
        plot_cfd_curves(collect_results())
        return

    cases  = load_or_create_fixed_cases()
    models = ["a", "b"] if args.model == "both" else [args.model]

    for regime in args.regimes:
        for seed in args.seeds:
            for model in models:
                evaluate_run(
                    regime, seed, model, cases,
                    skip_cfd=args.skip_cfd,
                    force=args.force,
                )

    print("\n[cfd_eval] All runs done — generating plots…")
    plot_cfd_curves(collect_results())


if __name__ == "__main__":
    main()
