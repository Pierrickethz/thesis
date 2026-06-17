from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


THIS_DIR = Path(__file__).resolve().parent
INTERMEDIATE_DIR = THIS_DIR.parent
MODEL_A_DIR = INTERMEDIATE_DIR / "model_a_newAE_kopie_new"
GRADIENT_STEP5_DIR = INTERMEDIATE_DIR / "gradient_diffusion_model_step5"

# Hardcoded plot selections from the training scripts — these determine which
# test samples appear in which row of the "true_vs_generated" plots.
# model_a: selected_indices=[108, 67, 52, 119, 42] (test-array indices)
MODEL_A_PLOT_INDICES = [108, 67, 52, 119, 42]
# model_b: selected_case_indices=[108, 67, 52, 119, 42] (indices into sorted unique case_nums)
MODEL_B_PLOT_CASE_INDICES = [108, 67, 52, 119, 42]

for path in (MODEL_A_DIR, GRADIENT_STEP5_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import model as model_a  # noqa: E402
import pipeline as pipeline_a  # noqa: E402
from aoa_head import AoADiffusionHead, ScalarDDPM, build_features  # noqa: E402

from gradient_diffusion_model.config import Config  # noqa: E402
from gradient_diffusion_model.train import load_ae, load_raw_splits, prepare_split, subset_train_cases  # noqa: E402
from gradient_diffusion_model.utils import set_seed  # noqa: E402


def _jsonify(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonify(payload), indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def seed_tag(seed: int) -> str:
    return "" if int(seed) == 42 else f"_s{int(seed)}"


def attach_summary_to_run(run_dir: Path | None, summary: dict):
    if run_dir is None:
        return
    metrics_dir = run_dir / "metrics"
    if not metrics_dir.exists():
        print(f"[aoa-path] skip attach, missing metrics dir: {metrics_dir}")
        return
    for name in ("metrics_summary.json", "metrics_summary_readable.json"):
        path = metrics_dir / name
        if not path.exists():
            print(f"[aoa-path] skip attach, missing {path}")
            continue
        payload = load_json(path)
        payload["AoA_Path"] = _jsonify(summary)
        save_json(path, payload)
        print(f"[aoa-path] attached AoA_Path -> {path}")


def font_for_plot(size: tuple[int, int]):
    font_size = max(10, int(size[1] * 0.010))
    for path in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, font_size)
        except Exception:
            pass
    return ImageFont.load_default()


def clean_plot_source(src_png: Path) -> Path:
    candidates = [
        src_png.with_suffix(".png.bak_aoa_path_labels"),
        src_png.with_suffix(".png.bak_fixed_alpha_labels"),
        src_png.with_suffix(".png.bak_fixed_aoa_labels"),
    ]
    for path in candidates:
        if path.exists():
            return path
    backup = candidates[0]
    backup.write_bytes(src_png.read_bytes())
    return backup


def relabel_true_vs_generated_plot(src_png: Path, labels: list[dict], x_frac: float = 0.675):
    if not src_png.exists():
        print(f"[aoa-path] skip plot label, missing {src_png}")
        return
    clean_src = clean_plot_source(src_png)
    im = Image.open(clean_src).convert("RGB")
    draw = ImageDraw.Draw(im)
    w, h = im.size
    font = font_for_plot((w, h))
    n = max(1, len(labels))
    row_centers = [(i + 0.5) / n for i in range(n)]
    x = int(w * x_frac)
    rect_w = int(w * 0.145)
    rect_h = max(24, int(h * 0.035))
    for row, label in enumerate(labels):
        y = int(h * row_centers[row] - h * 0.070)
        y = max(4, min(h - rect_h - 4, y))
        draw.rectangle([x - 4, y - 3, x + rect_w, y + rect_h], fill="white")
        text = f"alpha true={float(label['true']):.3f}\nalpha gen={float(label['pred']):.3f}"
        draw.text((x, y), text, fill="black", font=font)
    im.save(src_png)
    print(f"[aoa-path] relabeled plot -> {src_png}")


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def prediction_preview(rows: list[dict], limit: int = 12) -> list[dict]:
    return rows[: int(limit)]


def aoa_metrics(pred, true, prefix="aoa"):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    true = np.asarray(true, dtype=np.float64).reshape(-1)
    err = pred - true
    corr = float(np.corrcoef(pred, true)[0, 1]) if len(pred) > 1 and np.std(pred) > 0 and np.std(true) > 0 else float("nan")
    return {
        f"{prefix}_mae": float(np.mean(np.abs(err))),
        f"{prefix}_rmse": float(np.sqrt(np.mean(err ** 2))),
        f"{prefix}_bias": float(np.mean(err)),
        f"{prefix}_corr": corr,
        f"{prefix}_true_mean": float(np.mean(true)),
        f"{prefix}_true_std": float(np.std(true)),
        f"{prefix}_pred_mean": float(np.mean(pred)),
        f"{prefix}_pred_std": float(np.std(pred)),
        f"{prefix}_n": int(len(pred)),
    }


def parse_dataeff_run(name: str) -> tuple[int | None, int]:
    import re

    seed_match = re.search(r"_s(\d+)$", name)
    seed = int(seed_match.group(1)) if seed_match else 42
    n_match = re.search(r"_n(\d+)(?:_s\d+)?$", name)
    n_cases = int(n_match.group(1)) if n_match else None
    return n_cases, seed


def load_model_a_ae(device: str):
    model_a.LOADING_AE = True
    model_a.DEVICE = device
    ae = model_a.build_ae()
    zeros = np.zeros((1, 2, model_a.AE_N_DATA_POINTS), dtype=np.float32)
    ae, _, _ = model_a.train_or_load_ae(ae, zeros, zeros, device)
    return ae


def train_absolute_scalar_head(Xtr, ytr, Xva, yva, Xte, yte, args, log_prefix: str):
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xva = np.asarray(Xva, dtype=np.float32)
    Xte = np.asarray(Xte, dtype=np.float32)
    ytr = np.asarray(ytr, dtype=np.float32).reshape(-1)
    yva = np.asarray(yva, dtype=np.float32).reshape(-1)
    yte = np.asarray(yte, dtype=np.float32).reshape(-1)
    stats = {
        "x_mean": Xtr.mean(0),
        "x_std": Xtr.std(0) + 1e-6,
        "y_mean": float(ytr.mean()),
        "y_std": float(ytr.std() + 1e-6),
    }

    def to_t(X, y):
        return (
            torch.tensor((X - stats["x_mean"]) / stats["x_std"], dtype=torch.float32, device=args.device),
            torch.tensor((y - stats["y_mean"]) / stats["y_std"], dtype=torch.float32, device=args.device),
        )

    Xtr_t, ytr_t = to_t(Xtr, ytr)
    Xva_t, yva_t = to_t(Xva, yva)
    Xte_t = torch.tensor((Xte - stats["x_mean"]) / stats["x_std"], dtype=torch.float32, device=args.device)
    net = AoADiffusionHead(Xtr.shape[1], hidden=256).to(args.device)
    ddpm = ScalarDDPM(T=100, device=args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, int(args.epochs) + 1):
        net.train()
        perm = torch.randperm(Xtr_t.shape[0], device=args.device)
        for i in range(0, Xtr_t.shape[0], 512):
            idx = perm[i:i + 512]
            loss = ddpm.loss(net, Xtr_t[idx], ytr_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(ddpm.loss(net, Xva_t, yva_t))
        if val < best - 1e-6:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 400:
                print(f"[aoa-path][{log_prefix}] early stop @ {ep} best_val={best:.4f}")
                break
        if ep % 200 == 0:
            print(f"[aoa-path][{log_prefix}] epoch {ep}: val={val:.4f}")
    if best_state is not None:
        net.load_state_dict(best_state)

    net.eval()
    acc = None
    with torch.no_grad():
        for _ in range(8):
            sample = ddpm.sample(net, Xte_t, num_steps=20).detach().cpu().numpy()
            acc = sample if acc is None else acc + sample
    pred = (acc / 8.0) * stats["y_std"] + stats["y_mean"]
    ckpt = {
        "state_dict": net.state_dict(),
        "stats": stats,
        "in_dim": int(Xtr.shape[1]),
        "hidden": 256,
        "T": 100,
        "n_avg": 8,
        "ddim_steps": 20,
        "test_pred": pred.astype(np.float32),
        "test_true": yte.astype(np.float32),
    }
    return ckpt, aoa_metrics(pred, yte, prefix="direct_aoa")


def run_model_a(args):
    set_seed(args.seed)
    model_a.set_seed(args.seed)
    model_a.DATA_DIR = str(pipeline_a.data_dir_a)
    prepared = pipeline_a.prepare_data_a()
    ae = load_model_a_ae(args.device)

    n_keep = len(prepared["init_airfoils_train_np"]) if args.n_cases is None else max(1, min(args.n_cases, len(prepared["init_airfoils_train_np"])))
    z_train = model_a.encode_airfoils(ae, prepared["init_airfoils_train_np"][:n_keep], device=args.device)
    z_val = model_a.encode_airfoils(ae, prepared["init_airfoils_val_np"], device=args.device)
    z_test = model_a.encode_airfoils(ae, prepared["init_airfoils_test_np"], device=args.device)

    Xtr = build_features(z_train, prepared["c_train_np"][:n_keep], prepared["alpha_init_train_np"][:n_keep])
    Xva = build_features(z_val, prepared["c_val_np"], prepared["alpha_init_val_np"])
    Xte = build_features(z_test, prepared["c_test_np"], prepared["alpha_init_test_np"])
    ckpt, metrics = train_absolute_scalar_head(
        Xtr,
        prepared["alpha_train_np"][:n_keep],
        Xva,
        prepared["alpha_val_np"],
        Xte,
        prepared["alpha_test_np"],
        args,
        "model_a",
    )

    run_dir = args.attach_run_dir
    if run_dir is None:
        run_dir = INTERMEDIATE_DIR / "dataefficiency" / "outputs" / f"model_a_newAE_kopie_new_n{n_keep}{seed_tag(args.seed)}"
    out = run_dir / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out / "aoa_head.pt")
    pred_final = np.asarray(ckpt["test_pred"], dtype=np.float32).reshape(-1)
    true_final = np.asarray(ckpt["test_true"], dtype=np.float32).reshape(-1)
    case_nums = np.asarray(prepared.get("case_nums_test_np", np.arange(len(pred_final))), dtype=np.int64).reshape(-1)

    csv_path = out / "aoa_predictions.csv"
    pred_rows = []
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("sample_index,case_num,aoa_true_final,aoa_pred_final\n")
        for i, (case_num, true_v, pred_v) in enumerate(zip(case_nums, true_final, pred_final)):
            f.write(f"{i},{int(case_num)},{float(true_v)},{float(pred_v)}\n")
            pred_rows.append({
                "sample_index": int(i),
                "case_num": int(case_num),
                "aoa_true_final": float(true_v),
                "aoa_pred_final": float(pred_v),
            })

    # Per-row AoA values for the exact test samples shown in the plot
    plot_row_aoa = []
    for row, idx in enumerate(MODEL_A_PLOT_INDICES):
        if idx < len(pred_final):
            plot_row_aoa.append({
                "row": row,
                "test_idx": idx,
                "alpha_true": float(true_final[idx]),
                "alpha_pred": float(pred_final[idx]),
            })

    summary = {
        "model": "model_a_newAE_kopie_new",
        "path_definition": "initial -> final",
        "head": "Scalar diffusion AoA head",
        "T": 100,
        "epochs": int(args.epochs),
        "seed": int(args.seed),
        "n_train_cases": int(n_keep),
        "conditions": ["mach", "reynolds", "cl_target", "min_area"],
        "features": "z_init + conditions + alpha_init",
        "target": "alpha_final",
        "output": "direct alpha_final prediction",
        "metrics": metrics,
        "plot_row_aoa": plot_row_aoa,
        "predictions_csv": str(csv_path),
        "prediction_preview": prediction_preview(pred_rows),
    }
    attach_summary_to_run(run_dir, summary)
    print(f"[aoa-path][model_a] wrote {out}")
    print(f"[aoa-path][model_a] direct MAE={metrics['direct_aoa_mae']:.4f} corr={metrics['direct_aoa_corr']:.4f}")


def b_features(pairs):
    z = np.asarray(pairs["z_initial"], dtype=np.float32).reshape(len(pairs["z_initial"]), -1)
    c = np.asarray(pairs["conditions_np"], dtype=np.float32)
    progress = np.asarray(pairs["progress_np"], dtype=np.float32).reshape(-1, 1)
    a = np.asarray(pairs["alpha_current_np"], dtype=np.float32).reshape(-1, 1)
    return np.concatenate([z, c, progress, a], axis=1).astype(np.float32)


def b_target_alpha_next(pairs):
    return np.asarray(pairs["alpha_np"], dtype=np.float32).reshape(-1)


def final_rollout_metrics_from_next(pred_next, pairs):
    case_nums = np.asarray(pairs["case_nums_np"]).reshape(-1)
    slices = np.asarray(pairs["slice_curr_np"]).reshape(-1)
    alpha_next = np.asarray(pairs["alpha_np"], dtype=np.float64).reshape(-1)
    pred_final, true_final, out_case_nums = [], [], []
    for case_num in np.unique(case_nums):
        idx = np.where(case_nums == case_num)[0]
        idx = idx[np.argsort(slices[idx])]
        pred_final.append(float(np.asarray(pred_next, dtype=np.float64).reshape(-1)[idx[-1]]))
        true_final.append(float(alpha_next[idx[-1]]))
        out_case_nums.append(int(case_num))
    return np.asarray(out_case_nums), np.asarray(pred_final), np.asarray(true_final), aoa_metrics(pred_final, true_final, prefix="final_aoa")


def train_b_scalar_head(train_pairs, val_pairs, test_pairs, args):
    Xtr, ytr = b_features(train_pairs), b_target_alpha_next(train_pairs)
    Xva, yva = b_features(val_pairs), b_target_alpha_next(val_pairs)
    Xte, yte = b_features(test_pairs), b_target_alpha_next(test_pairs)
    ckpt, one_step = train_absolute_scalar_head(Xtr, ytr, Xva, yva, Xte, yte, args, "model_b")
    pred_next = np.asarray(ckpt["test_pred"], dtype=np.float32).reshape(-1)
    case_nums, pred_final, true_final, final_metrics = final_rollout_metrics_from_next(pred_next, test_pairs)
    ckpt["test_pred_alpha_next"] = pred_next.astype(np.float32)
    ckpt["test_true_alpha_next"] = np.asarray(yte, dtype=np.float32).reshape(-1)
    ckpt["test_case_nums_final"] = case_nums.astype(np.int64)
    ckpt["test_pred_final"] = pred_final.astype(np.float32)
    ckpt["test_true_final"] = true_final.astype(np.float32)
    metrics = {**{k.replace("direct_aoa", "one_step_alpha_next"): v for k, v in one_step.items()}, **final_metrics}
    return ckpt, metrics


def run_model_b(args):
    set_seed(args.seed)
    cfg = Config()
    cfg.data_dir = str(args.data_dir)
    cfg.ae_checkpoint = str(args.ae_checkpoint)
    cfg.n_train_cases = args.n_cases
    cfg.step = 5
    cfg.gradient_mode = "bwd2"
    cfg.use_progress_condition = True
    cfg.seed = args.seed
    cfg.device = args.device
    cfg.batch_size = 32

    ae = load_ae(cfg, args.device)
    (tr_df, tr_af), (va_df, va_af), (te_df, te_af) = load_raw_splits(cfg.data_dir)
    tr_df, tr_af = subset_train_cases(tr_df, tr_af, n_train_cases=args.n_cases, data_fraction=100.0)
    train_pairs = prepare_split(tr_df, tr_af, ae, cfg, args.device)
    val_pairs = prepare_split(va_df, va_af, ae, cfg, args.device)
    test_pairs = prepare_split(te_df, te_af, ae, cfg, args.device)

    ckpt, metrics = train_b_scalar_head(train_pairs, val_pairs, test_pairs, args)
    n_tag = int(args.n_cases) if args.n_cases is not None else int(tr_df["case_num"].nunique())
    run_dir = args.attach_run_dir
    if run_dir is None:
        run_dir = INTERMEDIATE_DIR / "dataefficiency" / "outputs" / f"gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n{n_tag}{seed_tag(args.seed)}"
    out = run_dir / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out / "aoa_head.pt")

    csv_path = out / "aoa_predictions_final_rollout.csv"
    pred_rows = []
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("case_num,aoa_true_final,aoa_pred_final\n")
        for case_num, true_v, pred_v in zip(ckpt["test_case_nums_final"], ckpt["test_true_final"], ckpt["test_pred_final"]):
            f.write(f"{int(case_num)},{float(true_v)},{float(pred_v)}\n")
            pred_rows.append({
                "case_num": int(case_num),
                "aoa_true_final": float(true_v),
                "aoa_pred_final": float(pred_v),
            })

    # Per-row AoA values for the exact test cases shown in the plot.
    # model_b uses selected_case_indices=[108,67,52] = indices into sorted unique case_nums.
    test_case_nums_all = np.asarray(test_pairs["case_nums_np"]).reshape(-1)
    unique_plot_cases = np.sort(np.unique(test_case_nums_all))
    final_case_nums_ckpt = np.asarray(ckpt["test_case_nums_final"])
    final_pred_ckpt = np.asarray(ckpt["test_pred_final"])
    final_true_ckpt = np.asarray(ckpt["test_true_final"])
    plot_row_aoa = []
    for row, case_idx in enumerate(MODEL_B_PLOT_CASE_INDICES):
        if case_idx >= len(unique_plot_cases):
            continue
        target_case = int(unique_plot_cases[case_idx])
        pos = np.where(final_case_nums_ckpt == target_case)[0]
        if pos.size == 0:
            continue
        p = int(pos[0])
        plot_row_aoa.append({
            "row": row,
            "case_num": target_case,
            "alpha_true": float(final_true_ckpt[p]),
            "alpha_pred": float(final_pred_ckpt[p]),
        })

    summary = {
        "model": "gradient_diffusion_model_step5",
        "arm_reference": "x0_progress_logmag_bwd2grad_wavy_dir150_early075",
        "path_definition": "stepwise xi -> xi+5",
        "head": "Scalar diffusion AoA head",
        "T": 100,
        "epochs": int(args.epochs),
        "seed": int(args.seed),
        "n_train_cases": int(n_tag),
        "conditions": ["mach", "reynolds", "cl_target", "min_area", "progress"],
        "features": "z_initial + conditions + progress + alpha_current",
        "target": "alpha_next",
        "output": "direct alpha_next prediction per Step5 pair; final AoA is the last predicted alpha_next per test case",
        "pairing": {"stepcompression": 5, "gradient_mode": "bwd2"},
        "metrics": metrics,
        "plot_row_aoa": plot_row_aoa,
        "predictions_csv": str(csv_path),
        "prediction_preview": prediction_preview(pred_rows),
    }
    attach_summary_to_run(run_dir, summary)
    print(f"[aoa-path][model_b] wrote {out}")
    print(f"[aoa-path][model_b] final MAE={metrics['final_aoa_mae']:.4f} corr={metrics['final_aoa_corr']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["a", "b"], required=True)
    ap.add_argument("--n_cases", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--attach_run_dir", type=Path, default=None, help="Existing dataefficiency run dir whose metrics_summary*.json should receive an AoA_Path dict.")
    ap.add_argument("--data_dir", type=Path, default=Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data"))
    ap.add_argument("--ae_checkpoint", type=Path, default=INTERMEDIATE_DIR / "wavy_ae" / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt")
    args = ap.parse_args()

    if args.model == "a":
        run_model_a(args)
    else:
        run_model_b(args)


if __name__ == "__main__":
    main()
