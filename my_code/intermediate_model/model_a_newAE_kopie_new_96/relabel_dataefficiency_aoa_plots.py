from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

try:
    if __package__:
        from . import model, pipeline
        from .aoa_head import train_aoa_head
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import model
    import pipeline
    from aoa_head import train_aoa_head


SELECTED_INDICES = [108, 67, 52, 119, 42]


def parse_run_name(name: str) -> tuple[int | None, int]:
    seed_match = re.search(r"_s(\d+)$", name)
    seed = int(seed_match.group(1)) if seed_match else 42
    n_match = re.search(r"_n(\d+)(?:_s\d+)?$", name)
    n_cases = int(n_match.group(1)) if n_match else None
    return n_cases, seed


def subset_train(prepared: dict, n_cases: int | None):
    keys = [
        "init_airfoils_train_np",
        "target_airfoils_train_np",
        "c_train_np",
        "alpha_train_np",
        "alpha_init_train_np",
    ]
    arrays = [prepared[k] for k in keys]
    if n_cases is not None:
        n_keep = max(1, min(int(n_cases), len(arrays[0])))
        arrays = [a[:n_keep] for a in arrays]
    return arrays


def load_ae(device: str):
    model.LOADING_AE = True
    model.DEVICE = device
    ae = model.build_ae()
    ae, _, _ = model.train_or_load_ae(ae, np.zeros((1, 2, 192), dtype=np.float32), np.zeros((1, 2, 192), dtype=np.float32), device)
    return ae


def encode(ae, xy: np.ndarray, device: str) -> np.ndarray:
    return model.encode_airfoils(ae, xy, device=device)


def aoa_predictions_for_run(prepared: dict, ae, run_name: str, device: str) -> np.ndarray:
    n_cases, seed = parse_run_name(run_name)
    model.set_seed(seed)
    torch.manual_seed(seed)

    init_train, target_train, c_train, alpha_train, alpha_init_train = subset_train(prepared, n_cases)
    z_train = encode(ae, init_train, device)
    z_val = encode(ae, prepared["init_airfoils_val_np"], device)
    z_test = encode(ae, prepared["init_airfoils_test_np"], device)

    ckpt, _ = train_aoa_head(
        z_train=z_train,
        c_train=c_train,
        alpha_init_train=alpha_init_train,
        alpha_final_train=alpha_train,
        z_val=z_val,
        c_val=prepared["c_val_np"],
        alpha_init_val=prepared["alpha_init_val_np"],
        alpha_final_val=prepared["alpha_val_np"],
        z_test=z_test,
        c_test=prepared["c_test_np"],
        alpha_init_test=prepared["alpha_init_test_np"],
        alpha_final_test=prepared["alpha_test_np"],
        device=device,
        seed=seed,
    )
    return np.asarray(ckpt["test_pred_final"], dtype=np.float32).reshape(-1)


def font_for_plot(size: tuple[int, int]):
    font_size = max(12, int(size[1] * 0.0088))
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


def relabel_png(src_png: Path, out_png: Path, alpha_true: np.ndarray, alpha_sep: np.ndarray):
    im = Image.open(src_png).convert("RGB")
    draw = ImageDraw.Draw(im)
    w, h = im.size
    font = font_for_plot((w, h))

    # Match the original matplotlib text location: generated-axis x=0.02, y=0.95.
    # The figure is normally 2400x2500; scale ratios keep this stable if dpi changes.
    x = int(w * 0.692)
    row_ys = [int(h * y) for y in [0.068, 0.258, 0.448, 0.638, 0.828]]
    rect_x0 = int(w * 0.650)
    rect_x1 = int(w * 0.785)
    rect_h = int(h * 0.026)
    for idx, y in zip(SELECTED_INDICES, row_ys):
        if idx >= len(alpha_sep):
            continue
        draw.rectangle([rect_x0, y - 12, rect_x1, y + rect_h], fill="white")
        text = f"alpha true={float(alpha_true[idx]):.3f}\nalpha sep={float(alpha_sep[idx]):.3f}"
        draw.text((x, y), text, fill="black", font=font)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_root", type=Path, default=Path(__file__).resolve().parent.parent / "dataefficiency" / "outputs")
    ap.add_argument("--pattern", default="model_a_newAE_kopie_new_96_*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite the original PNG instead of writing *_aoa_sep.png.")
    args = ap.parse_args()

    model.DATA_DIR = str(pipeline.data_dir_a)
    prepared = pipeline.prepare_data_a()
    ae = load_ae(args.device)
    alpha_true = np.asarray(prepared["alpha_test_np"], dtype=np.float32).reshape(-1)

    run_dirs = [p for p in sorted(args.outputs_root.glob(args.pattern)) if p.is_dir()]
    print(f"[aoa-relabel] found {len(run_dirs)} run dirs under {args.outputs_root}")
    for run_dir in run_dirs:
        src_png = run_dir / "plots" / "bezier_test" / "true_vs_generated_bezier_airfoils_a_new.png"
        if not src_png.exists():
            print(f"[aoa-relabel] skip missing plot: {run_dir.name}")
            continue
        print(f"[aoa-relabel] {run_dir.name}: recomputing separate AoA head")
        alpha_sep = aoa_predictions_for_run(prepared, ae, run_dir.name, args.device)
        pred_path = run_dir / "metrics" / "csv" / "aoa_separate_predictions_for_plot.csv"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        with pred_path.open("w", encoding="utf-8") as f:
            f.write("sample_index,case_num,aoa_true,aoa_sep_pred\n")
            case_nums = np.asarray(prepared["case_nums_test_np"]).reshape(-1)
            for idx in range(len(alpha_sep)):
                f.write(f"{idx},{int(case_nums[idx])},{float(alpha_true[idx])},{float(alpha_sep[idx])}\n")

        if args.overwrite:
            backup = src_png.with_suffix(".png.bak_fixed_aoa_labels")
            legacy_backup = src_png.with_suffix(".png.bak_fixed_alpha_labels")
            if legacy_backup.exists():
                clean_src_png = legacy_backup
            elif backup.exists():
                clean_src_png = backup
            else:
                shutil.copy2(src_png, backup)
                clean_src_png = backup
            out_png = src_png
        else:
            out_png = src_png.with_name("true_vs_generated_bezier_airfoils_a_new_aoa_sep.png")
            clean_src_png = src_png
        relabel_png(clean_src_png, out_png, alpha_true, alpha_sep)
        print(f"[aoa-relabel] wrote {out_png}")


if __name__ == "__main__":
    main()
