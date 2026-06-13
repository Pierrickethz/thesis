"""Decoupled AoA-prediction head (does NOT touch the geometry model).

A small MLP predicts the per-step AoA increment delta_AoA = alpha_next - alpha_current
from the same conditioning as the geometry diffusion (current latent z_current, proxy
gradient, operating conditions c, current AoA). The geometry model (x0_progress) is left
COMPLETELY unchanged -> the AoA head provably cannot influence the geometry. Mirrors
model_b's 'deployable AoA increment per transition' (delta_x0), but fully decoupled.

Run (uses the same wavy 128-CP AE + data as the geometry model):
    python -m gradient_diffusion_model.aoa \
        --ae_checkpoint /.../wavy_ae/outputs/wavy_ae_cp128/wavy_ae_best.pt \
        --data_dir /.../biased_data --out outputs/aoa_head --epochs 3000
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

if __package__ in (None, ""):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "gradient_diffusion_model"

from .config import Config
from .utils import pick_device, set_seed
from .dataset import load_raw_splits, build_trajectory_pairs, encode_airfoils
from .train import load_ae
from .metrics import save_json


def _prepare(df, airfoils, ae, cfg, device):
    pairs = build_trajectory_pairs(df, airfoils, step=cfg.step)
    pairs["z_current"] = encode_airfoils(ae, pairs["current_airfoils_np"], device,
                                         cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    prev = pairs["current_airfoils_np"] - pairs["grad_proxy_airfoils_np"]
    z_prev = encode_airfoils(ae, prev, device, cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    pairs["grad_z"] = (pairs["z_current"] - z_prev).astype(np.float32)
    return pairs


class AoAHead(nn.Module):
    """Small MLP: conditioning features -> normalized AoA increment."""
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _raw_features(pairs):
    n = len(pairs["z_current"])
    z = pairs["z_current"].reshape(n, -1)
    g = pairs["grad_z"].reshape(n, -1)
    c = pairs["conditions_np"]
    a = pairs["alpha_current_np"]
    X = np.concatenate([z, g, c, a], axis=1).astype(np.float32)
    y = (pairs["alpha_np"] - pairs["alpha_current_np"]).reshape(-1).astype(np.float32)  # raw delta AoA (deg)
    return X, y


def _aoa_metrics_from_pred(pred, y):
    err = pred - y
    return {
        "aoa_mae": float(np.mean(np.abs(err))),
        "aoa_rmse": float(np.sqrt(np.mean(err ** 2))),
        "aoa_bias": float(np.mean(err)),
        "aoa_true_mean": float(np.mean(y)), "aoa_true_std": float(np.std(y)),
        "aoa_pred_mean": float(np.mean(pred)), "aoa_pred_std": float(np.std(pred)),
        "aoa_corr": float(np.corrcoef(pred, y)[0, 1]) if len(y) > 1 else float("nan"),
        "n_test_pairs": int(len(y)),
    }


def load_aoa_head(path, device):
    """Load a trained decoupled AoA head (returns net, stats)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    net = AoAHead(int(ck["in_dim"]), int(ck["hidden"])).to(device)
    net.load_state_dict(ck["state_dict"]); net.eval()
    return net, ck["stats"]


@torch.no_grad()
def aoa_metrics_for_pairs(net, st, pairs, device):
    """Predict delta-AoA for the given (prepared) pairs and return AoA metrics."""
    X, y = _raw_features(pairs)
    Xn = (X - st["x_mean"]) / st["x_std"]
    pred = net(torch.tensor(Xn, dtype=torch.float32, device=device)).cpu().numpy() * st["y_std"] + st["y_mean"]
    return _aoa_metrics_from_pred(pred, y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ae_checkpoint", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", default="outputs/aoa_head")
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--patience", type=int, default=400)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = pick_device(args.device)
    set_seed(42)
    cfg = Config(ae_checkpoint=args.ae_checkpoint, data_dir=args.data_dir, device=str(device))
    ae = load_ae(cfg, device)
    (df_tr, af_tr), (df_va, af_va), (df_te, af_te) = load_raw_splits(cfg.data_dir)
    tr, va, te = (_prepare(df_tr, af_tr, ae, cfg, device),
                  _prepare(df_va, af_va, ae, cfg, device),
                  _prepare(df_te, af_te, ae, cfg, device))

    Xtr, ytr = _raw_features(tr); Xva, yva = _raw_features(va); Xte, yte = _raw_features(te)
    st = {"x_mean": Xtr.mean(0), "x_std": Xtr.std(0) + 1e-6,
          "y_mean": float(ytr.mean()), "y_std": float(ytr.std() + 1e-6)}

    def norm(X, y):
        Xn = (X - st["x_mean"]) / st["x_std"]
        yn = (y - st["y_mean"]) / st["y_std"]
        return torch.tensor(Xn, device=device), torch.tensor(yn, device=device)
    Xtr_t, ytr_t = norm(Xtr, ytr); Xva_t, yva_t = norm(Xva, yva); Xte_t, _ = norm(Xte, yte)

    net = AoAHead(Xtr.shape[1], args.hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    n = Xtr_t.shape[0]
    print(f"[aoa] decoupled head: in_dim={Xtr.shape[1]} | train={n} val={Xva_t.shape[0]} test={Xte_t.shape[0]} "
          f"| delta_AoA mean={st['y_mean']:.3f} std={st['y_std']:.3f} deg")

    best_val = float("inf"); best_state = None; bad = 0
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = ((net(Xtr_t[idx]) - ytr_t[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vmse = float(((net(Xva_t) - yva_t) ** 2).mean())
        if vmse < best_val - 1e-6:
            best_val = vmse; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[aoa] early stop @ epoch {ep} (best_val={best_val:.4f})"); break
        if ep % 200 == 0:
            print(f"[aoa] epoch {ep}: val_mse(norm)={vmse:.4f}")
    if best_state is not None:
        net.load_state_dict(best_state)

    # ---- one-step AoA eval on the test split (model_b-comparable) ----
    net.eval()
    with torch.no_grad():
        pred_norm = net(Xte_t).cpu().numpy()
    pred = pred_norm * st["y_std"] + st["y_mean"]           # raw delta AoA (deg)
    aoa_metrics = _aoa_metrics_from_pred(pred, yte)
    aoa_metrics["target"] = "per-step delta AoA = alpha_next - alpha_current (deployable increment)"
    aoa_metrics["note"] = "decoupled head; geometry model (x0_progress) is unchanged."
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "stats": st, "in_dim": int(Xtr.shape[1]),
                "hidden": int(args.hidden)}, out / "aoa_head.pt")
    save_json(aoa_metrics, out / "aoa_metrics.json")
    print(f"[aoa] one-step AoA: mae={aoa_metrics['aoa_mae']:.3f}  rmse={aoa_metrics['aoa_rmse']:.3f}  "
          f"bias={aoa_metrics['aoa_bias']:+.3f}  corr={aoa_metrics['aoa_corr']:.3f}  (model_b one-step mae ~0.57)")
    print(f"[aoa] saved -> {out}")


if __name__ == "__main__":
    main()
