"""Decoupled AoA head (model_b-style DIFFUSION, but a SEPARATE network).

Predicts the per-step AoA increment delta_AoA = alpha_next - alpha_current with a tiny
CONDITIONAL SCALAR DDPM (same generative mechanism as model_b's working AoA), conditioned
on the same inputs as the geometry diffusion (current latent z_current, proxy gradient,
operating conditions c, current AoA). It is a SEPARATE network -> the geometry model
(x0_progress) is left COMPLETELY unchanged (no AoA->geometry coupling).

Two entry points (the head ALWAYS trains/evaluates alongside the geometry model):
  - automatically inside train.py (cfg.train_aoa_head, default True) -> every geometry run,
    incl. the data-ablation, also produces aoa_head.pt + fills the AoA metrics.
  - standalone: python -m gradient_diffusion_model.aoa --ae_checkpoint ... --data_dir ...

`mode="diffusion"` (default, model_b-like) or `mode="mlp"` (cheap deterministic fallback).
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
from .unet import SinusoidalTimeEmbedding


# --------------------------------------------------------------------------- #
# features / metrics
# --------------------------------------------------------------------------- #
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


def _eval_aoa(pred_delta, pairs):
    """Fair-to-model_a/model_b AoA metrics. PRIMARY aoa_* = FINAL AoA over the test CASES
    (initial AoA + accumulated predicted per-step increments) -> same 140-case basis as
    model_a (final AoA) and model_b (rollout AoA). aoa_one_step_* = per-transition increment
    (comparable to model_b one-step, but note a different pair count)."""
    _, y_step = _raw_features(pairs)
    one = _aoa_metrics_from_pred(pred_delta, y_step)        # per-step increment
    case = np.asarray(pairs["case_nums_np"]); slc = np.asarray(pairs["slice_curr_np"])
    a_cur = np.asarray(pairs["alpha_current_np"], dtype=np.float64).reshape(-1)
    a_next = np.asarray(pairs["alpha_np"], dtype=np.float64).reshape(-1)
    fp, ft = [], []
    for cn in np.unique(case):
        idx = np.where(case == cn)[0]
        idx = idx[np.argsort(slc[idx])]
        fp.append(float(a_cur[idx[0]] + np.sum(pred_delta[idx])))   # init + accumulated predicted increments
        ft.append(float(a_next[idx[-1]]))                            # true final AoA
    fin = _aoa_metrics_from_pred(np.asarray(fp), np.asarray(ft))
    out = dict(fin)
    out["aoa_n_cases"] = int(out.pop("n_test_pairs"))
    out["aoa_one_step_mae"] = one["aoa_mae"]; out["aoa_one_step_rmse"] = one["aoa_rmse"]
    out["aoa_one_step_bias"] = one["aoa_bias"]; out["aoa_one_step_corr"] = one["aoa_corr"]
    out["aoa_n_pairs"] = int(one["n_test_pairs"])
    out["aoa_basis"] = ("PRIMARY aoa_* = FINAL AoA over test cases (init + accumulated predicted "
                        "increments) -> same 140-case basis as model_a (0.31) and model_b rollout "
                        "(0.680). aoa_one_step_* = per-transition increment (model_b one-step ~0.57; "
                        "different pair count).")
    return out


# --------------------------------------------------------------------------- #
# heads
# --------------------------------------------------------------------------- #
class AoAHead(nn.Module):
    """Deterministic MLP fallback (mode='mlp')."""
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class AoADiffusionHead(nn.Module):
    """Conditional scalar eps-predictor (mode='diffusion', model_b-like)."""
    def __init__(self, feat_dim, hidden=256, time_dim=32):
        super().__init__()
        self.time = SinusoidalTimeEmbedding(time_dim)
        self.net = nn.Sequential(nn.Linear(feat_dim + 1 + time_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, feat, x_t, t):
        te = self.time(t)
        return self.net(torch.cat([feat, x_t.view(-1, 1), te], dim=1)).squeeze(-1)


class _ScalarDDPM:
    """Tiny DDPM on a scalar (delta_AoA), eps-prediction, DDIM sampling."""
    def __init__(self, T=100, device="cpu"):
        self.T = int(T)
        self.betas = torch.linspace(1e-4, 2e-2, self.T, device=device)
        self.abar = torch.cumprod(1.0 - self.betas, 0)

    def loss(self, model, feat, x0):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        ab = self.abar[t]
        noise = torch.randn_like(x0)
        x_t = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise
        return ((model(feat, x_t, t) - noise) ** 2).mean()

    @torch.no_grad()
    def sample(self, model, feat, num_steps=20):
        b = feat.shape[0]
        x = torch.randn(b, device=feat.device)
        seq = torch.linspace(self.T - 1, 0, int(num_steps) + 1).round().long()
        for i in range(int(num_steps)):
            t, tp = int(seq[i]), int(seq[i + 1])
            tt = torch.full((b,), t, device=feat.device, dtype=torch.long)
            eps = model(feat, x, tt)
            ab, abp = self.abar[t], self.abar[tp]
            x0 = (x - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(ab)
            x = torch.sqrt(abp) * x0 + torch.sqrt(torch.clamp(1.0 - abp, min=0.0)) * eps
        return x


# --------------------------------------------------------------------------- #
# train / eval (reused by train.py AND the standalone CLI)
# --------------------------------------------------------------------------- #
def train_aoa_head(train_pairs, val_pairs, test_pairs, device, mode="diffusion",
                   epochs=3000, lr=1e-3, hidden=256, batch_size=512, patience=400,
                   T=100, n_avg=8, ddim_steps=20, seed=42, verbose=True):
    """Train the decoupled AoA head; return (ckpt_dict, test_aoa_metrics)."""
    set_seed(seed)
    Xtr, ytr = _raw_features(train_pairs)
    Xva, yva = _raw_features(val_pairs)
    Xte, yte = _raw_features(test_pairs)
    st = {"x_mean": Xtr.mean(0), "x_std": Xtr.std(0) + 1e-6,
          "y_mean": float(ytr.mean()), "y_std": float(ytr.std() + 1e-6), "mode": mode}

    def to_t(X, y):
        return (torch.tensor((X - st["x_mean"]) / st["x_std"], dtype=torch.float32, device=device),
                torch.tensor((y - st["y_mean"]) / st["y_std"], dtype=torch.float32, device=device))
    Xtr_t, ytr_t = to_t(Xtr, ytr); Xva_t, yva_t = to_t(Xva, yva); Xte_t, _ = to_t(Xte, yte)

    if mode == "mlp":
        net = AoAHead(Xtr.shape[1], hidden).to(device); ddpm = None
        def loss_on(Xb, yb): return ((net(Xb) - yb) ** 2).mean()
    else:
        net = AoADiffusionHead(Xtr.shape[1], hidden, 32).to(device); ddpm = _ScalarDDPM(T, device)
        def loss_on(Xb, yb): return ddpm.loss(net, Xb, yb)

    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    n = Xtr_t.shape[0]
    if verbose:
        print(f"[aoa-{mode}] in_dim={Xtr.shape[1]} train={n} val={Xva_t.shape[0]} test={Xte_t.shape[0]} "
              f"| delta_AoA mean={st['y_mean']:.3f} std={st['y_std']:.3f} deg")
    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        net.train(); perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            l = loss_on(Xtr_t[idx], ytr_t[idx])
            opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_on(Xva_t, yva_t))
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: vv.detach().clone() for k, vv in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                if verbose: print(f"[aoa-{mode}] early stop @ {ep} (best_val={best:.4f})")
                break
        if verbose and ep % 200 == 0:
            print(f"[aoa-{mode}] epoch {ep}: val={v:.4f}")
    if best_state is not None:
        net.load_state_dict(best_state)

    net.eval()
    with torch.no_grad():
        if mode == "mlp":
            pn = net(Xte_t).cpu().numpy()
        else:
            acc = None
            for _ in range(max(1, int(n_avg))):
                s = ddpm.sample(net, Xte_t, num_steps=ddim_steps).cpu().numpy()
                acc = s if acc is None else acc + s
            pn = acc / max(1, int(n_avg))
    pred = pn * st["y_std"] + st["y_mean"]
    metrics = _eval_aoa(pred, test_pairs)
    metrics["mode"] = mode
    metrics["target"] = "per-step delta AoA = alpha_next - alpha_current (deployable increment)"
    metrics["note"] = "decoupled AoA head (separate network); geometry model (x0_progress) unchanged."
    ckpt = {"state_dict": net.state_dict(), "stats": st, "in_dim": int(Xtr.shape[1]),
            "hidden": int(hidden), "mode": mode, "T": int(T), "ddim_steps": int(ddim_steps), "n_avg": int(n_avg)}
    return ckpt, metrics


def load_aoa_head(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    mode = ck.get("mode", "diffusion")
    if mode == "mlp":
        net = AoAHead(int(ck["in_dim"]), int(ck["hidden"])).to(device)
        net.load_state_dict(ck["state_dict"]); net.eval()
        return {"net": net, "mode": mode, "ddpm": None, "ck": ck}, ck["stats"]
    net = AoADiffusionHead(int(ck["in_dim"]), int(ck["hidden"]), 32).to(device)
    net.load_state_dict(ck["state_dict"]); net.eval()
    return {"net": net, "mode": mode, "ddpm": _ScalarDDPM(int(ck.get("T", 100)), device), "ck": ck}, ck["stats"]


@torch.no_grad()
def aoa_metrics_for_pairs(head, st, pairs, device):
    X, y = _raw_features(pairs)
    Xn = torch.tensor((X - st["x_mean"]) / st["x_std"], dtype=torch.float32, device=device)
    if head["mode"] == "mlp":
        pn = head["net"](Xn).cpu().numpy()
    else:
        ck = head["ck"]; acc = None
        for _ in range(max(1, int(ck.get("n_avg", 8)))):
            s = head["ddpm"].sample(head["net"], Xn, num_steps=int(ck.get("ddim_steps", 20))).cpu().numpy()
            acc = s if acc is None else acc + s
        pn = acc / max(1, int(ck.get("n_avg", 8)))
    pred = pn * st["y_std"] + st["y_mean"]
    return _eval_aoa(pred, pairs)


# --------------------------------------------------------------------------- #
# standalone CLI
# --------------------------------------------------------------------------- #
def _prepare(df, airfoils, ae, cfg, device):
    pairs = build_trajectory_pairs(df, airfoils, step=cfg.step)
    pairs["z_current"] = encode_airfoils(ae, pairs["current_airfoils_np"], device,
                                         cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    prev = pairs["current_airfoils_np"] - pairs["grad_proxy_airfoils_np"]
    z_prev = encode_airfoils(ae, prev, device, cfg.batch_size, cfg.z_ae_mode, cfg.normalize_z)
    pairs["grad_z"] = (pairs["z_current"] - z_prev).astype(np.float32)
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ae_checkpoint", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", default="outputs/aoa_head")
    p.add_argument("--mode", choices=["diffusion", "mlp"], default="diffusion")
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = pick_device(args.device)
    cfg = Config(ae_checkpoint=args.ae_checkpoint, data_dir=args.data_dir, device=str(device))
    ae = load_ae(cfg, device)
    (df_tr, af_tr), (df_va, af_va), (df_te, af_te) = load_raw_splits(cfg.data_dir)
    tr = _prepare(df_tr, af_tr, ae, cfg, device)
    va = _prepare(df_va, af_va, ae, cfg, device)
    te = _prepare(df_te, af_te, ae, cfg, device)
    ckpt, metrics = train_aoa_head(tr, va, te, device, mode=args.mode, epochs=args.epochs)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out / "aoa_head.pt")
    save_json(metrics, out / "aoa_metrics.json")
    print(f"[aoa] {args.mode} FINAL AoA over {metrics['aoa_n_cases']} test cases: "
          f"mae={metrics['aoa_mae']:.3f} rmse={metrics['aoa_rmse']:.3f} bias={metrics['aoa_bias']:+.3f} "
          f"corr={metrics['aoa_corr']:.3f}  (vs model_a 0.31 / model_b rollout 0.680)")
    print(f"[aoa] per-step increment ({metrics['aoa_n_pairs']} pairs): mae={metrics['aoa_one_step_mae']:.3f} "
          f"(model_b one-step ~0.57)")
    print(f"[aoa] saved -> {out}")


if __name__ == "__main__":
    main()
