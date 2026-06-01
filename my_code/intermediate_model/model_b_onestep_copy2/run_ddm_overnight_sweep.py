from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


LOCAL_ROOT = Path(__file__).resolve().parent
METRICS_DIR = LOCAL_ROOT / "outputs" / "frac100" / "metrics"
SWEEP_DIR = METRICS_DIR / "ddm_overnight_sweep"
SWEEP_NAME = "ddm_overnight_sweep"
DEFAULT_PROJECT = "model-b-ddm-overnight-sweep"
DEFAULT_ACCOUNT_EMAIL = "pdeboer@ethz.ch"
DDM_LINE_RE = re.compile(r"^DDM\[(?P<epoch>\d+)\]\s+(?P<body>.*)$")
SAMPLE_LINE_RE = re.compile(r"^\s*SAMPLE\[(?P<epoch>\d+)\]\s+(?P<body>.*)$")
METRIC_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)")


@dataclass(frozen=True)
class SweepJob:
    index: int
    run_tag: str
    end_x: float
    ddim_steps: int
    z_prev_mode: str
    profile: str
    seed: int
    env: dict[str, str] = field(default_factory=dict)

    def config(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "run_tag": self.run_tag,
            "end_x": self.end_x,
            "ddim_steps": self.ddim_steps,
            "z_prev_mode": self.z_prev_mode,
            "profile": self.profile,
            "seed": self.seed,
            "env": dict(sorted(self.env.items())),
        }


def _tag_float(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def _profile_env(profile: str) -> dict[str, str]:
    profiles = {
        "base": {},
        "harddir": {
            "MODEL_B_HARD_DIRECTION_WEIGHTING": "1",
            "MODEL_B_HARD_DIRECTION_EVEN_WEIGHT": "2.0",
            "MODEL_B_HARD_DIRECTION_FIRST_WEIGHT": "2.0",
        },
        "hardsample": {
            "MODEL_B_HARD_STEP_SAMPLING": "1",
            "MODEL_B_HARD_STEP_EVEN_WEIGHT": "2.0",
            "MODEL_B_HARD_STEP_FIRST_WEIGHT": "2.0",
        },
        "rc002": {
            "MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT": "0.02",
            "MODEL_B_ROLLOUT_CONSISTENCY_FRACTION": "0.125",
            "MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES": "10,25,50",
            "MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS": "20",
        },
        "rc001": {
            "MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT": "0.01",
            "MODEL_B_ROLLOUT_CONSISTENCY_FRACTION": "0.125",
            "MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES": "10,25,50",
            "MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS": "20",
        },
        "rc003": {
            "MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT": "0.03",
            "MODEL_B_ROLLOUT_CONSISTENCY_FRACTION": "0.125",
            "MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES": "10,25,50",
            "MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS": "20",
        },
        "rc005": {
            "MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT": "0.05",
            "MODEL_B_ROLLOUT_CONSISTENCY_FRACTION": "0.125",
            "MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES": "10,25,50",
            "MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS": "20",
        },
        "dir2mag01": {
            "MODEL_B_DIRECTION_LOSS_WEIGHT": "2.0",
            "MODEL_B_LOG_MAG_LOSS_WEIGHT": "0.01",
        },
        "rc002_dir2mag01": {
            "MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT": "0.02",
            "MODEL_B_ROLLOUT_CONSISTENCY_FRACTION": "0.125",
            "MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES": "10,25,50",
            "MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS": "20",
            "MODEL_B_DIRECTION_LOSS_WEIGHT": "2.0",
            "MODEL_B_LOG_MAG_LOSS_WEIGHT": "0.01",
        },
    }
    if profile not in profiles:
        raise KeyError(f"Unknown profile: {profile}")
    return profiles[profile]


def set_sweep_name(name: str) -> None:
    global SWEEP_NAME, SWEEP_DIR
    clean = name.strip()
    if not clean:
        raise ValueError("Sweep name must not be empty.")
    SWEEP_NAME = clean
    SWEEP_DIR = METRICS_DIR / clean


def _build_overnight_specs() -> list[tuple[float, int, str, str, int]]:
    specs: list[tuple[float, int, str, str, int]] = []

    # Core grid: the new low-noise region around the known 0.005 baseline.
    for end_x in (0.005, 0.003, 0.002):
        for ddim_steps in (1, 3, 5, 8, 10):
            for z_prev_mode in ("absolute", "delta"):
                for profile in ("base", "harddir", "hardsample", "rc002"):
                    specs.append((end_x, ddim_steps, z_prev_mode, profile, 42))

    # Wider schedule scan, mostly with momentum mode because the direct regressor showed it is useful.
    for end_x in (0.006, 0.004, 0.0035, 0.0025, 0.0015, 0.001):
        for ddim_steps in (3, 5, 8, 10):
            for profile in ("base", "harddir", "rc002"):
                specs.append((end_x, ddim_steps, "delta", profile, 42))

    # High-RC probe around the most important low-noise candidates.
    for end_x in (0.003, 0.002):
        for ddim_steps in (5, 8):
            for z_prev_mode in ("absolute", "delta"):
                specs.append((end_x, ddim_steps, z_prev_mode, "rc005", 42))
    return specs


def _build_focused_specs() -> list[tuple[float, int, str, str, int]]:
    specs: list[tuple[float, int, str, str, int]] = []
    # Focused from wandb_export_2026-06-01: low end_x, DDIM 1/3/5, base/rc002.
    for seed in (42, 123, 777, 2024, 31415):
        for end_x in (0.002, 0.003, 0.006):
            for ddim_steps in (1, 3, 5):
                for z_prev_mode in ("delta", "absolute"):
                    for profile in ("base", "rc002"):
                        specs.append((end_x, ddim_steps, z_prev_mode, profile, seed))
    return specs


def _build_step1_specs() -> list[tuple[float, int, str, str, int]]:
    specs: list[tuple[float, int, str, str, int]] = []
    # Step-1 isolation: reduce open-loop rollout error by making terminal x0 one-step sharper.
    for seed in (42, 123, 777, 2024, 31415):
        for end_x in (0.0015, 0.002, 0.003):
            for z_prev_mode in ("absolute", "delta"):
                for profile in ("base", "rc001", "rc002", "rc003", "dir2mag01", "rc002_dir2mag01"):
                    specs.append((end_x, 1, z_prev_mode, profile, seed))
    return specs


def build_jobs(count: int = 200, preset: str = "overnight") -> list[SweepJob]:
    if preset == "overnight":
        specs = _build_overnight_specs()
        prefix = "overnight"
    elif preset == "focused":
        specs = _build_focused_specs()
        prefix = "focused"
    elif preset == "step1":
        specs = _build_step1_specs()
        prefix = "step1"
    else:
        raise ValueError(f"Unknown preset '{preset}'. Expected overnight, focused, or step1.")

    if len(specs) < count:
        raise RuntimeError(f"Internal sweep only generated {len(specs)} specs, need {count}.")

    jobs: list[SweepJob] = []
    for index, (end_x, ddim_steps, z_prev_mode, profile, seed) in enumerate(specs[:count]):
        run_tag = (
            f"{prefix}_j{index:03d}"
            f"_ex{_tag_float(end_x)}"
            f"_d{ddim_steps}"
            f"_z{z_prev_mode[:3]}"
            f"_{profile}"
            f"_s{seed}"
        )
        env = {
            "PYTHONHASHSEED": str(seed),
            "MODEL_B_SEED": str(seed),
            "MODEL_B_LOAD_DDM": "0",
            "MODEL_B_MATCH_TERMINAL_PRIOR": "1",
            "MODEL_B_RUN_VARIANT_TAG": run_tag,
            "MODEL_B_DDM_END_X": f"{end_x:.8g}",
            "MODEL_B_Z_PREV_COND_MODE": z_prev_mode,
            "MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE": "ddim_x0",
            "MODEL_B_ROLLOUT_GEOMETRY_DDIM_STEPS": str(ddim_steps),
            "MODEL_B_ROLLOUT_DDIM_CANDIDATE_STEPS": str(ddim_steps),
            "MODEL_B_DEPLOYABLE_CONDITION_DDIM_STEPS": "2,3,5,10",
            "MODEL_B_DEPLOYABLE_CONDITION_AUDIT_SAMPLES": "128",
            "MODEL_B_DEPLOYABLE_PER_CONDITION_AUDIT_SAMPLES": "128",
        }
        env.update(_profile_env(profile))
        jobs.append(
            SweepJob(
                index=index,
                run_tag=run_tag,
                end_x=end_x,
                ddim_steps=ddim_steps,
                z_prev_mode=z_prev_mode,
                profile=profile,
                seed=seed,
                env=env,
            )
        )
    return jobs


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _get_path(obj: dict[str, Any], *path: str) -> Any:
    curr: Any = obj
    for key in path:
        if not isinstance(curr, dict):
            return None
        curr = curr.get(key)
    return curr


def _find_fixed_t_row(summary: dict[str, Any], t_value: int) -> dict[str, Any]:
    rows = _get_path(summary, "DDM_Model_B_Onestep", "fixed_t_denoising_audit", "rows") or []
    if not isinstance(rows, list):
        return {}
    for row in rows:
        if isinstance(row, dict) and int(row.get("t", -1)) == int(t_value):
            return row
    return {}


def _find_ddim_row(summary: dict[str, Any], steps: int) -> dict[str, Any]:
    rows = _get_path(summary, "DDM_Model_B_Onestep", "pure_ddm_ddim_step_sweep", "rows") or []
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict) and int(row.get("steps", -1)) == int(steps):
                return row
    return {}


def _sampler_row(summary: dict[str, Any], label: str) -> dict[str, Any]:
    rows = _get_path(summary, "DDM_Model_B_Onestep", "rollout_sampler_sweep", "rows_by_sampler") or {}
    if not isinstance(rows, dict):
        rows = _get_path(summary, "DDM", "rollout_sampler_sweep", "rows_by_sampler") or {}
    if not isinstance(rows, dict):
        return {}
    return rows.get(label, {})


def extract_metrics(job: SweepJob, summary: dict[str, Any], summary_path: Path) -> dict[str, Any]:
    fixed_t999 = _find_fixed_t_row(summary, 999)
    fixed_t500 = _find_fixed_t_row(summary, 500)
    ddim_audit = _find_ddim_row(summary, job.ddim_steps)
    terminal_row = _sampler_row(summary, "terminal_x0_deltaAoA_g1.00")
    ddim_label = f"ddim_{job.ddim_steps}_deltaAoA"
    rollout_ddim = _sampler_row(summary, ddim_label)
    gen = _get_path(summary, "DDM", "generation_metrics") or {}
    train = summary.get("ddm_training_summary", {})
    cond = _get_path(summary, "DDM_Model_B_Onestep", "deployable_sampler_condition_importance") or {}
    phase = _get_path(summary, "DDM_Model_B_Onestep", "phase_a_breakdown", "macro") or {}

    row = {
        "job_index": job.index,
        "run_tag": job.run_tag,
        "end_x": job.end_x,
        "ddim_steps": job.ddim_steps,
        "z_prev_mode": job.z_prev_mode,
        "profile": job.profile,
        "seed": job.seed,
        "summary_json": str(summary_path),
        "epochs_trained": train.get("epochs_trained"),
        "train_total_last": _safe_float(train.get("train_total_last")),
        "val_total_last": _safe_float(train.get("val_total_last")),
        "sample_cos_last": _safe_float(train.get("smpl_cos_last")),
        "sample_closer_last": _safe_float(train.get("smpl_closer_last")),
        "fixed_t999_cos": _safe_float(fixed_t999.get("cos")),
        "fixed_t999_uplift": _safe_float(fixed_t999.get("uplift")),
        "fixed_t999_closer_z": _safe_float(fixed_t999.get("closer_z")),
        "fixed_t500_cos": _safe_float(fixed_t500.get("cos")),
        "fixed_t500_uplift": _safe_float(fixed_t500.get("uplift")),
        "fixed_t500_closer_z": _safe_float(fixed_t500.get("closer_z")),
        "ddim_audit_cos": _safe_float(ddim_audit.get("cos")),
        "ddim_audit_close_z": _safe_float(ddim_audit.get("close_z")),
        "ddim_audit_xy_rmse": _safe_float(ddim_audit.get("xy_rmse")),
        "rollout_terminal_xy_rmse": _safe_float(terminal_row.get("xy_rmse")),
        "rollout_terminal_close_xy": _safe_float(terminal_row.get("xy_closer_frac_raw_data")),
        "rollout_terminal_latent_mse": _safe_float(terminal_row.get("latent_mse")),
        "rollout_terminal_close_z": _safe_float(terminal_row.get("latent_closer_frac")),
        "rollout_terminal_aoa_mae": _safe_float(terminal_row.get("aoa_mae")),
        "rollout_ddim_xy_rmse": _safe_float(rollout_ddim.get("xy_rmse") or gen.get("xy_rmse")),
        "rollout_ddim_close_xy": _safe_float(rollout_ddim.get("xy_closer_frac_raw_data")),
        "rollout_ddim_latent_mse": _safe_float(rollout_ddim.get("latent_mse") or gen.get("latent_mse")),
        "rollout_ddim_close_z": _safe_float(rollout_ddim.get("latent_closer_frac")),
        "rollout_ddim_aoa_mae": _safe_float(rollout_ddim.get("aoa_mae") or gen.get("aoa_mae")),
        "deployable_condition_uplift": _safe_float(cond.get("uplift")),
        "deployable_condition_cos_true": _safe_float(cond.get("cos_true")),
        "phase_macro_cos_z": _safe_float(phase.get("cos_z")),
        "phase_macro_logmag_abs": _safe_float(phase.get("abs_log_mag_filt")),
        "phase_macro_a_feas": _safe_float(phase.get("A_feas")),
    }
    return row


def write_manifest(jobs: list[SweepJob]) -> None:
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = SWEEP_DIR / "manifest.jsonl"
    csv_path = SWEEP_DIR / "manifest.csv"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for job in jobs:
            handle.write(json.dumps(job.config(), sort_keys=True) + "\n")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["index", "run_tag", "end_x", "ddim_steps", "z_prev_mode", "profile", "seed"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for job in jobs:
            writer.writerow({key: job.config()[key] for key in fieldnames})


def append_or_update_outputs(row: dict[str, Any]) -> None:
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    json_path = SWEEP_DIR / f"{SWEEP_NAME}.json"
    csv_path = SWEEP_DIR / f"{SWEEP_NAME}.csv"
    md_path = SWEEP_DIR / f"{SWEEP_NAME}.md"

    rows: list[dict[str, Any]] = []
    if json_path.exists():
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        rows = loaded.get("rows", []) if isinstance(loaded, dict) else []
    rows = [old for old in rows if old.get("job_index") != row.get("job_index")]
    rows.append(row)
    rows.sort(key=lambda item: int(item.get("job_index", 10**9)))

    json_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    if rows:
        fieldnames = list(rows[0].keys())
        for old in rows[1:]:
            for key in old.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    test_rows = sorted(
        rows,
        key=lambda item: (
            item.get("rollout_ddim_xy_rmse") is None,
            item.get("rollout_ddim_xy_rmse") if item.get("rollout_ddim_xy_rmse") is not None else 999.0,
        ),
    )
    lines = [
        f"# {SWEEP_NAME.replace('_', ' ').title()}",
        "",
        "| job | run | end_x | ddim | zprev | profile | xy | close_z | AoA | t999_cos | uplift |",
        "| ---: | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in test_rows[:40]:
        def fmt(key: str, digits: int = 4) -> str:
            value = item.get(key)
            return "n/a" if value is None else f"{float(value):.{digits}f}"

        lines.append(
            "| "
            f"{item['job_index']} | {item['run_tag']} | {item['end_x']:.4f} | "
            f"{item['ddim_steps']} | {item['z_prev_mode']} | {item['profile']} | "
            f"{fmt('rollout_ddim_xy_rmse')} | {fmt('rollout_ddim_close_z', 2)} | "
            f"{fmt('rollout_ddim_aoa_mae')} | {fmt('fixed_t999_cos')} | "
            f"{fmt('fixed_t999_uplift')} |"
        )
    lines.extend(["", f"CSV: `{csv_path}`", f"JSON: `{json_path}`"])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def log_wandb(row: dict[str, Any], job: SweepJob, project: str, entity: str | None, account_email: str) -> None:
    try:
        import wandb  # type: ignore
    except Exception as exc:
        print(f"[wandb] not available, skipping logging: {exc}", flush=True)
        return
    config = job.config()
    config["wandb_account_email"] = account_email
    run = wandb.init(project=project, entity=entity or None, name=job.run_tag, config=config, reinit=True)
    try:
        wandb.log({key: value for key, value in row.items() if isinstance(value, (int, float))})
        run.summary.update(row)
    finally:
        wandb.finish()


def _parse_metric_body(body: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in METRIC_RE.findall(body):
        parsed = _safe_float(value)
        if parsed is not None:
            metrics[key] = parsed
    return metrics


def _maybe_log_live_line(line: str, wandb_module: Any) -> None:
    match = DDM_LINE_RE.match(line)
    prefix = "train"
    if match is None:
        match = SAMPLE_LINE_RE.match(line)
        prefix = "sample"
    if match is None:
        return
    epoch = int(match.group("epoch"))
    metrics = _parse_metric_body(match.group("body"))
    if not metrics:
        return
    wandb_module.log(
        {f"{prefix}/{key}": value for key, value in metrics.items()} | {"epoch": epoch},
        step=epoch,
    )


def run_job(
    job: SweepJob,
    epochs: int,
    python_exe: str,
    wandb_enabled: bool,
    wandb_project: str,
    wandb_entity: str | None,
    wandb_account_email: str,
) -> dict[str, Any]:
    run_dir = SWEEP_DIR / f"job_{job.index:03d}_{job.run_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "run_config.json"
    config_path.write_text(json.dumps(job.config(), indent=2), encoding="utf-8")

    env = os.environ.copy()
    env.update(job.env)
    env.update(
        {
            "MODEL_B_DDM_TRAIN_EPOCHS": str(epochs),
            "MODEL_B_DDM_CHECKPOINT_INTERVAL": str(epochs),
            "WANDB_PROJECT": wandb_project,
            "WANDB_ACCOUNT_EMAIL": wandb_account_email,
        }
    )
    if wandb_enabled:
        env.setdefault("WANDB_MODE", "online")

    wandb_module = None
    wandb_run = None
    if wandb_enabled:
        try:
            import wandb  # type: ignore

            wandb_module = wandb
            config = job.config()
            config["wandb_account_email"] = wandb_account_email
            config["epochs"] = int(epochs)
            wandb_run = wandb.init(
                project=wandb_project,
                entity=wandb_entity or None,
                name=job.run_tag,
                group=os.environ.get("WANDB_GROUP", SWEEP_NAME),
                job_type="ddm_train_eval",
                config=config,
                reinit=True,
            )
            wandb.log(
                {
                    "job_index": job.index,
                    "end_x": job.end_x,
                    "ddim_steps": job.ddim_steps,
                    "job_started": 1,
                },
                step=0,
            )
        except Exception as exc:
            print(f"[wandb] could not start live run, continuing without wandb: {exc}", flush=True)
            wandb_module = None
            wandb_run = None

    print(
        f"[job {job.index:03d}] {job.run_tag}: "
        f"end_x={job.end_x:g}, ddim={job.ddim_steps}, zprev={job.z_prev_mode}, profile={job.profile}",
        flush=True,
    )
    stdout_path = run_dir / "stdout.log"
    return_code = 0
    with stdout_path.open("w", encoding="utf-8") as stdout_handle:
        proc = subprocess.Popen(
            [python_exe, str(LOCAL_ROOT / "run_pipeline.py")],
            cwd=str(LOCAL_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            stdout_handle.write(line)
            stdout_handle.flush()
            if wandb_module is not None:
                _maybe_log_live_line(line.rstrip("\n"), wandb_module)
        return_code = proc.wait()
    if return_code != 0:
        if wandb_module is not None:
            wandb_module.log({"job_failed": 1, "return_code": return_code})
        if wandb_run is not None:
            wandb_run.summary["return_code"] = return_code
            wandb_module.finish(exit_code=return_code)
        raise subprocess.CalledProcessError(return_code, [python_exe, str(LOCAL_ROOT / "run_pipeline.py")])

    summary_src = METRICS_DIR / "metrics_summary.json"
    if not summary_src.exists():
        raise FileNotFoundError(f"Expected pipeline summary does not exist: {summary_src}")
    summary_dst = run_dir / "metrics_summary.json"
    shutil.copy2(summary_src, summary_dst)
    summary = json.loads(summary_dst.read_text(encoding="utf-8"))
    row = extract_metrics(job, summary, summary_dst)
    append_or_update_outputs(row)
    if wandb_module is not None:
        wandb_module.log({key: value for key, value in row.items() if isinstance(value, (int, float))})
        if wandb_run is not None:
            wandb_run.summary.update(row)
            wandb_run.summary["stdout_log"] = str(stdout_path)
        wandb_module.finish()
    print(f"[job {job.index:03d}] done. Summary: {summary_dst}", flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or generate DDM sweeps.")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--preset", choices=["overnight", "focused", "step1"], default="overnight")
    parser.add_argument("--sweep-name", default=os.environ.get("MODEL_B_SWEEP_NAME", "ddm_overnight_sweep"))
    parser.add_argument("--job-index", type=int)
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT))
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", ""))
    parser.add_argument("--wandb-account-email", default=os.environ.get("WANDB_ACCOUNT_EMAIL", DEFAULT_ACCOUNT_EMAIL))
    args = parser.parse_args()

    if args.count < 1:
        raise ValueError("--count must be positive.")
    if args.epochs < 1:
        raise ValueError("--epochs must be positive.")

    set_sweep_name(args.sweep_name)
    jobs = build_jobs(args.count, preset=args.preset)
    write_manifest(jobs)
    print(f"Manifest written: {SWEEP_DIR / 'manifest.csv'}")

    if args.generate_only:
        return
    if args.job_index is not None:
        if not 0 <= args.job_index < len(jobs):
            raise IndexError(f"--job-index must be in [0, {len(jobs) - 1}], got {args.job_index}.")
        run_job(
            jobs[args.job_index],
            args.epochs,
            args.python,
            args.wandb,
            args.wandb_project,
            args.wandb_entity or None,
            args.wandb_account_email,
        )
        return
    if args.run_all:
        for job in jobs:
            run_job(
                job,
                args.epochs,
                args.python,
                args.wandb,
                args.wandb_project,
                args.wandb_entity or None,
                args.wandb_account_email,
            )
        return

    print("No job executed. Use --job-index N, --run-all, or --generate-only.")


if __name__ == "__main__":
    main()
