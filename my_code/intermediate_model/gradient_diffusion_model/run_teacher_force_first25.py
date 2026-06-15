from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


LOCAL = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = LOCAL / "outputs" / "gradient_ddpm_cp128_x0_progress_frac100" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolate best model under teacher-force-first25 rollout.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_samples", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = Path(args.checkpoint)
    out = Path(args.out) if args.out else checkpoint.parent / "teacher_force_first25_isolated"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "gradient_diffusion_model.diag_first25",
        "--checkpoint",
        str(checkpoint),
        "--out",
        str(out),
        "--device",
        args.device,
        "--max_samples",
        str(args.max_samples),
    ]
    log_path = out / "teacher_force_first25.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(LOCAL), stdout=log, stderr=subprocess.STDOUT, text=True)
    summary_path = out / "first25_diagnosis.json"
    payload = {
        "checkpoint": str(checkpoint),
        "output_dir": str(out),
        "returncode": proc.returncode,
        "log": str(log_path),
        "summary_json": str(summary_path),
        "note": "best.pt is not modified; teacher_force_first25 is an isolated rollout upper-bound.",
    }
    (out / "teacher_force_first25_isolated.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
