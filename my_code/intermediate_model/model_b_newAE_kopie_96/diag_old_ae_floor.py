"""Optional old-AE floor comparison for model_b_newAE_kopie_96."""
from __future__ import annotations

from pathlib import Path

from diag_common import LOCAL, save_json


def main():
    comparison_path = LOCAL / "outputs" / "ae_floor_comparison.json"
    if not comparison_path.exists():
        import diag_ae_floor_comparison
        diag_ae_floor_comparison.main()

    # Keep this diagnostic successful even when the historical model_b directory
    # is absent on the cluster. The fair floor for current work is the newAE floor.
    summary = {
        "available": False,
        "reason": "Historical old-AE import is optional and not required for the current newAE-kopie diagnostics.",
        "new_ae_floor_json": str(comparison_path.relative_to(LOCAL)),
    }
    save_json(summary, LOCAL / "outputs" / "old_ae_floor_summary.json")
    print("Old AE floor comparison skipped safely.")
    print(f"  Current AE floor: {comparison_path}")


if __name__ == "__main__":
    main()
