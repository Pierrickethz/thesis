from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Launch model_a_direct_sdf_portable.py for multiple data fractions.'
    )
    parser.add_argument(
        '--fractions',
        type=int,
        nargs='+',
        default=[100, 75, 50, 25, 10],
        help='Fractions to run, e.g. --fractions 100 75 50 25 10',
    )
    parser.add_argument(
        '--data-dir-template',
        type=str,
        default=None,
        help='Optional template for fraction-specific datasets, e.g. /path/to/biased_data_{fraction}',
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default=None,
        help='Optional fixed data directory used for all runs when no template is provided.',
    )
    parser.add_argument(
        '--force-train',
        action='store_true',
        help='Pass --train to each fraction run.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Only print the generated commands.',
    )
    parser.add_argument(
        'extra_args',
        nargs=argparse.REMAINDER,
        help='Additional arguments forwarded to model_a_direct_sdf_portable.py.',
    )
    return parser.parse_args()


def normalize_extra_args(extra_args: List[str]) -> List[str]:
    if extra_args and extra_args[0] == '--':
        return extra_args[1:]
    return extra_args


def resolve_data_dir(args: argparse.Namespace, fraction: int) -> str | None:
    if args.data_dir_template:
        return args.data_dir_template.format(fraction=fraction)
    if args.data_dir:
        return args.data_dir
    return None


def main() -> int:
    args = parse_args()
    extra_args = normalize_extra_args(args.extra_args)

    script_path = Path(__file__).resolve()
    target_script = script_path.parent / 'model_a_direct_sdf_portable.py'

    for fraction in args.fractions:
        run_tag = f'frac{fraction}'
        cmd = [sys.executable, str(target_script), '--run-tag', run_tag]

        data_dir = resolve_data_dir(args, fraction)
        if data_dir is not None:
            cmd.extend(['--data-dir', data_dir])

        if args.force_train:
            cmd.append('--train')

        cmd.extend(extra_args)

        print('=' * 80)
        print(f'Fraction {fraction}%')
        print('Command:')
        print(' '.join(cmd))

        if args.dry_run:
            continue

        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print(f'Run for fraction {fraction}% failed with exit code {result.returncode}.')
            return result.returncode

    print('=' * 80)
    print('All fraction runs completed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
