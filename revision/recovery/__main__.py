"""Collect a separate recovery study under revision.guard."""
import argparse
from pathlib import Path

from .protocol import HORIZONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=int, choices=range(3))
    parser.add_argument('--horizons', nargs='+', type=int, choices=HORIZONS, default=HORIZONS)
    parser.add_argument('--check-only', action='store_true', help='no clocks and no pacing')
    parser.add_argument('--smoke', action='store_true', help='nine steps, check-only required')
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    if len(set(a.horizons)) != len(a.horizons) or (a.smoke and not a.check_only):
        parser.error('duplicate horizons or timed smoke attempt')
    from .record import collect
    collect(a.out, a.run, a.horizons, timed=not a.check_only, smoke=a.smoke)


if __name__ == '__main__':
    main()
