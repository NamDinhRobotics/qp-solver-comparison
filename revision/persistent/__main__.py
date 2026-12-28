"""Run one rotation of the deadline-only native OSQP feedback experiment."""
import argparse
from pathlib import Path
from .record import record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=int, required=True, choices=range(3))
    parser.add_argument('--check-only', action='store_true', help='no clocks or pacing')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    record(args.run, not args.check_only, args.out)


if __name__ == '__main__':
    main()
