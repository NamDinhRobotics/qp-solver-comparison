"""Fresh sparse N=40 command delivery under a measured service budget."""
import argparse
import os
from pathlib import Path
from .record import record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=int, choices=range(3))
    parser.add_argument('--check-only', action='store_true',
                        help='functional path only, no outer timer, no rest or late events')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if not args.check_only and os.getenv('RICO_PACED') != '1':
        parser.error('record with RICO_PACED=1 using the external Linux guard')
    record(args.run, not args.check_only, args.out)


if __name__ == '__main__':
    main()
