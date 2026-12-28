"""Single-process benchmark of all sixteen methods through qpsolvers.solve_problem."""
import argparse
import os
from pathlib import Path
from .record import record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=int,choices=(0,1,2),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--check-only',action='store_true',
                   help='untimed one-call preflight at N=10 and 40 only')
    args = p.parse_args()
    if not args.check_only and os.getenv('RICO_PACED')!='1':
        p.error('a timed run requires RICO_PACED=1 and the single-core guard')
    record(args.run,args.check_only,args.out)


if __name__=='__main__':
    main()
