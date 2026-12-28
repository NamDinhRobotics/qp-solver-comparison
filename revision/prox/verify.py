"""Portable comparison of a saved Linux ProxQP summary with a local replay.

The original recorder and checker are retained byte-for-byte. ARM and x86
BLAS kernels can differ in the order or fusion of a nearly cancelling dot
product on the contradictory controls. Bound that discrepancy explicitly.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from check import analyse, compare, require


def compare_summaries(saved, current):
    require(saved.keys() == current.keys(), "Inconsistent root keys")
    compare({k: v for k, v in saved.items() if k not in ("rows", "baseline")},
            {k: v for k, v in current.items() if k not in ("rows", "baseline")})
    # Each column of the raw friction matrix has at most six nonzero entries.
    # Its absolute column sum is <= 4*.6+2=4.4. Row multipliers are <= 1.
    # A dot product has absolute forward error <= gamma_6 * 4.4 * ||z||_inf.
    # Two orders of summation differ by no more than twice that quantity.
    unit = np.finfo(np.float64).eps / 2.
    factor = 2. * (6. * unit / (1. - 6. * unit)) * 4.4
    seen = []
    for section in ("rows", "baseline"):
        for old, new in zip(saved[section], current[section], strict=True):
            x, y = old.copy(), new.copy()
            if x["control"] and x.get("signed_trigger"):
                # This field is an independent direct-product error. It does
                # not occur in the solver's stopping condition.
                diag1 = x["signed_trigger"].copy()
                diag2 = y["signed_trigger"].copy()
                field = "test_vector_error_inf"
                a, b = diag1.pop(field), diag2.pop(field)
                require(min(a, b) >= 0., "Negative absolute error")
                bound = factor * diag1["dz_inf"]
                require(abs(a-b) <= max(1.e-10, bound), "Direct transpose product discrepancy")
                x["signed_trigger"], y["signed_trigger"] = diag1, diag2
                if abs(a-b) > 1.e-10:
                    seen.append(dict(N=x["N"], backend=x["backend"], eps=x["eps"],
                                     absolute_difference=abs(a-b), rounding_bound=float(bound)))
            compare(x, y)
    return seen


def verify(root):
    current = analyse(root)
    saved = json.loads((root / "summary.json").read_text())
    differences = compare_summaries(saved, current)
    return current, differences


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mpc", type=Path, nargs="+")
    args = p.parse_args()
    for root in args.mpc:
        result, differences = verify(root)
        compact = {k: v for k, v in result.items() if k not in ("rows", "baseline")}
        compact["signed_contradiction_roundoff"] = differences
        print(json.dumps(compact, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
