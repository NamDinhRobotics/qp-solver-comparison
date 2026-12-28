"""Order-independent comparison of complete threadpoolctl observations."""
import json


def blas_inventory(rows):
    # The loader's discovery order can vary between fresh processes. Keep
    # versions, thread counts, all extra fields, and duplicate libraries.
    return sorted(rows, key=lambda row: json.dumps(row, sort_keys=True, allow_nan=False))
