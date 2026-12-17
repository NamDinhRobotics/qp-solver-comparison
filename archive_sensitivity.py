"""Read the frozen archive and compare the two Python MPC solver rosters.

The checksum is a guard against applying historical captions to a new run.
A new benchmark must use the prospective reporting tools.
"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "reproducibility" / "HISTORICAL_ARTIFACT_CHECKSUMS.sha256"
HORIZONS = (10, 20, 30, 40)


def archived(path, name):
    digests = {file: digest for digest, file in
               (row.split() for row in MANIFEST.read_text().splitlines())}
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digests[name]:
        raise ValueError(f"{path} does not match archived {name}. "
                         "Use repro_report.py for prospective results.")
    return json.loads(raw)


def prepare_outputs(outdir, names):
    root = Path(outdir)
    root.mkdir(exist_ok=True, parents=True)
    for name in names:
        target = root / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to replace {target}. Choose a fresh output directory.")


def save_figure(fig, outdir, stem, fmt):
    # Exclusive creation also protects against a race after the batch preflight.
    metadata = {"CreationDate": None, "ModDate": None} if fmt == "pdf" else None
    with (Path(outdir) / f"{stem}.{fmt}").open("xb") as stream:
        fig.savefig(stream, format=fmt, dpi=220, metadata=metadata)


def crossings(horizons, ratios):
    """Strictly bracketed linear estimates. Report a sampled tie separately."""
    if not horizons or len(horizons) != len(ratios):
        raise ValueError("Missing horizon or ratio")
    if any(not math.isfinite(v) or v <= 0 for v in (*horizons, *ratios)):
        raise ValueError("Positive finite horizons and ratios required")
    if any(a >= b for a, b in zip(horizons, horizons[1:])):
        raise ValueError("Expected strictly increasing horizons")
    estimates = []
    for lo, hi, a, b in zip(horizons, horizons[1:], ratios, ratios[1:]):
        if a < 1 < b or b < 1 < a:
            estimates.append((lo, hi, lo + (1 - a) * (hi - lo) / (b - a)))
    return {"brackets": estimates, "ties": [h for h, v in zip(horizons, ratios) if v == 1]}


def crossover_data(res):
    """Use status as archived. Neither roster enforces a shared residual target."""
    timing = {}
    for n in HORIZONS:
        for form in ("sparse", "condensed"):
            rows = res["instances"][f"srbd_mpc_{form}_N{n}"]["rows"]
            valid = {s: row["median_ms"] for s, row in rows.items() if row.get("status") == "ok"}
            if not valid or any(not math.isfinite(t) or t <= 0 for t in valid.values()):
                raise ValueError(f"Missing or invalid timing at N={n}, form={form}")
            timing[n, form] = valid
    common = sorted(set.intersection(*(set(row) for row in timing.values())))
    if not common:
        raise ValueError("No solver has status ok for every horizon and form")
    data = {"horizons": HORIZONS, "common_solvers": common,
            "excluded_from_common": sorted(set.union(*(set(row) for row in timing.values())) - set(common))}
    for name in ("available", "common"):
        series = {"sparse": [], "condensed": [], "ratios": []}
        for n in HORIZONS:
            for form in ("sparse", "condensed"):
                times = timing[n, form]
                solver = min(common if name == "common" else times, key=times.get)
                series[form].append((solver, times[solver]))
            series["ratios"].append(series["condensed"][-1][1] / series["sparse"][-1][1])
        series.update(crossings(HORIZONS, series["ratios"]))
        data[name] = series
    data["within_solver"] = {}
    for solver in common:
        ratios = [timing[n, "condensed"][solver] / timing[n, "sparse"][solver] for n in HORIZONS]
        data["within_solver"][solver] = dict(ratios=ratios, **crossings(HORIZONS, ratios))
    return data


if __name__ == "__main__":
    print(json.dumps(crossover_data(archived(ROOT / "results.json", "results.json")), indent=2))
