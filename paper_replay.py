"""Rebuild the submitted comparison from the original JSON without timing a solver."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from archive_sensitivity import ROOT, MANIFEST, crossover_data
from paper_check import TABLES, check_pdf, extract_rows

BASELINE = "c0fefbed89a6d5fd8384a32bba1d34a6e541053d"
SOURCES = {
    3: ("results.json",), 4: ("results.json",), 5: ("results.json",),
    6: ("matched_tolerance.json",), 7: ("warmstart_controlled.json",),
    8: ("warmstart_controlled.json",), 9: ("cpp_results.json", "results.json"),
    10: ("results.json",), 11: ("results.json",),
    12: ("gpu_floor.json", "cpp_results.json")
}
FIGURES = {2: "bench_horizon", 3: "fig_crossover", 4: "fig_budget",
           5: "fig_pareto", 6: "fig_defaults"}
EXPECTED_INPUTS = {name for names in SOURCES.values() for name in names} | {
    "seed_study.json", "wbc_urdf.json", "proxqp_recheck_macos.json"}
FRAGMENTS = {f"tab_{entry[0]}.tex" for entry in TABLES.values()}


def verify_files(folder, checksums, expected):
    entries = [line.split() for line in checksums.read_text().splitlines() if line.strip()]
    if len(entries) != len(expected) or {name for _, name in entries} != expected:
        raise ValueError(f"Unexpected file list in {checksums.name}")
    for digest, name in entries:
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}. Check the original release.")
    return {name: digest for digest, name in entries}


def paper_numbers(data):
    """Expose the operands behind common paper lookups, with original definitions."""
    cpp = {r['solver']: r for r in data['cpp_results.json']
           if r['instance'] == 'srbd_mpc_condensed_N40'}
    sweep = data['warmstart_controlled.json']['sweep']
    chosen = next(r for r in sweep if r['perturbation']['sigma'] == 1e-4)
    small = next(r for r in sweep if r['perturbation']['sigma'] == 2e-5)
    probe = small['osqp_check_termination']['1']
    reuse = {}
    for name, r in chosen['results'].items():
        reuse[name] = dict(cold_over_reset=r['cold_ms']/r['reset_ms'],
                           reset_over_warm=r['reset_ms']/r['warm_ms'] if r['warm_ms'] else None,
                           wrapper_ratio=r.get('generic_speedup'))
    return dict(
        formulations=crossover_data(data['results.json']),
        cold_N40=dict(default_ms=cpp['qpOASES']['median_ms'],
                      mpc_ms=cpp['qpOASES_mpc']['median_ms'],
                      default_over_mpc=cpp['qpOASES']['median_ms']/cpp['qpOASES_mpc']['median_ms']),
        hot_mpc_N40_p99_ms=cpp['qpOASES_mpc_hotstart']['p99_ms'],
        table7_step_percent=chosen['perturbation']['median_rel_step']*100,
        table7=reuse,
        table8=dict(step_percent=small['perturbation']['median_rel_step']*100,
                    interval=1, reset=probe['reset'], warm=probe['warm'],
                    reset_over_warm=probe['reset']['median_ms']/probe['warm']['median_ms']),
        table6_reference_contributors={k:list(data['matched_tolerance.json'][k]['reference_solvers'])
                                       for k in ('sparse_N40','wbc')},
        seeds=data['seed_study.json']['seeds'],
        postures=sorted(data['wbc_urdf.json']['instances']),
        proxqp_recheck_version=data['proxqp_recheck_macos.json']['version'])


def index(report):
    lines = ["# Submitted results", "",
             "Replay from eight verified JSON inputs. No new performance measurements.",
             "Nine LaTeX fragments reconstruct ten tables. The hashes compare with the",
             f"original emitters at Git commit `{BASELINE[:7]}`.", "",
             "| Table | File | Body rows | Data |", "|---|---|---:|---|"]
    for n, row in report['tables'].items():
        lines.append(f"| {n} | [{row['file']}]({row['file']}) | {row['rows']} | "
                     + ", ".join(row['sources']) + " |")
    lines.extend(["", "## Plots", ""])
    for n, path in report['figures'].items():
        lines.append(f"- [Figure {n}]({path})")
    pdf = report['pdf_check']
    if pdf:
        lines += ["", f"Matched {pdf['matched_rows']} of {pdf['expected_rows']} displayed body rows "
                  "against the supplied PDF. Captions, headers and graphics are outside this comparison."]
    else:
        lines += ["", "No manuscript PDF was supplied. Only release hashes and table structure were checked."]
    p = report['lookups']
    forms = p['formulations']
    osqp = p['table8']
    lines += ["", "## Reading the archived numbers", "",
              "These checks retain the historical definitions, including the original labels.",
              "The input-specific limits and corrections are documented in the repository README.", "",
              "| Horizon | Best available condensed / sparse | Same eligible backends |",
              "|---:|---:|---:|"]
    for n, ratio, common in zip(forms['horizons'],forms['available']['ratios'],forms['common']['ratios']):
        lines.append(f"| {n} | {ratio:.3f} | {common:.3f} |")
    lines += ["", "Each minimum above can come from a different backend. The second comparison",
              f"restricts both forms to {len(forms['common_solvers'])} shared backends at every horizon.",
              "Eligibility here means the archived status was successful. It does not enforce equal accuracy.",
              "", "Table 7 uses a median relative step of " + f"{p['table7_step_percent']:.3f}%.",
              "", "| Backend | Cold / reset | Reset / warm |", "|---|---:|---:|"]
    for name, row in p['table7'].items():
        ratio = row['reset_over_warm']
        value = f"{ratio:.2f}" if ratio is not None else "unavailable"
        lines.append(f"| {name} | {row['cold_over_reset']:.2f} | {value} |")
    lines += ["", f"Table 8 gives an OSQP reset/warm ratio of {osqp['reset_over_warm']:.2f} "
              f"at a {osqp['step_percent']:.3f}% step, with both intervals fixed at one.",
              "", f"Table 9 gives a cold default/MPC ratio of {p['cold_N40']['default_over_mpc']:.2f} "
              f"at N=40. The hot MPC p99 is {p['hot_mpc_N40_p99_ms']:.3f} ms.",
              "", "See [the machine-readable report](paper_report.json) for input hashes,",
              "lookup operands, per-backend comparisons and the optional PDF check.", ""]
    return "\n".join(lines)


def render(folder, fmt, env):
    for script in ("make_tables.py", "make_figures.py"):
        cmd = [sys.executable, str(ROOT / script), '--outdir', str(folder), '--format', fmt]
        if script == "make_tables.py":
            cmd.append("--include-native-gpu")
        subprocess.run(cmd, check=True, cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
    plots = {n: f"{stem}.{fmt}" for n, stem in FIGURES.items()}
    signature = b"%PDF-" if fmt == 'pdf' else b'\x89PNG\r\n\x1a\n'
    for name in plots.values():
        with (folder / name).open("rb") as f:
            if f.read(len(signature)) != signature:
                raise ValueError(f"Invalid plot {name}")
    return plots


def replay(workdir, fmt='png', pdf=None):
    hashes = verify_files(ROOT, MANIFEST, EXPECTED_INPUTS)
    work = Path(workdir).resolve()
    target = work / 'out'
    if os.path.lexists(target):
        raise FileExistsError(f"{target} already exists. Supply a fresh output directory.")
    data = {n: json.loads((ROOT/n).read_bytes()) for n in hashes}
    numbers = paper_numbers(data)
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix='.paper-') as temp:
        folder = Path(temp) / 'out'
        env = dict(os.environ, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
        env.setdefault('MPLCONFIGDIR', str(Path(temp) / 'mpl'))
        plots = render(folder, fmt, env)
        tables = verify_files(folder, ROOT/'reproducibility/paper_tables.sha256', FRAGMENTS)
        rows = extract_rows(folder)
        if sum(map(len, rows.values())) != 82:
            raise ValueError("Incomplete table body")
        check = check_pdf(folder, pdf) if pdf else None
        verify_files(ROOT, MANIFEST, EXPECTED_INPUTS)
        report = dict(mode="submitted_data_replay", baseline=BASELINE,
                      input_sha256=hashes, fragment_sha256=tables,
                      figures=plots, pdf_check=check, lookups=numbers, tables={
                          n:dict(file=f'tab_{TABLES[n][0]}.tex', rows=len(rows[n]), sources=SOURCES[n])
                          for n in TABLES})
        (folder/'paper_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n',
                                                encoding='utf-8')
        (folder/'INDEX.md').write_text(index(report), encoding='utf-8')
        # Reserve the final name exclusively, including against concurrent replays.
        target.mkdir()
        for item in folder.iterdir():
            with item.open('rb') as src, (target/item.name).open('xb') as dst:
                shutil.copyfileobj(src, dst)
    print(f"Verified 8 original inputs, 9 TeX fragments, 82 body rows and 5 plots. See {target/'INDEX.md'}")
    if check:
        print(f"PDF rows matched: {check['matched_rows']}/{check['expected_rows']}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Fresh runs: bash run_all.sh --measure --help")
    parser.add_argument('workdir', type=Path, nargs='?', default='qpbench_run')
    parser.add_argument('--format', choices=('png','pdf'), default='png')
    parser.add_argument('--pdf', type=Path, help="optional local manuscript PDF, needs pdftotext")
    parser.add_argument('--verify-only', action='store_true', help="verify eight original files using Python alone")
    args = parser.parse_args()
    try:
        if args.verify_only:
            if args.pdf:
                parser.error("--pdf needs rendered rows. Omit --verify-only.")
            verify_files(ROOT, MANIFEST, EXPECTED_INPUTS)
            print("8/8 original JSON checksums verified. No PDF or table comparison requested.")
        else:
            replay(args.workdir, args.format, args.pdf)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")


if __name__ == "__main__":
    main()
