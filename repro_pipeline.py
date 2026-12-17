"""Run a new, attributable measurement set in a directory that does not exist.

The full profile executes the published instance roster with the repaired
harnesses. The smoke profile checks integration with small instances; its timings
are not evidence for the paper's performance claims. No historical lock is
inferred from the environment observed here.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import math
import os
import pathlib
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

from repro_config import EXPECTED_SOLVERS, NATIVE_SOLVERS, NATIVE_CONFIGURATIONS, DISTRIBUTIONS

HERE = pathlib.Path(__file__).resolve().parent
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')
HISTORICAL_FILES = ('results.json', 'cpp_results.json', 'warmstart_controlled.json',
                    'matched_tolerance.json', 'seed_study.json', 'wbc_urdf.json',
                    'gpu_floor.json', 'proxqp_recheck_macos.json')
NATIVE_REFS = ('EIGEN_REF', 'QPMAD_REF', 'QPOASES_REF', 'EIQUADPROG_REF',
               'JRL_CMAKEMODULES_REF')
PLAN = ('preflight', 'python', 'export', 'native_deps', 'native_build', 'native',
        'proxqp_recheck', 'warmstart', 'matched', 'seed', 'urdf', 'gpu', 'report')


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    """A failed serialization leaves neither a partial manifest nor a temp file."""
    path = pathlib.Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
            tmp = pathlib.Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def output(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def affinity():
    return sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None


def parse_cpu_list(value):
    result = set()
    for token in value.split(','):
        if not re.fullmatch(r'\d+(?:-\d+)?', token):
            raise ValueError('CPU list must contain comma-separated nonnegative IDs or ranges')
        bounds = [int(x) for x in token.split('-')]
        lo, hi = bounds[0], bounds[-1]
        if hi < lo or hi - lo > 65536:
            raise ValueError('Invalid CPU range')
        result.update(range(lo, hi + 1))
    if not result:
        raise ValueError('Empty CPU list')
    return sorted(result)


def strict_json(path):
    def reject_constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON member: ' + key)
            result[key] = value
        return result
    value = json.loads(pathlib.Path(path).read_text(), parse_constant=reject_constant,
                       object_pairs_hook=unique_object)
    def finite(node):
        if isinstance(node, float) and not math.isfinite(node):
            raise ValueError('Nonfinite JSON number')
        if isinstance(node, dict):
            for item in node.values():
                finite(item)
        elif isinstance(node, list):
            for item in node:
                finite(item)
    finite(value)
    return value


class RunInterrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum


def terminate_process(process):
    if process.poll() is not None:
        return
    if os.name == 'posix':
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=5)


def run_command(argv, *, cwd, env, stdout, stderr, timeout):
    process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stdout,
                               stderr=stderr, start_new_session=(os.name == 'posix'))
    try:
        return process.wait(timeout=timeout)
    except BaseException:
        terminate_process(process)
        raise


def package_versions(names):
    result = {}
    for name in names:
        try:
            result[name] = md.version(DISTRIBUTIONS.get(name, name))
        except md.PackageNotFoundError:
            result[name] = None
    return result


@contextmanager
def native_cache_lock(root):
    """Use the same lock as both build scripts; never remove another user's lock."""
    lock = pathlib.Path(root) / '.build_lock'
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError('Native cache is busy; cannot snapshot its provenance') from exc
    try:
        yield
    finally:
        lock.rmdir()


def check_native_generation(root, generation, expected_manifest_sha=None):
    """Validate one immutable generation, independent of mutable cache HEADs."""
    root = pathlib.Path(root).resolve()
    generation = pathlib.Path(generation).resolve(strict=True)
    generation.relative_to(root)
    metadata_path = generation / 'binary_manifest.json'
    if expected_manifest_sha and sha(metadata_path) != expected_manifest_sha:
        raise RuntimeError('Native binary manifest differs from its build receipt')
    metadata = strict_json(metadata_path)
    if metadata.get('schema') != 2 or metadata.get('binary_generation') != str(generation):
        raise RuntimeError('Native binary needs rebuilding with generation-bound provenance')
    deps = pathlib.Path(metadata['dependency_generation']).resolve(strict=True)
    deps.relative_to(root)
    if sha(generation / 'cpp_bench') != metadata['binary_sha256']:
        raise RuntimeError('Native executable differs from its binary manifest')
    for filename, digest in metadata['inputs'].items():
        path = pathlib.Path(filename).resolve(strict=True)
        if not (path.is_relative_to(generation) or path.is_relative_to(deps)):
            raise RuntimeError('Native input is not pinned to its recorded generation: ' + filename)
        if sha(path) != digest:
            raise RuntimeError('Native build input changed: ' + filename)
    if sha(deps / 'versions.txt') != metadata['dependency_manifest_sha256']:
        raise RuntimeError('Native dependency manifest differs from the binary build')
    if sha(deps / 'build_provenance.json') != metadata['dependency_provenance_sha256']:
        raise RuntimeError('Native dependency provenance differs from the binary build')
    return generation, deps, metadata


def check_native_ready(root):
    """Convenience check of the current generation; execution uses a run snapshot."""
    root = pathlib.Path(root)
    with native_cache_lock(root):
        for marker in ('build_incomplete', 'binary_build_incomplete'):
            if (root / marker).exists():
                raise RuntimeError('Native generation is not ready: ' + marker)
        return check_native_generation(root, root / 'binary_current')


def snapshot_native_build(root, work, receipt_path, requested_refs=None):
    """Copy the binary named by this run's build receipt under the cache lock.

    A later cache build may switch current pointers or source checkouts. It
    cannot switch this run's executable or the provenance attached to it.
    """
    root, work = pathlib.Path(root), pathlib.Path(work)
    with native_cache_lock(root):
        receipt = strict_json(receipt_path)
        generation, deps, metadata = check_native_generation(
            root, receipt['binary_generation'], receipt['binary_manifest_sha256'])
        if (receipt['dependency_generation'] != str(deps)
                or receipt['binary_sha256'] != metadata['binary_sha256']):
            raise RuntimeError('Native build receipt has inconsistent generation bindings')
        build = strict_json(deps / 'build_provenance.json')
        ref_names = {'eigen':'EIGEN_REF', 'qpmad':'QPMAD_REF', 'qpOASES':'QPOASES_REF',
                     'eiquadprog':'EIQUADPROG_REF', 'jrl-cmakemodules':'JRL_CMAKEMODULES_REF'}
        for name, variable in ref_names.items():
            requested = (requested_refs or {}).get(variable)
            if requested and re.fullmatch('[0-9a-fA-F]{40}', requested):
                if build['dependencies'][name]['commit'].lower() != requested.lower():
                    raise RuntimeError('Native generation differs from requested commit: ' + name)
        destination = work / 'native'
        destination.mkdir()
        pairs = ((generation/'cpp_bench', destination/'cpp_bench'),
                 (generation/'binary_manifest.json', work/'native_binary.json'),
                 (deps/'versions.txt', work/'native_versions.txt'),
                 (deps/'build_provenance.json', work/'native_dependencies.json'))
        files = {}
        for source, target in pairs:
            if target.exists():
                raise FileExistsError(target)
            shutil.copy2(source, target)
            files[str(target)] = sha(target)
            if files[str(target)] != sha(source):
                raise RuntimeError('Native snapshot copy differs from its source')
        snapshot = dict(source_binary_generation=str(generation),
                        source_dependency_generation=str(deps), copied_utc=utc(),
                        executable=str(destination/'cpp_bench'),
                        binary_sha256=metadata['binary_sha256'], files=files)
        validate_native_snapshot(snapshot)
        return snapshot


def validate_native_snapshot(snapshot):
    """Check the run-owned files only; cache generation changes are irrelevant."""
    if snapshot['files'].get(snapshot['executable']) != snapshot['binary_sha256']:
        raise RuntimeError('Native snapshot executable is not bound to its manifest')
    for filename, digest in snapshot['files'].items():
        if sha(filename) != digest:
            raise RuntimeError('Native run snapshot changed: ' + filename)


def validate_python_attempts(row, expected):
    if row['n_expected'] != expected:
        raise ValueError('Python expected count differs from the selected protocol')
    count = row['n_attempted']
    if (not 0 <= row['n_ok'] <= count <= expected
            or row['n_ok'] + row['n_failed'] != count
            or len(row['attempts']) != count
            or row.get('n_unattempted', 0) != expected - count):
        raise ValueError('Inconsistent Python attempt accounting')
    if sum(attempt['status'] == 'ok' for attempt in row['attempts']) != row['n_ok']:
        raise ValueError('Python attempt statuses differ from success count')
    if row['status'] == 'ok' and (count != expected or row['n_failed'] or row['warmup_failed']):
        raise ValueError('An incomplete Python record was marked successful')


def validate_native_warmup(row, expected):
    """Check warmups separately from the one initialization of a hot chain.

    A failed hot-start chain can stop before all warmups are attempted. Its
    recorded initialization/warmup failure is evidence of that early stop,
    not permission to label an incomplete successful run as complete.
    """
    warmup = row['warmup']
    initialization = row['initialization']
    hot = row['solver'] in ('qpOASES_hotstart', 'qpOASES_mpc_hotstart')
    if len(initialization) != (1 if hot else 0):
        raise ValueError('Inconsistent native initialization count')
    if len(warmup) > expected:
        raise ValueError('Native warmup count exceeds the selected protocol')
    complete_warmup = len(warmup) == expected
    if (row['status'] == 'ok' or not hot or row['n_attempted']) and not complete_warmup:
        raise ValueError('Native warmup count differs from the selected protocol')
    failures = sum(not attempt['ok'] for attempt in warmup + initialization)
    if failures != row['warmup_failed']:
        raise ValueError('Native warmup/initialization failure accounting differs')
    if hot:
        if not initialization[0]['ok'] and (warmup or row['n_attempted']):
            raise ValueError('Native hot-start chain continued after failed initialization')
        if not complete_warmup and not failures:
            raise ValueError('Native hot-start warmups ended without a recorded failure')
        if any(not attempt['ok'] for attempt in warmup) and row['n_attempted']:
            raise ValueError('Native hot-start chain continued after a failed warmup')


def run(work, profile='full', native_root=None, with_urdf=None, with_gpu=None,
        stage_timeout=None):
    if profile not in ('full', 'smoke'):
        raise ValueError('Unknown measurement profile')
    work = pathlib.Path(work).absolute()
    # Refuse reuse before touching any existing path or historical output.
    work.mkdir(exist_ok=False)
    work = work.resolve()
    (work / 'logs').mkdir()
    (work / 'out').mkdir()
    py = sys.executable
    smoke = profile == 'smoke'
    warmup = 1 if smoke else 3
    requested_optional = {
        'urdf': bool(with_urdf),
        'gpu': bool(with_gpu),
    }
    record = dict(
        schema=3, kind='smoke_validation' if smoke else 'prospective_measurement',
        profile=profile, historical_reproduction=False,
        timing_claims_allowed=not smoke, started=utc(), state='running',
        workdir=str(work), expected_python_solvers=list(EXPECTED_SOLVERS),
        expected_native_solvers=list(NATIVE_SOLVERS),
        expected_native_configurations=list(NATIVE_CONFIGURATIONS),
        stages={name: dict(state='queued', required=name not in ('urdf', 'gpu'))
                for name in PLAN},
    )
    manifest = work / 'run_manifest.json'
    atomic_json(manifest, record)
    pin = []
    child_env = os.environ.copy()
    child_env.update({name: '1' for name in THREADS})
    child_env['PYTHON'] = py
    child_env['QPBENCH_RECORD_ATTEMPTS'] = '1'
    child_env['QPBENCH_PROFILE'] = profile
    # The recorded profile owns this value; an inherited standalone-harness
    # override must not silently change the protocol executed by run_all.
    child_env['QPBENCH_NATIVE_WARMUP'] = str(warmup)
    native_root = pathlib.Path(native_root or os.getenv('QPBENCH_NATIVE_ROOT')
                               or work / 'cpp').absolute()
    child_env['CPP_ROOT'] = str(native_root)
    child_env['QPBENCH_NATIVE_BUILD_RECEIPT'] = str(work/'native_build_receipt.json')
    native_snapshot = None
    completed_normally = False
    interruption = None
    fatal = None
    previous_handlers = {}
    historical_before = {}

    def save():
        atomic_json(manifest, record)

    def historical_hashes():
        return {name: sha(HERE / name) for name in HISTORICAL_FILES if (HERE / name).is_file()}

    def source_hashes():
        return {str(path.relative_to(HERE)): sha(path)
                for path in sorted(HERE.glob('*')) if path.is_file()
                and path.suffix in ('.py', '.sh', '.cpp', '.txt', '.hpp', '.inc')}

    def script(name, *args):
        return pin + [py, str(HERE / name), *map(str, args)]

    def stage(name, argv, artifact=None, *, stdout_artifact=False, requires=(),
              validator=None, prepare=None):
        item = record['stages'][name]
        if any(record['stages'][dependency]['state'] != 'ok' for dependency in requires):
            item.update(state='blocked', reason='Prerequisite did not complete',
                        prerequisites=list(requires), ended=utc())
            save()
            return False
        partial = work / (artifact + '.partial') if artifact else None
        command = [str(arg).replace('@OUT@', str(partial)) if partial else str(arg)
                   for arg in argv]
        item.update(state='running', started=utc(), command=command, cwd=str(work))
        save()
        try:
            if prepare:
                prepare()
            with (work / 'logs' / (name + '.log')).open('w') as log:
                if stdout_artifact:
                    with partial.open('x') as result_stream:
                        code = run_command(command, cwd=work, env=child_env,
                                           stdout=result_stream, stderr=log,
                                           timeout=stage_timeout)
                else:
                    code = run_command(command, cwd=work, env=child_env,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       timeout=stage_timeout)
            item['returncode'] = code
            if code:
                raise RuntimeError('Process exited with code ' + str(code))
            if partial is not None:
                value = strict_json(partial)
                if validator:
                    validator(value)
                destination = work / artifact
                if destination.exists():
                    raise FileExistsError(destination)
                os.replace(partial, destination)
                item.update(artifact=artifact, sha256=sha(destination))
            elif validator:
                validator(None)
            item['state'] = 'ok'
        except Exception as exc:
            item.update(state='failed', reason=type(exc).__name__ + ': ' + str(exc))
        item['ended'] = utc()
        save()
        return item['state'] == 'ok'

    def validate_python(value):
        present = set(value['env']['available_solvers'])
        missing = set(EXPECTED_SOLVERS) - present
        record['available_python_solvers'] = sorted(present)
        record['missing_python_solvers'] = sorted(missing)
        if missing:
            raise ValueError('Missing expected solvers: ' + ', '.join(sorted(missing)))
        expected = {'wbc_id'} | {f'srbd_mpc_{form}_N{n}'
                                for form in ('sparse', 'condensed') for n in horizons}
        if set(value['instances']) != expected:
            raise ValueError('Python instance roster differs from the selected profile')
        failures = []
        for instance, data in value['instances'].items():
            if set(data['rows']) != set(EXPECTED_SOLVERS):
                raise ValueError('Missing or extra solver rows for ' + instance)
            for solver, row in data['rows'].items():
                validate_python_attempts(row, repeats * (4 if instance == 'wbc_id' else 1))
                if row['status'] != 'ok':
                    failures.append(dict(instance=instance, solver=solver, status=row['status']))
        record['python_solver_record_failures'] = failures
        # Solver failures are data. They remain visible and cannot become latency wins.

    def validate_export(_):
        paths = sorted((work / 'problems_txt').glob('*.txt'))
        expected = {'wbc_id'} | {f'srbd_mpc_condensed_N{n}' for n in horizons}
        if {path.stem for path in paths} != expected:
            raise ValueError('Exported native instance roster is incomplete')
        if any(path.stat().st_size == 0 for path in paths):
            raise ValueError('Empty exported instance')
        record['exported_instances_sha256'] = {path.name: sha(path) for path in paths}

    def validate_native(value):
        instances = {'wbc_id'} | {f'srbd_mpc_condensed_N{n}' for n in horizons}
        expected = {(instance, solver) for instance in instances
                    for solver in NATIVE_CONFIGURATIONS}
        got = {(row['instance'], row['solver']) for row in value}
        if got != expected or len(value) != len(expected):
            raise ValueError('Missing, extra, or duplicate native result records')
        failures = []
        for row in value:
            validate_native_warmup(row, warmup)
            if row['solver'].endswith('_hotstart'):
                reset = row['paired_reset']
                validate_native_warmup(reset, warmup)
                if (reset['n_expected'] != native_repeats or reset['n_attempted'] != native_repeats
                        or len(reset['attempts']) != native_repeats
                        or sum(a['ok'] for a in reset['attempts']) != reset['n_ok']):
                    raise ValueError('Incorrect fresh-init attempt count')
                for leg in (row, reset):
                    for i, a in enumerate(leg['warmup'] + leg['attempts']):
                        if a.get('linear_term_index') != i:
                            raise ValueError('Unpaired qpOASES linear terms')
                pairs = sum(x['ok'] and y['ok'] for x,y in zip(row['attempts'], reset['attempts']))
                if row['pair_quality']['n_paired'] != pairs:
                    raise ValueError('Incorrect qpOASES pair count')
                if reset['status'] != 'ok':
                    failures.append({key: reset[key] for key in ('instance', 'solver', 'status')})
            if (row['n_expected'] != native_repeats
                    or len(row['attempts']) != row['n_attempted']
                    or not 0 <= row['n_ok'] <= row['n_attempted'] <= native_repeats):
                raise ValueError('Inconsistent native attempt accounting')
            if sum(bool(a['ok']) for a in row['attempts']) != row['n_ok']:
                raise ValueError('Native attempt statuses differ from success count')
            if row['status'] == 'ok':
                if row['n_ok'] != native_repeats or row['warmup_failed']:
                    raise ValueError('A partial native record was marked successful')
            else:
                failures.append({key: row[key] for key in ('instance', 'solver', 'status')})
        record['native_solver_record_failures'] = failures
        record['native_solvers_exercised'] = list(NATIVE_SOLVERS)

    def validate_gpu(value):
        if value.get('status') != 'ok':
            raise ValueError('GPU measurement unavailable: ' + str(value.get('status')))

    def collect_native_provenance(_):
        nonlocal native_snapshot
        native_snapshot = snapshot_native_build(
            native_root, work, work/'native_build_receipt.json',
            record['native_requested_refs'])
        record['native_execution'] = native_snapshot

    def mark_signal(signum, frame):
        raise RunInterrupted(signum)

    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.signal(sig, mark_signal)
        preflight = record['stages']['preflight']
        preflight.update(state='running', started=utc())
        save()
        historical_before = historical_hashes()
        record['historical_artifacts_before'] = historical_before
        record.update(
            commit=output('git', '-C', str(HERE), 'rev-parse', 'HEAD'),
            git_status=output('git', '-C', str(HERE), 'status', '--porcelain'),
            platform=platform.platform(), python=sys.version, executable=py,
            python_implementation=platform.python_implementation(),
            packages=sorted((d.metadata.get('Name') or 'unknown', d.version)
                            for d in md.distributions()),
            solver_versions=package_versions(EXPECTED_SOLVERS),
            cpu=output('lscpu'), compiler=output(os.getenv('CXX', 'g++'), '--version'),
            cmake=output(os.getenv('CMAKE', 'cmake'), '--version'), native_root=str(native_root),
            native_requested_refs={name: os.getenv(name) for name in NATIVE_REFS},
            threading={name: child_env[name] for name in THREADS},
            sources=source_hashes(),
        )
        requested = os.getenv('QPBENCH_CPUS')
        allowed = affinity()
        selected = parse_cpu_list(requested) if requested else None
        record.update(affinity_parent=allowed, affinity_requested=requested)
        if selected is not None:
            if allowed is None or not shutil.which('taskset'):
                raise RuntimeError('Explicit CPU affinity needs sched_getaffinity and taskset')
            if not set(selected) <= set(allowed):
                raise ValueError('Requested CPUs are outside the allowed affinity: '
                                 + str(sorted(set(selected) - set(allowed))))
            pin = ['taskset', '-c', ','.join(map(str, selected))]
            actual = json.loads(subprocess.check_output(
                pin + [py, '-c', 'import json,os; print(json.dumps(sorted(os.sched_getaffinity(0))))'],
                text=True))
            if actual != selected:
                raise RuntimeError('Worker affinity differs from the complete requested set')
            record['affinity_worker'] = actual
        else:
            record['affinity_worker'] = allowed
        freeze = output(py, '-m', 'pip', 'freeze', '--all')
        (work / 'environment_observed.txt').write_text(
            (freeze if freeze is not None else '# pip freeze unavailable') + '\n')
        lock = os.getenv('QPBENCH_PYTHON_LOCK')
        strict = os.getenv('QPBENCH_REQUIRE_LOCK') == '1'
        record['strict_new_environment_lock'] = strict
        if strict:
            if freeze is None or not lock:
                raise RuntimeError('Strict run requires a complete observed Python lock')
            requested_freeze = pathlib.Path(lock).read_text()
            if sorted(requested_freeze.splitlines()) != sorted(freeze.splitlines()):
                raise RuntimeError('Installed environment differs from the supplied Python lock')
            if any(not re.fullmatch('[0-9a-fA-F]{40}', os.getenv(name, '')) for name in NATIVE_REFS):
                raise RuntimeError('Strict run requires all five full native build-dependency commit SHAs')
            record['python_lock_sha256'] = sha(lock)
        if stage_timeout is None and os.getenv('QPBENCH_STAGE_TIMEOUT'):
            stage_timeout = float(os.environ['QPBENCH_STAGE_TIMEOUT'])
        if stage_timeout is not None and (not math.isfinite(stage_timeout) or stage_timeout <= 0):
            raise ValueError('Stage timeout must be finite and positive')
        record['stage_timeout_seconds'] = stage_timeout
        horizons = [2] if smoke else [10, 20, 30, 40]
        csv_horizons = ','.join(map(str, horizons))
        repeats = 2 if smoke else 100
        native_repeats = repeats
        record['protocol'] = dict(
            horizons=horizons, python_repeats=repeats, python_wbc_repeats=4*repeats,
            native_repeats=native_repeats,
            warmup=warmup, native_warmup=warmup, seeds=[0, 1] if smoke else list(range(5)),
            warmstart_horizon=2 if smoke else 10, warmstart_steps=4 if smoke else 60,
            warmstart_reps=2 if smoke else 3,
        )
        preflight.update(state='ok', ended=utc())
        save()
        stage('python', script('run_bench.py', '--repeats', repeats, '--warmup', warmup,
                               '--horizons', csv_horizons, '--overhead-repeats',
                               2 if smoke else 200, '--out', '@OUT@'),
              'results.json', validator=validate_python)
        stage('export', script('export_problems.py', '--horizons', csv_horizons,
                               '--outdir', work / 'problems_txt'), validator=validate_export)
        stage('native_deps', ['bash', str(HERE / 'build_deps.sh')])
        stage('native_build', ['bash', str(HERE / 'build_cpp_bench.sh')],
              requires=('native_deps',), validator=collect_native_provenance)
        executable = native_snapshot['executable'] if native_snapshot else str(native_root/'cpp_bench')
        stage('native', pin + [executable, str(native_repeats),
                              *map(str, sorted((work/'problems_txt').glob('*.txt')))],
              'cpp_results.json', stdout_artifact=True, requires=('export', 'native_build'),
              validator=validate_native, prepare=lambda: validate_native_snapshot(native_snapshot))
        stage('proxqp_recheck', script('proxqp_version_check.py', '@OUT@',
                                      '--horizons', csv_horizons), 'proxqp_recheck.json')
        stage('warmstart', script('warmstart_controlled.py', '--steps', 4 if smoke else 60,
                                 '--horizon', 2 if smoke else 10, '--reps', 2 if smoke else 3,
                                 '--sigmas', '0,1e-4' if smoke else '0,2e-5,1e-4,5e-4,2e-3',
                                 '--out', '@OUT@'), 'warmstart_controlled.json')
        stage('matched', script('matched_tolerance.py', '--repeats', 2 if smoke else 60,
                               '--warmup', warmup, '--horizon', 2 if smoke else 40,
                               '--out', '@OUT@'), 'matched_tolerance.json')
        stage('seed', script('seed_study.py', '--seeds', '0,1' if smoke else '0,1,2,3,4',
                            '--repeats', repeats, '--ws-steps', 4 if smoke else 60,
                            '--horizon', 2 if smoke else 10, '--warmup', warmup,
                            '--out', '@OUT@'), 'seed_study.json')
        for name in ('urdf', 'gpu'):
            if not requested_optional[name]:
                record['stages'][name].update(state='skipped',
                    reason='Not requested for this run profile', ended=utc())
                save()
            elif name == 'urdf':
                stage(name, script('wbc_urdf.py', '--robot', 'go2',
                                   '--repeats', 2 if smoke else 200, '--out', '@OUT@'),
                      'wbc_urdf.json')
            else:
                stage(name, script('gpu_floor.py'), 'gpu_floor.json',
                      stdout_artifact=True, validator=validate_gpu)
        record['measurement_state'] = ('complete' if all(
            row['state'] in ('ok', 'skipped') for name, row in record['stages'].items()
            if name != 'report') else 'partial')
        save()
        # Prospective reports consume only this run. Historical figure/table
        # emitters remain available for replay of the original artifacts.
        stage('report', script('repro_report.py', '--workdir', work, '--outdir', work/'out'))
        completed_normally = True
    except RunInterrupted as exc:
        interruption = exc.signum
        record['interrupted_signal'] = exc.signum
    except KeyboardInterrupt:
        interruption = signal.SIGINT
        record['interrupted_signal'] = int(signal.SIGINT)
    except Exception as exc:
        fatal = type(exc).__name__ + ': ' + str(exc)
        record['reason'] = fatal
    finally:
        for sig, old in previous_handlers.items():
            signal.signal(sig, old)
        reason = ('Run interrupted' if interruption else fatal or 'Run did not complete')
        for row in record['stages'].values():
            if row['state'] == 'running':
                row.update(state='interrupted' if interruption else 'failed',
                           reason=reason, ended=utc())
            elif row['state'] == 'queued':
                row.update(state='blocked', reason=reason, ended=utc())
        historical_after = historical_hashes()
        record['historical_artifacts_after'] = historical_after
        record['historical_artifacts_unchanged'] = historical_before == historical_after
        if historical_before != historical_after:
            fatal = 'Historical artifacts changed during execution'
            record['reason'] = fatal
        record['sources_after'] = source_hashes()
        record['sources_unchanged'] = record.get('sources', {}) == record['sources_after']
        if not record['sources_unchanged']:
            fatal = 'Benchmark sources changed during execution'
            record['reason'] = fatal
        artifacts = [path for path in work.iterdir() if path.is_file()
                     and not path.is_symlink() and path != manifest]
        for folder in ('logs', 'out', 'problems_txt', 'native'):
            if (work/folder).exists():
                artifacts.extend(path for path in (work/folder).rglob('*')
                                 if path.is_file() and not path.is_symlink())
        record['artifacts'] = {str(path.relative_to(work)): sha(path)
                               for path in sorted(artifacts)}
        bad = [name for name, row in record['stages'].items()
               if row['state'] not in ('ok', 'skipped')]
        record.update(failed_or_blocked=bad, ended=utc(),
            state=('interrupted' if interruption else 'failed' if fatal
                   else 'partial' if bad or not completed_normally else 'complete'))
        save()
    print('Run state:', record['state'], '| profile:', profile, '| manifest:', manifest)
    if interruption:
        return 128 + int(interruption)
    if fatal:
        return 2
    return 1 if record['state'] != 'complete' else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workdir', nargs='?', default='qpbench_run')
    parser.add_argument('--profile', choices=('full', 'smoke'), default='full')
    parser.add_argument('--native-root', type=pathlib.Path,
                        help='Explicit clean dependency cache; each run rebuilds and records it')
    parser.add_argument('--with-urdf', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--with-gpu', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--stage-timeout', type=float)
    args = parser.parse_args()
    return run(args.workdir, args.profile, args.native_root,
               args.with_urdf, args.with_gpu, args.stage_timeout)


if __name__ == '__main__':
    sys.exit(main())
