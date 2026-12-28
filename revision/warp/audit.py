"""Replay the frozen audit, then check paired inputs, ordering and decisions."""
import argparse
import json
from pathlib import Path

import numpy as np

from revision.cuda import audit as frozen
from revision.cuda.__main__ import NAMES, MODES, SIZES, dump
from .generate import DIGESTS, generated, require, sha


def design(folder, expected):
    info = json.loads((folder/'design.json').read_text())
    require(info['source'] == expected, 'source mismatch')
    require(info['hashes'].split() == [expected, info['binary']], 'build mismatch')
    return {k: v for k, v in info.items() if k not in ('binary', 'source', 'hashes')}


def compare_arrays(base, new, label):
    with np.load(base/(label+'.npz'), allow_pickle=False) as a, \
         np.load(new/(label+'.npz'), allow_pickle=False) as b:
        require(set(a) == set(b), 'different array keys')
        for name in a:
            x, y = a[name], b[name]
            require(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(),
                    'different input ' + label + ' ' + name)


def compare_trials(base, new, name, count, warm):
    """Count mismatches and maximum action differences, preserving both raw records."""
    def tracker():
        return dict(n=0, code_mismatches=0, round_mismatches=0, max_dx=0.,
                    dx_gt_1e_minus7=0, bitwise_equal=0)

    def track(record, a, b):
        dx = np.max(abs(a['x'] - b['x']), axis=1)
        record['n'] += len(dx)
        record['max_dx'] = max(record['max_dx'], float(np.max(dx)))
        record['dx_gt_1e_minus7'] += int(np.sum(dx > 1.e-7))
        record['code_mismatches'] += int(np.sum(a['code'] != b['code']))
        record['round_mismatches'] += int(np.sum(a['rounds'] != b['rounds']))
        av = a['x'].view('<u8')
        bv = b['x'].view('<u8')
        record['bitwise_equal'] += int(np.all(av == bv, axis=1).sum())

    with (base/(name+'.raw')).open('rb') as f, (new/(name+'.raw')).open('rb') as g:
        pair = (f, g)
        a, b = [np.fromfile(file, dtype=frozen.SINGLE, count=6*(count+warm)) for file in pair]
        for tag in ('i', 'method'):
            require(np.array_equal(a[tag], b[tag]), 'unmatched single ordering')
        singles = {}
        for i, mode in enumerate(MODES[:3]):
            mask = a['method'] == i
            singles[mode] = tracker()
            track(singles[mode], a[mask], b[mask])
        batches = {}
        for B in SIZES:
            if B > count:
                continue
            rows = batches[str(B)] = {mode:tracker() for mode in MODES[:2]}
            for _ in range(210):
                ma, mb = [np.fromfile(file, dtype=frozen.HEAD, count=1)[0] for file in pair]
                require(all(ma[v] == mb[v] for v in ('i', 'B', 'arm', 'j')),
                        'unmatched batch ordering')
                a, b = [np.fromfile(file, dtype=frozen.ANS, count=B) for file in pair]
                track(rows[MODES[int(ma['arm'])]], a, b)
        require(not f.read(1) and not g.read(1), 'unexpected trailing data')
    return dict(single=singles, batches=batches)


def verify(folder, baseline=None):
    require(__debug__, 'assertions are required in the frozen audit')
    files = generated()
    info = design(folder, sha(files['wbc.cu']))
    document = frozen.verify(folder)
    document['variant'] = json.loads(files['variant.json'])
    if baseline is not None:
        other = design(baseline, DIGESTS['wbc.cu'])
        require(info == other, 'unmatched baseline design or toolchain')
        prior = frozen.verify(baseline)
        paired = {}
        for name in NAMES:
            require(prior['rows'][name]['device'] == document['rows'][name]['device'],
                    'device, runtime or driver mismatch')
            compare_arrays(baseline, folder, name)
            paired[name] = compare_trials(baseline, folder, name, info['count'], info['warm'])
        document['paired'] = dict(baseline_source=prior['source'], baseline_binary=prior['binary'],
                                  includes_warmups=True, input_bytes_and_order_match=True,
                                  rows=paired)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    doc = verify(args.folder, args.baseline)
    dump(args.out, doc)
    for name, r in doc['rows'].items():
        print(name, [(k, v.get('good'), v['median_us']) for k, v in r['single'].items()])
        if 'paired' in doc:
            print('Differences from baseline', doc['paired']['rows'][name]['single'])


if __name__ == '__main__':
    main()
