"""Cross-check a portable replay against a complete, indexed numerical audit."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from supplementary.common import need
from .tables import read, render

def verify(portable, published):
    official = read(published)
    need(render(official)==(published/'README.md').read_text(), 'Published table mismatch')
    idx = json.loads((portable/'index.json').read_text())
    need(not idx['numerical'], 'Use the portable audit for this comparison')
    need({name+'.json' for name in official}==set(idx['sha256']), 'File roster mismatch')
    for key,expected in official.items():
        filename=key+'.json'
        raw=(portable/filename).read_bytes()
        need(sha256(raw).hexdigest()==idx['sha256'][filename], 'Portable digest mismatch')
        # Only the measurement stack regenerates the QP optima.
        if key=='hotstart':
            for case in expected['cases']:
                case['reference']=None
                for z in case['records'].values():
                    if 'pairs' in z:
                        z['pairs'].pop('vs_reference',None)
                        z['pairs'].pop('cold_vs_reference',None)
        for flag in ('reference_checked','numerical_recheck','numerical'):
            if flag in expected:
                need(expected[flag] is True)
                expected[flag]=False
        need(json.loads(raw)==expected, 'Replay mismatch '+filename)
    print('Verified',len(official),'shared audit outputs and the full numerical tables.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('portable',type=Path)
    parser.add_argument('published',type=Path)
    args=parser.parse_args()
    verify(args.portable,args.published)
