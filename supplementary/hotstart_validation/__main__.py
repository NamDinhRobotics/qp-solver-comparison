"""Perturbed-g replay, same input for both members of each pair."""
import argparse, hashlib, json, os, subprocess, tempfile
from pathlib import Path
import export_problems, problems

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--run',type=int,choices=range(3),required=True)
    args=ap.parse_args()
    args.out.mkdir()
    binary=Path(os.environ['QPBENCH_NATIVE_BINARY']).resolve(strict=True)
    def digest(): return hashlib.sha256(binary.read_bytes()).hexdigest()
    meta=dict(binary_sha256=digest(),run=args.run,seed=args.run,warmup=3,inputs=[])
    with tempfile.TemporaryDirectory() as tmp:
        for n in [10,20,30,40,None]:
            d=problems.srbd_mpc(horizon=n,form='condensed',seed=args.run) if n else problems.wbc_id(seed=args.run)
            name=d['meta']['name']
            path=Path(tmp)/(name+'.txt')
            item=export_problems.dump(path,d)
            item['seed']=args.run
            meta['inputs'].append(item)
            reps=100 if args.run==0 else 10
            target=args.out/(name+'.json')
            print('measuring',name,'count',reps,flush=True)
            with target.open('xb') as f:
                subprocess.run([str(binary),str(reps),str(path)],env=dict(os.environ,QPBENCH_NATIVE_WARMUP='3'),stdout=f,check=True)
            if len(json.loads(target.read_bytes()))!=6:raise ValueError(name)
    if digest()!=meta['binary_sha256']:raise ValueError('Changed binary')
    (args.out/'manifest.json').write_text(json.dumps(meta,indent=2))

if __name__=='__main__':main()
