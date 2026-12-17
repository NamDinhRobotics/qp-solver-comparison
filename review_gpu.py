"""Verify a stand-alone GPU microbenchmark from the corrected harness."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median


def audit(results):
    if results['status'] != 'ok' or results['kind']!='gpu_microbenchmark_not_qp_solve':
        raise ValueError('Expected the GPU diagnostic, not a QP solve')
    def samples(x,n):
        if len(x)!=n or any(not math.isfinite(t) or t<=0 for t in x):
            raise ValueError('Invalid sample count or elapsed time')
        return median(x)
    def verify(a,b):
        if not math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12):
            raise ValueError('Inconsistent GPU summary')
    r={k:results[k] for k in ['gpu','cupy','runtime_version','driver_version']}
    for k,n in [('kernel_launch',2000),('roundtrip_wbc_data',1000),('input_and_answer',1000),
                ('cholesky_30x30_gpu',1000),('cholesky_30x30_cpu',2000)]:
        v=results[k]
        r[k]=samples(v['samples_ms'],n)
        verify(r[k],v['median_ms'])
    verify(results['roundtrip_total_bytes'],2*23808)
    verify(results['input_and_answer_total_bytes'],23808+240)
    r['batches']={}
    for n in (1,8,64,512,4096):
        b=results['batched_cholesky'][str(n)]
        cpu=samples(b['cpu_samples_ms'],50)
        gpu=samples(b['gpu_samples_ms'],200)
        verify(cpu,b['measured_cpu_ms'])
        verify(gpu,b['total_ms'])
        verify(cpu/gpu,b['measured_speedup'])
        verify(r['cholesky_30x30_cpu']*n,b['cpu_serial_ms'])
        r['batches'][str(n)]=dict(cpu_ms=cpu,gpu_ms=gpu,measured_ratio=cpu/gpu,
                                   extrapolated_ratio=b['cpu_serial_ms']/gpu)
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    path=p.parse_args().file
    raw=path.read_bytes()
    print(json.dumps(audit(json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)),
                     allow_nan=False,indent=2))
