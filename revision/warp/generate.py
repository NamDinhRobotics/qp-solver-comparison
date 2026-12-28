"""Generate the CUDA translation unit from the checked, frozen benchmark."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / 'cuda'
DIGESTS = {
    'wbc.cu': '054fd0ad5b175cf0e6fdde08ab86e08b5d7e2b374250e2fa19f65cc2d6985df9',
    'build.sh': '3453c945a14634604708a80836a6959cd42f46bd4748dbf7f0fcd8de48f11af5',
    '__main__.py': '0bf8c713e189edf2491a06ce606a2742f1f2dd6ca34976c6f575f987966e7877',
    'audit.py': '5d2003c8921c282f4f19414338ab1aed0c4e8db71b273f2551133b597609fb40',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def generated():
    originals = {name: (FROZEN/name).read_bytes() for name in DIGESTS}
    for name, data in originals.items():
        require(sha(data) == DIGESTS[name], 'unexpected frozen source ' + name)
    source = originals['wbc.cu']
    lo = source.index(b'__global__ void gpu_solve(')
    hi = source.index(b'__global__ void blank()', lo)
    kernel = (HERE/'kernel.inc').read_bytes()
    source = source[:lo] + kernel + source[hi:]
    for count in (b'1', b'B'):
        launch = b'gpu_solve<<<' + count + b',64,0,stream>>>'
        require(source.count(launch) == 1, 'unexpected launch site')
        source = source.replace(launch, launch.replace(b',64,', b',32,'))
    require(source.count(b'gpu_solve<<<') == 2, 'extra launch site')
    desc = dict(frozen=DIGESTS, kernel_sha256=sha(kernel), source_sha256=sha(source),
                variant='warp_mgs2_suffix', threads_per_block=32)
    return {'wbc.cu': source, 'build.sh': originals['build.sh'],
            '__main__.py': originals['__main__.py'],
            'variant.json': (json.dumps(desc, indent=2, sort_keys=True)+'\n').encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    dest = parser.parse_args().out
    files = generated()
    dest.mkdir(exist_ok=False)
    for name, data in files.items():
        with (dest/name).open('xb') as stream:
            stream.write(data)
    print('Generated source SHA-256', sha(files['wbc.cu']))


if __name__ == '__main__':
    main()
