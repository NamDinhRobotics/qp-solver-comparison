"""Build a private qpOASES observation copy from an exact local git object."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
REF = '2a576ab7f5761918b66b726f55097855b73ee54b'
UPSTREAM = {
    'src/QProblem.cpp': '4fbbd7e8270a34d6019a1b6d0422e5d2f281ed959789f5a6ff3cd954e0e19107',
    'src/QProblemB.cpp': 'f52a53a703a88cc334c2a7a9cfb567d6b164afdf5d868cabc0c244440780f742',
    'CMakeLists.txt': '87ff5b767804f75bfa95e06478e08be1f36ef84f04f385f08974f82720b4a827',
}
ADAPTER = '41ac3bc656a840c04f69934efeb3261c1e35d75eb2fdfc7f06de690e9d0d1038'
FLAGS = ['-std=c++17', '-O3', '-DNDEBUG', '-march=native']
HOOKS = """
void aux_ramp();
void aux_snapshot(QProblem&,Bounds&,const real_t*,const real_t*,int);
void aux_check(QProblem&);
void aux_change(QProblem&,int,int,bool,int,bool);
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def instrument(original):
    need(sha(original)==UPSTREAM['src/QProblem.cpp'], 'wrong QProblem source')
    text = original.decode()
    def insert(anchor, code, before=False):
        nonlocal text
        need(text.count(anchor)==1, 'ambiguous hook '+anchor)
        text = text.replace(anchor, code+anchor if before else anchor+code)
    insert('BEGIN_NAMESPACE_QPOASES', HOOKS)
    insert('status = QPS_AUXILIARYQPSOLVED;\n\n\n', '\taux_snapshot(*this,bounds,y,ubA,0);\n')
    insert('/* III) SOLVE ACTUAL INITIAL QP: */', 'aux_snapshot(*this,bounds,y,ubA,1);\n\t', True)
    insert('returnValue QProblem::performRamping( )\n{', '\n\taux_ramp();')
    insert('returnvalue = changeActiveSet( BC_idx,BC_status,BC_isBound );', 'aux_check(*this);\n\t\t', True)
    insert('/* 6a) Possibly refactorise projected Hessian from scratch. */',
           'aux_change(*this,iter,BC_idx,BC_isBound==BT_TRUE,BC_status,tau<=EPS);\n\t\t', True)
    return text.encode()


def presets():
    data = (HERE.parent/'native/solvers.cpp').read_bytes()
    need(sha(data)==ADAPTER, 'native option adapter changed')
    return data[data.index(b'#define OPTION_FIELDS'):data.index(b'void print_options()')]


def sources():
    return {k:sha((HERE/k).read_bytes()) for k in ('build.py', 'build.sh', 'probe.cpp')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    out = ap.parse_args().out.resolve()
    git = Path(os.environ['CPP_ROOT']).resolve()/'src/qpOASES'
    need(not out.is_relative_to(git), 'keep build outside source checkout')
    out.mkdir()
    tree = out/'private'
    tree.mkdir()
    archive = subprocess.check_output(['git', '-C', git, 'archive', '--format=tar', REF])
    with tarfile.open(fileobj=io.BytesIO(archive),mode='r:') as tf:
        tf.extractall(tree, filter='data')
    for path, digest in UPSTREAM.items():
        need(sha((tree/path).read_bytes())==digest, 'source hash '+path)
    src = tree/'src/QProblem.cpp'
    patched = instrument(src.read_bytes())
    src.write_bytes(patched)
    (out/'presets.hpp').write_bytes(presets())
    cc, cmake = os.getenv('CXX','g++'), os.getenv('CMAKE','cmake')
    obj = out/'obj'
    lib = obj/'libs/libqpOASES.a'
    exe = out/'probe'
    opts = ['-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_INSTALL_LIBDIR=lib',
            '-DBUILD_SHARED_LIBS=OFF', '-DQPOASES_BUILD_EXAMPLES=OFF']
    subprocess.run([cmake, '-S', tree, '-B', obj, *opts], check=True)
    subprocess.run([cmake, '--build', obj, '--target', 'qpOASES', '-j2'], check=True)
    subprocess.run([cc, *FLAGS, '-I', tree/'include', '-I', out,
                    HERE/'probe.cpp', lib, '-lm', '-o', exe], check=True)
    def version(cmd):
        return subprocess.check_output([cmd,'--version'],text=True).splitlines()[0]
    meta = dict(qpOASES=REF, upstream=UPSTREAM, adapter=ADAPTER, sources=sources(),
                patched=sha(patched), presets=sha(presets()), executable=sha(exe.read_bytes()),
                library=sha(lib.read_bytes()), compiler=version(cc), cmake=version(cmake),
                flags=FLAGS, config=opts)
    with (out/'build.json').open('x') as stream:
        json.dump(meta, stream, indent=2)


if __name__ == '__main__':
    main()
