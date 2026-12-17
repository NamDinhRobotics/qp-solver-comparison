"""One-call installation check, no timing."""
from pathlib import Path
import tempfile

import problems
from .adapters import factories, native_build
from .validate import check, reference

if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as root:
        lib, provenance = native_build(Path(root))
        print(provenance, flush=True)
        for n in (10,0,40):
            p = problems.srbd_mpc(n) if n else problems.wbc_id()
            ref, _ = reference(p)
            for name, make in factories(p,n,lib).items():
                print(n, name, flush=True)
                execute, read = make()
                ok, status, steps, x = read(execute())
                print(ok, status, steps, check(p,x,ref,n), flush=True)
