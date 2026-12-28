"""Run the verified copy of the frozen recorder against the generated CUDA binary."""
import os
from pathlib import Path
import runpy

from .generate import generated, require, sha


def main():
    require(__debug__, 'assertions are required in the recorder')
    exe = Path(os.environ['RICO_CUDA']).resolve()
    root = exe.parent.parent
    require(exe == root/'bin'/'wbc_gpu', 'expected NEW_BUILD/bin/wbc_gpu')
    files = generated()
    for name, content in files.items():
        require((root/name).read_bytes() == content, 'generated file mismatch ' + name)
    hashes = (exe.parent/'hashes.txt').read_text().split()
    require(hashes == [sha(files['wbc.cu']), sha(exe.read_bytes())],
            'binary or generated source mismatch')
    runpy.run_path(str(root/'__main__.py'), run_name='__main__')


if __name__ == '__main__':
    main()
