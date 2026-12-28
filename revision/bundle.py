"""Create or check a deterministic recording archive. Files are stored unchanged."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import tarfile
from .provenance import RAW, items, need, plan, trial, verify
from .replay import check_folder, check_feedback

def descend(src, prefix):
    need(src.is_dir() and not src.is_symlink(), 'missing data or symbolic link '+str(src))
    found = 0
    for p in sorted(src.rglob('*')):
        need(not p.is_symlink(), 'unexpected symbolic link')
        if p.is_dir():
            continue
        need(p.is_file(), 'not a regular file')
        dst = prefix+'/'+p.relative_to(src).as_posix()
        validate_name(dst)
        yield dst,p
        found += 1
    need(found>0, 'empty archive component '+prefix)

def validate_name(name):
    p = PurePosixPath(name)
    need(p.as_posix()==name and not p.is_absolute() and len(p.parts)>1 and
         p.parts[0] in ('data','summary') and all(
         re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.+-]*',part) for part in p.parts),
         'invalid record path '+name)

def sources(data,compact=None):
    cfg=plan()
    if compact:
        check_folder(compact)
        check_feedback(data,compact)
        yield from descend(compact,'summary')
        yield from descend(data/cfg['closed'],'data/'+cfg['closed'])
        return
    verify(data,cfg)
    for key in ('closed','prox','inner','persistent_check','roster_check'):
        for label in items(cfg[key]):
            yield from descend(data/label,'data/'+label)
    for key in RAW:
        for label in items(cfg[key]):
            root=data/label
            need(not root.is_symlink(),'linked trial')
            trial_dir=trial(root).parent
            need(not trial_dir.is_symlink(),'linked attempt')
            base='data/'+label
            yield base+'/accepted.txt',root/'accepted.txt'
            for name in ('begin.json','decision.json','load.csv'):
                yield base+'/'+trial_dir.name+'/'+name,trial_dir/name
            yield from descend(trial_dir/'data',base+'/'+trial_dir.name+'/data')

def index(entries):
    table={}
    for name,source in entries:
        validate_name(name)
        need(source.is_file() and not source.is_symlink() and name not in table,
             'invalid or duplicate archive source '+name)
        table[name]=source
    need(len(table)>0,'no files')
    return table

def digest(stream):
    return hashlib.file_digest(stream,'sha256').hexdigest()

def add(tar,name,stream,size):
    member=tarfile.TarInfo(name)
    member.size=size
    member.mode=0o644
    tar.addfile(member,stream)

def build(entries,archive):
    paths=index(entries)
    listing=bytearray()
    with archive.open('xb') as disk:
        with gzip.GzipFile(fileobj=disk,filename='',mode='wb',mtime=0,compresslevel=4) as z:
            with tarfile.open(fileobj=z,mode='w|',format=tarfile.PAX_FORMAT) as tar:
                for name,p in sorted(paths.items()):
                    with p.open('rb') as f:
                        listing.extend((digest(f)+'  '+name+'\n').encode('ascii'))
                        f.seek(0)
                        add(tar,name,f,p.stat().st_size)
                add(tar,'SHA256SUMS',io.BytesIO(listing),len(listing))
    return check(archive)

def check(archive):
    files={}
    footer=None
    with tarfile.open(archive,mode='r|gz') as tar:
        for m in tar:
            need(m.isfile() and not m.sparse and footer is None and m.name not in files,
                 'unexpected member '+m.name)
            with tar.extractfile(m) as f:
                if m.name=='SHA256SUMS':
                    footer=f.read()
                else:
                    validate_name(m.name)
                    files[m.name]=digest(f)
    expected=''.join(v+'  '+k+'\n' for k,v in sorted(files.items())).encode('ascii')
    need(files and expected==footer,'invalid checksum list or damaged member')
    with archive.open('rb') as raw:
        return dict(files=len(files),bytes=archive.stat().st_size,sha256=digest(raw))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path)
    ap.add_argument('--summary',type=Path,help='compact package of derived data and feedback series only')
    op=ap.add_mutually_exclusive_group(required=True)
    op.add_argument('--out',type=Path,help='new .tar.gz')
    op.add_argument('--check',type=Path,help='verify an archive without extraction')
    args=ap.parse_args()
    if not __debug__:
        ap.error('enable assertions')
    if args.check:
        if args.data or args.summary:
            ap.error('--check takes only the archive')
        print(check(args.check))
    else:
        if not args.data:
            ap.error('--out requires --data')
        for folder in (args.data,args.summary):
            if folder:
                need(not args.out.resolve().is_relative_to(folder.resolve()),'keep output outside inputs')
        print(build(sources(args.data,args.summary),args.out))
