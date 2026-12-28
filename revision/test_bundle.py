"""Exercise the archive boundary on small public source files."""
from pathlib import Path
import tempfile
import json
from unittest import mock
from . import replay
import unittest
from . import bundle, provenance

class Bundles(unittest.TestCase):
    def test_roundtrip(self):
        src=provenance.PLAN
        entries=[('summary/campaign.json',src),('data/example/plan.json',src)]
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)
            a=bundle.build(entries,path/'archive.tar.gz')
            self.assertEqual(a['files'],2)
            self.assertEqual(a,bundle.build(reversed(entries),path/'second.tar.gz'))
            with self.assertRaises(FileExistsError):
                bundle.build(entries,path/'archive.tar.gz')
            with self.assertRaisesRegex(ValueError,'duplicate'):
                bundle.index(entries*2)
            link=path/'link'
            link.symlink_to(src.resolve())
            with self.assertRaises(ValueError):
                bundle.index([('summary/campaign.json',link)])
    def test_feedback_links(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            data=root/'data'
            summary=root/'summary'
            base=data/provenance.plan()['closed']
            base.mkdir(parents=True)
            files={}
            for name in ('episodes.csv','replays.npz','summary.json'):
                (base/name).write_bytes(name.encode('ascii'))
                files[name]=provenance.sha(base/name)
            manifest=base/'manifest.json'
            manifest.write_text(json.dumps({'files':files}))
            leaf=summary/'inner-feedback'
            leaf.mkdir(parents=True)
            (leaf/'manifest.json').write_text(json.dumps({'base_manifest':provenance.sha(manifest)}))
            replay.check_feedback(data,summary)
            (base/'episodes.csv').write_bytes(b'edited')
            with self.assertRaisesRegex(ValueError,'episodes.csv'):
                replay.check_feedback(data,summary)
            manifest.write_text('{}')
            with self.assertRaisesRegex(ValueError,'differs'):
                replay.check_feedback(data,summary)

    def test_protect_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for part in ('data','summary'):
                (root/part).mkdir()
            replay.record_checksums(root/'summary')
            for part in ('data','summary'):
                out=root/part/'generated'
                with mock.patch('sys.argv',['replay','--data',str(root/'data'),'--summary',
                                            str(root/'summary'),'--out',str(out)]):
                    with self.assertRaisesRegex(ValueError,'outside'):
                        replay.main()
                self.assertFalse(out.exists())

    def test_paths(self):
        for s in ('/data/abc','../summary/file','data/../out','data//example',
                  'data/.git','summary/./review','source/prose','data/ok\n',
                  'data','SHA256SUMS'):
            with self.subTest(s=s), self.assertRaises(ValueError):
                bundle.validate_name(s)

if __name__=='__main__':
    unittest.main()
