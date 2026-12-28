"""Regression checks for campaign composition and post-processing. No synthetic timing data."""
from collections import Counter
from pathlib import Path
import json
import tempfile
import unittest

from . import collect, provenance, replay, rotations
from .provenance import ROOT, sha

class ReproductionTests(unittest.TestCase):
    def test_orders(self):
        v=provenance.plan()
        jobs=list(collect.jobs(v))
        labels=[j.name for j in jobs]
        expected=[name for key in provenance.RAW for name in provenance.items(v[key])]
        self.assertCountEqual(labels,expected)
        self.assertEqual([j.group for j in jobs if j.gpu],['cuda','warp','warp','cuda']*2)
        self.assertEqual(len(labels),len(set(labels)))
        for job in jobs:
            self.assertEqual(job.gpu,job.group in ('cuda','warp'))
            self.assertEqual(job.paced,job.group not in ('stress','cadence','auxiliary'))
            self.assertNotIn('--out',job.args)
            self.assertEqual(job.cpu,v['cpu'].get(job.group,v['cpu']['main']))
            self.assertEqual(job.module,provenance.ENTRY[job.group])
        self.assertEqual(sum(j.group=='sweep' for j in jobs),3)
        self.assertEqual(sum(j.group=='cadence' for j in jobs),4)
        for k in ('sweep','online','persistent','recovery','roster'):
            self.assertEqual([j.args[-1] for j in jobs if j.group==k],['0','1','2'])

    def test_dynamic_grid(self):
        cells=Counter()
        for j in collect.jobs(provenance.plan()):
            if j.group=='dynamic':
                for n in j.args[j.args.index('--horizons')+1:]:
                    cells[(int(j.args[j.args.index('--run')+1]),int(n))]+=1
        self.assertEqual(cells,Counter((r,n) for r in range(3) for n in (10,20,30,40)))

    def test_plan_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            doc=provenance.plan()
            for bad in ('../../data','/tmp',doc['accuracy'],''):
                doc['stress']=bad
                (root/'plan.json').write_text(json.dumps(doc))
                with self.assertRaises(ValueError):
                    provenance.plan(root/'plan.json')
            (root/'accepted.txt').write_text('../try-01')
            with self.assertRaises(ValueError):
                provenance.trial(root)

    def test_matching_versions(self):
        sources={'stress-01/guard.py.txt':'89300c022f30146adccf293456675c0afd75b858eb979c8904a272d6e84e593a',
               'stress-01/audit_qps.py.txt':'1901344d4a66e214c7fc820a2c24ec49ffb4d282c1856b54d23015c56e8c94a0',
               'accuracy-02/audit_qps.py.txt':'de8d23383fdaada5b0ea617c34efc217cef51791b61fc0801d1cb76af6d053b0'}
        for path,fingerprint in sources.items():
            self.assertEqual(sha(ROOT/'recording_sources'/path),fingerprint)
        for files in provenance.SOURCES.values():
            for name in files:
                self.assertTrue((ROOT/name).is_file(),name)

    def test_checksums(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'a').mkdir()
            p=root/'a/result.dat'
            p.write_bytes(b'unchanged')
            replay.record_checksums(root)
            replay.check_folder(root)
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                replay.check_folder(root)
            p.write_bytes(b'unchanged')
            (root/'unexpected').touch()
            with self.assertRaises(ValueError):
                replay.check_folder(root)
            with self.assertRaises(FileExistsError):
                replay.record_checksums(root)

    def test_summary_is_read_only(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            data, summary = base/'data', base/'summary'
            data.mkdir()
            summary.mkdir()
            replay.record_checksums(summary)
            alias = base/'alias'
            alias.symlink_to(summary, target_is_directory=True)
            for out in (alias/'new', summary/'new'):
                with patch('sys.argv',['replay','--data',str(data),'--summary',str(summary),
                                       '--out',str(out)]):
                    with self.assertRaisesRegex(ValueError, 'outside the summary'):
                        replay.main()
                self.assertFalse(out.exists())
                replay.check_folder(summary)

    def test_crossings(self):
        values={k:1. for k in rotations.GRID}
        self.assertEqual(rotations.crossings(values),[])
        values.update({11:.99,12:1.02,13:None,14:.9,15:1.,16:1.1})
        self.assertEqual(rotations.crossings(values),[[11,12]])
        values[13]=.99
        self.assertEqual(rotations.crossings(values),[[11,12],[12,13]])

    def test_public_validation_archive(self):
        archive=ROOT/'results/public_inputs.json'
        r=json.loads(archive.read_text())
        self.assertEqual(r['cells'],17*5*3)
        self.assertLess(r['reference_kkt_max'],1e-9)
        self.assertEqual(r['rows']['daqp']['cells'],255)
        self.assertEqual(r['rows']['scs']['cells'],9)
        self.assertLess(r['rows']['daqp']['largest'],5.2e-10)
        self.assertTrue((ROOT.parent/'reproducibility/HISTORICAL_ARTIFACT_CHECKSUMS.sha256').exists())

if __name__=='__main__':
    unittest.main()
