"""Arithmetic and rejection tests only. No solvers, measurements or benchmark files."""
import csv
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch, mock_open

from . import latencies as lat


def calls():
    return [dict(repeat=i,unsupported=False,error=None,found=True,finite=True,quality=True)
            for _ in lat.SEEDS for i in range(-2,5)]


def ranks(rejected=()):
    # Ordinal markers test the median and suppression rules independently of any clock.
    return {(10,j,'condensed','piqp'):dict(passes={'quality':j not in rejected},median_ms=rank)
            for j,rank in enumerate((3,1,2))}


class TestLatencies(unittest.TestCase):
    def test_median_needs_three_seed_medians(self):
        row = lat.point(10,'condensed','piqp',ranks(),calls())
        self.assertEqual((row['min_seed_ms'],row['median_ms'],row['max_seed_ms']),(1,2,3))
        self.assertEqual((row['status'],row['eligible_seeds']),('OK',3))
        rows = calls()
        rows[0]['quality'] = False
        row = lat.point(10,'condensed','piqp',ranks([0]),rows)
        self.assertEqual((row['status'],row['warmup_screen_failed'],row['measured_qualified']),('Q',1,15))
        self.assertEqual(row['eligible_seeds'],2)
        for k in ('seed0_ms','median_ms','min_seed_ms','max_seed_ms'):
            self.assertIsNone(row[k])
        self.assertEqual(row['seed1_ms'],1)

    def test_disjoint_categories(self):
        rows = calls()
        rows[2].update(found=False,error='rejected',unsupported=True)
        rows[3]['found'] = False
        rows[4]['finite'] = False
        rows[5]['quality'] = False
        result = lat.point(10,'condensed','piqp',ranks([0]),rows)
        self.assertEqual(result['status'],'U+F+V+Q')
        self.assertEqual([result['measured_'+k] for k in lat.CODES],[1]*4)
        self.assertEqual(result['measured_qualified'],11)
        self.assertEqual(result['warmup_qualified'],6)

    def test_bad_denominators_and_checksums(self):
        with self.assertRaisesRegex(ValueError,'measured count'):
            lat.point(10,'condensed','piqp',ranks(),calls()[:-1])
        with self.assertRaisesRegex(ValueError,'eligibility'):
            lat.point(10,'condensed','piqp',ranks([2]),calls())
        with patch.object(lat,'check_folder',side_effect=ValueError('checksum mismatch')):
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                lat.load(Path('audit'))
        with patch.object(lat,'check_folder'),patch.object(lat,'read',return_value={'schema':1,'complete':False}):
            with self.assertRaisesRegex(ValueError,'full timed'):
                lat.load(Path('audit'))

    def test_no_writes_to_input_or_existing_directory(self):
        root = Path(__file__).parent
        with self.assertRaisesRegex(ValueError,'outside'):
            lat.export(root,root/'export')
        with self.assertRaisesRegex(ValueError,'fresh'):
            lat.export(root,root.parent)

    def test_table_and_csv_cover_every_path(self):
        # Exercise the export with all times suppressed. Nothing is written to disk.
        records, groups = {}, {}
        for form,name in lat.PATHS:
            for n in lat.HORIZONS:
                rows = groups[n,form,name] = calls()
                for row in rows:
                    row.update(found=False,unsupported=(form,name)==('sparse','quadprog'))
                for seed in lat.SEEDS:
                    records[n,seed,form,name] = dict(passes={'quality':False})
        output = mock_open()
        with patch.object(lat,'load',return_value=(records,groups)),patch.object(Path,'mkdir'), \
             patch.object(Path,'open',output),patch.object(Path,'exists',return_value=False):
            lat.export(Path('audit'),Path('render'))
        self.assertTrue(all(call.args[0]=='x' for call in output.call_args_list))
        text,tex = [c.args[0] for c in output().write.call_args_list]
        rows = list(csv.DictReader(StringIO(text)))
        self.assertEqual(len(rows),513)
        self.assertEqual(sum(r['status']=='U' for r in rows),19)
        self.assertTrue(all(not r['median_ms'] for r in rows))
        self.assertEqual(sum(line.count('&')==5 for line in tex.splitlines()),28)
        self.assertIn(r'\label{tab:roster-latencies}',tex)
        self.assertIn('quadprog & 0 & U & U & U & U',tex)


if __name__=='__main__':
    unittest.main()
