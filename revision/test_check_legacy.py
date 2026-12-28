"""Offline checks, including mutation tests on separate in-memory objects."""
import json
from pathlib import Path
import unittest
from unittest.mock import mock_open, patch

from revision import check_legacy as legacy


class Legacy(unittest.TestCase):
    def setUp(self):
        self.d, self.hashes = legacy.inputs()

    def test_all_groups_and_interval_direction(self):
        result = legacy.audit()
        json.dumps(result,allow_nan=False)
        self.assertEqual(result['source_sha256'],self.hashes)
        f = result['findings']
        self.assertEqual(set(f),{'archive','controls','G1','G2','G3','G4','G5','G6'})
        curve = f['G1']['curves']['complete_available']
        x,lo,hi = curve['sparse_over_condensed_median_lower_upper']['13']
        original = self.d['crossover']['rosters']['complete_available']['curve']['13']
        self.assertEqual([x,lo,hi],[1/original['median'],1/original['ci95'][1],1/original['ci95'][0]])
        self.assertLess(lo,1)
        self.assertGreater(hi,1)
        self.assertFalse(f['G2']['sigma_2e_5_check_1']['0.001']['eligible'])
        self.assertEqual(f['G6']['attempted_passed'],[15840,10350])

    def test_changed_bundled_file(self):
        read = Path.read_bytes
        with patch.object(Path,'read_bytes',lambda p: read(p)+(b' ' if p.name=='matched.json' else b'')):
            with self.assertRaisesRegex(ValueError,'matched.json SHA-256'):
                legacy.inputs()

    def test_incomplete_and_shifted_pairs(self):
        self.d['public_inputs']['rows']['fastest-screened']['pairs'] -= 1
        with self.assertRaisesRegex(ValueError,'matched force maxima'):
            legacy.crossover(self.d)
        arm = self.d['matched']['comparisons']['j1_ct1_eps1e-07']['warm']['ms']['cells'][0]
        arm.reverse()
        with self.assertRaisesRegex(ValueError,'matched reset/warm'):
            legacy.osqp_validation(self.d)

    def test_status_cannot_replace_quality(self):
        self.d['matched']['comparisons']['j1_ct1_eps0.001']['eligible'] = True
        with self.assertRaisesRegex(ValueError,'j1_ct1_eps0.001 screen'):
            legacy.osqp_validation(self.d)
        self.d['structured']['tables']['WBC']['hpipm_speed_abs_iter100']['n_eligible'] = 225
        with self.assertRaisesRegex(ValueError,'G5 hpipm_speed_abs_iter100 WBC'):
            legacy.structured(self.d)
        self.d['go2']['by_support_after_switch']['3']['solvers']['daqp']['n_quality_pass'] -= 1
        with self.assertRaisesRegex(ValueError,'G6 support'):
            legacy.support(self.d)

    def test_preset_and_interface_denominators(self):
        self.d['public_inputs']['hot']['qpOASES_mpc']['median'] *= 2
        with self.assertRaisesRegex(ValueError,'G4 seed zero'):
            legacy.presets(self.d)
        self.d['interface']['cases']['wbc_id']['paths']['cpp_fresh']['attempts'] -= 1
        with self.assertRaisesRegex(ValueError,'G3 wbc_id cpp_fresh'):
            legacy.interfaces(self.d)

    def test_exclusive_json_output(self):
        output = mock_open()
        with patch.object(legacy,'inputs',return_value=(self.d,self.hashes)),patch.object(Path,'open',output):
            legacy.main(['--out','findings.json'])
            output.assert_called_once_with('x')
            self.assertIn('findings',json.loads(output().write.call_args.args[0]))


if __name__=='__main__':
    unittest.main()
