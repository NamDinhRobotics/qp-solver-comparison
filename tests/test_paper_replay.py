"""Exercise the public replay command without a private PDF or solver."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import paper_replay as replay
from archive_sensitivity import archived, crossings, crossover_data


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def test_command_without_site_packages_from_another_directory(self):
        result = subprocess.run([sys.executable, "-S", ROOT/"paper_replay.py", "--verify-only"],
                                cwd=self.work, check=True, capture_output=True, text=True)
        self.assertIn("8/8", result.stdout)
        self.assertFalse(list(self.work.iterdir()))

    def test_mutated_json_cannot_be_replayed(self):
        for name in replay.EXPECTED_INPUTS:
            (self.work/name).write_bytes((ROOT/name).read_bytes())
        changed = self.work/"cpp_results.json"
        changed.write_bytes(changed.read_bytes() + b" ")
        with patch.object(replay, 'ROOT', self.work), self.assertRaisesRegex(ValueError, 'cpp_results'):
            replay.replay(self.work)
        self.assertFalse((self.work/'out').exists())

    def test_existing_out_is_preserved(self):
        out = self.work/'out'
        out.mkdir()
        sentinel = out/'tab_gpu.tex'
        sentinel.write_text('keep')
        with self.assertRaises(FileExistsError):
            replay.replay(self.work)
        self.assertEqual(sentinel.read_text(), 'keep')
        self.assertEqual(list(out.iterdir()), [sentinel])

    def test_unexpected_or_missing_files_in_manifest(self):
        fake = self.work/'manifest'
        fake.write_bytes(replay.MANIFEST.read_bytes() * 2)
        with self.assertRaisesRegex(ValueError, 'Unexpected file list'):
            replay.verify_files(ROOT, fake, replay.EXPECTED_INPUTS)

    def test_public_outputs_are_complete_and_separate(self):
        before = replay.verify_files(ROOT, replay.MANIFEST, replay.EXPECTED_INPUTS)
        replay.replay(self.work)
        out = self.work/'out'
        report = json.loads((out/'paper_report.json').read_text())
        self.assertIsNone(report['pdf_check'])
        self.assertEqual(report['input_sha256'], before)
        self.assertEqual(len(report['fragment_sha256']), 9)
        self.assertEqual(set(report['tables']), {str(n) for n in range(3, 13)})
        self.assertEqual(sum(t['rows'] for t in report['tables'].values()), 82)
        self.assertEqual(set(report['figures']), {str(n) for n in range(2, 7)})
        self.assertEqual({p.name for p in out.iterdir()}, set(report['fragment_sha256'])
                         | set(report['figures'].values()) | {'INDEX.md', 'paper_report.json'})
        self.assertEqual(replay.verify_files(ROOT, replay.MANIFEST, replay.EXPECTED_INPUTS), before)
        self.assertIn("No manuscript PDF", (out/'INDEX.md').read_text())
        self.assertEqual(round(report['lookups']['table8']['reset_over_warm'], 2), 6.49)
        self.assertIsNone(report['lookups']['table7']['PIQP']['reset_over_warm'])

    def test_only_bracketed_crossings(self):
        self.assertEqual(crossings([10, 20], [1.5, 0.5])['brackets'], [(10, 20, 15)])
        self.assertEqual(crossings([10, 20], [1.1, 1.2])['brackets'], [])
        self.assertEqual(crossings([10, 20], [1, 1.2]), dict(brackets=[], ties=[10]))
        with self.assertRaises(ValueError):
            crossings([10, 20], [0.2, float('nan')])

    def test_roster_changes_the_interpretation(self):
        data = crossover_data(archived(ROOT/'results.json', 'results.json'))
        self.assertEqual(len(data['common_solvers']), 9)
        self.assertEqual([p[:2] for p in data['available']['brackets']], [(10, 20)])
        self.assertEqual(data['common']['brackets'], [])
        for form in ('sparse', 'condensed'):
            for solver, _ in data['common'][form]:
                self.assertIn(solver, data['common_solvers'])
