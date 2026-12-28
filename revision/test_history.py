"""Regression checks of the historical monitor decisions, independent of re-collection."""
import unittest
from . import history


class MonitorChecks(unittest.TestCase):
    def test_unused_eligible_are_classified(self):
        data=history.read(history.ORIGINAL)
        reasons=history.inspect(data)['counts']
        self.assertGreaterEqual(reasons['temperature cutoff'],6)
        self.assertEqual(reasons['smoke'], 2)
        self.assertEqual(reasons['tests'],1)
        self.assertGreaterEqual(reasons['different CPU in pilot'],1)
        self.assertGreaterEqual(reasons['ended before launch'],1)

    def test_reject_relabelled_cutoff(self):
        data=history.read(history.ORIGINAL)
        data['sweep-01/try-01']['metadata']['state']='eligible'
        with self.assertRaisesRegex(ValueError,'unclassified eligible'):
            history.inspect(data)

    def test_reject_overlapping_trials(self):
        data=history.read(history.ORIGINAL)
        m=data['dyn-0-10-02/try-01']['metadata']
        with self.assertRaisesRegex(ValueError,'intersect'):
            history.inspect(data,[dict(launch=m['launch'],end=m['ended'])])

    def test_guard_must_match(self):
        data=history.read(history.ORIGINAL)
        data['ablate-02/try-01']['guard_sha256']='missing'
        with self.assertRaisesRegex(ValueError,'unknown monitor'):
            history.inspect(data)
