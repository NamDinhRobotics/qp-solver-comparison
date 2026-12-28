"""Pure reporting checks. The full replay verifies the seven actual summaries."""
import math
import unittest

from .snapshot_claims import index, printed, screened_excess, totals


class SnapshotClaims(unittest.TestCase):
    def test_display_precision_and_scientific_notation(self):
        printed('slack',.13008,'0.130')
        printed('residual',5.85951e-6,'5.86e-6')
        printed('gap',-67.81347000000002,'-67.81347')
        for bad in (.1306, .1294, math.inf, math.nan, None):
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError,'slack'):
                printed('slack',bad,'0.130')
        with self.assertRaisesRegex(ValueError,'residual'):
            printed('residual',5.851e-6,'5.86e-6')

    def test_grid_requires_unique_cells_and_complete_repetitions(self):
        x = dict(case='a',n=100)
        y = dict(case='b',n=100)
        self.assertEqual(len(index('grid',[x,y],case=['a','b'])),2)
        for rows in ([x], [x,x], [x,x,y], [x,dict(y,n=99)]):
            with self.assertRaisesRegex(ValueError,'grid'):
                index('grid',rows,case=['a','b'])

    def test_aggregate_mismatch_names_affected_count(self):
        with self.assertRaisesRegex(ValueError,'qualified.*expected 2, got 1'):
            totals('test',[dict(qualified=1),dict(qualified=0)],qualified=2)

    def test_maximum_excludes_failed_groups_and_rejects_partial_groups(self):
        passed = dict(n=2,quality=2,max_cone_excess_N=1e-7)
        failed = dict(n=2,quality=0,max_cone_excess_N=1.)
        self.assertEqual(screened_excess([passed,failed]),([passed],1e-7))
        for rows in ([failed], [passed,dict(failed,quality=1)], [dict(passed,max_cone_excess_N=math.nan)]):
            with self.assertRaisesRegex(ValueError,'16-gon'):
                screened_excess(rows)


if __name__=='__main__':
    unittest.main()
