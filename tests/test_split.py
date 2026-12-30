import unittest

import pandas as pd

from src.split import CV_FOLDS, build_split


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.groups = pd.Series([f"group-{group:02}" for group in range(30)
                                 for _ in range(group % 4 + 1)])
        self.hash = "a" * 64

    def test_split_repeats_and_survives_reordering(self):
        original = build_split(self.groups, self.hash)
        repeat = build_split(self.groups, self.hash)
        reordered = build_split(self.groups.sample(frac=1, random_state=99), self.hash)
        self.assertEqual(original.split_id, repeat.split_id)
        self.assertEqual(original.split_id, reordered.split_id)
        pd.testing.assert_frame_equal(original.assignment, reordered.assignment.sort_index())
        self.assertNotEqual(original.split_id, build_split(self.groups, "b" * 64).split_id)

    def test_development_and_holdout_groups_are_disjoint(self):
        assignment = build_split(self.groups, self.hash).assignment
        is_development = assignment["partition"].eq("development")
        development_groups = set(self.groups[is_development])
        holdout_groups = set(self.groups[~is_development])
        self.assertFalse(development_groups & holdout_groups)
        self.assertEqual(len(holdout_groups), 6)
        self.assertEqual(development_groups | holdout_groups, set(self.groups))
        self.assertTrue(assignment.loc[~is_development, "cv_fold"].isna().all())

    def test_development_folds_are_disjoint_and_exhaustive(self):
        assignment = build_split(self.groups, self.hash).assignment
        development = assignment["partition"].eq("development")
        seen = set()
        for fold in range(1, CV_FOLDS + 1):
            validation = assignment["cv_fold"].eq(fold).fillna(False)
            train_groups = set(self.groups[development & ~validation])
            validation_groups = set(self.groups[validation])
            self.assertTrue(validation_groups)
            self.assertFalse(train_groups & validation_groups)
            self.assertFalse(seen & validation_groups)
            seen.update(validation_groups)
        self.assertEqual(seen, set(self.groups[development]))

    def test_invalid_group_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least seven|At least seven"):
            build_split(pd.Series(["a", "b"]), self.hash)
        with self.assertRaisesRegex(ValueError, "must have a group ID"):
            build_split(pd.Series(["a", None]), self.hash)


if __name__ == "__main__":
    unittest.main()
