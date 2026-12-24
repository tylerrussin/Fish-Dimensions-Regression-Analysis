"""Запуск: python -m unittest discover -s tests -v"""
import unittest
from src.data_checks import (load_data, split_indices, check_measurement_scale,
                             near_pairs, GEOMETRY, validate_schema, robust_outliers)

class DataTests(unittest.TestCase):
    def setUp(self):
        self.df = load_data()

    def test_scale_shift(self):
        split, _ = split_indices(self.df)
        train = self.df.loc[split["train"]]
        check_measurement_scale(train)
        wrong = train.copy()
        wrong["Length3"] *= 10  # миллиметры вместо сантиметров
        with self.assertRaisesRegex(ValueError, "единицы"):
            check_measurement_scale(wrong)

    def test_schema(self):
        with self.assertRaises(ValueError):
            validate_schema(self.df.drop(columns="Length3"))

    def test_split_no_group_leak(self):
        split, groups = split_indices(self.df)
        owner = {i: k for k, ids in split.items() for i in ids}
        self.assertEqual(len(owner), len(self.df))
        for a, b in near_pairs(self.df[["Species", *GEOMETRY]]):
            self.assertEqual(owner[a], owner[b])
        for group in groups.unique():
            self.assertEqual(len({owner[i] for i in groups.index[groups == group]}), 1)

    def test_zero_mad(self):
        d = self.df.iloc[:5].copy()
        d["Weight"] = 1
        thresholds, rows = robust_outliers(d, ["Weight"])
        self.assertEqual(thresholds.loc[0, "MAD"], 0)
        self.assertTrue(rows.empty)

if __name__ == "__main__":
    unittest.main()
