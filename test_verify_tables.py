"""Negative controls for verify_tables.py. Only in-memory copies are mutated."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import unittest

import verify_tables as check


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = check.paper_source()
        cls.tables, cls.myo, cls.dogs = check.results()

    def test_all_statistics(self):
        with redirect_stdout(StringIO()):
            self.assertEqual(365, check.verify_tables(self.source, self.tables))
            check.verify_contrasts(self.source, self.myo, self.dogs)
            check.verify_motor(self.source)

    def test_cell_and_condition_errors(self):
        cases = (
            (r"-41.10\pm2.27", r"-41.10"),
            (r"+4.77\pm0.21", r"+4.78\pm0.21"),
            (r"+2.56\pm0.23", r"-2.56\pm0.23"),
            (r"-41.10\pm2.27", r"-41.10+2.27"),
            (r"+4.77\pm0.21", r"+4.77\pm0.210"),
            (r"$I$ (pp)", r"$I$ (\%)"),
            (r"$P_{11}$ (\%) & $P_{10}$ (\%)", r"$P_{10}$ (\%) & $P_{11}$ (\%)"),
            (r"Motor, 14D &", r"Filter, 14D &"),
            (r"\Hu{} & $3\times10^{-4}$", r"\Ha{} & $3\times10^{-4}$"),
            (r"\Hu{} & $3\times10^{-4}$", r"\Hu{} & $3\times10^{-3}$"),
            (r"4 & $8.33\pm0.70$", r"8 & $8.33\pm0.70$"),
            (r"Dog-Stand & 2.5\%", r"Dog-Stand & 5\%"),
            ("24.47 / 15.83", "15.83 / 24.47"),
            ("37.05 & 28.31", "28.31 & 37.05"),
            ("[-0.175,1.383]", "[0.175,1.383]"),
            (r"17.737\pm2.127$ & $496.3", r"17.737\pm2.127$ & $496.4"),
        )
        for old, new in cases:
            with self.subTest(old=old, new=new), redirect_stdout(StringIO()):
                self.assertIn(old, self.source)
                with self.assertRaises(ValueError):
                    check.verify_tables(self.source.replace(old, new, 1), self.tables)

    def test_text_errors(self):
        for old, new in (
            ("20.33-percentage-point", "20.34-percentage-point"),
            ("2.22-percentage-point", "2.21-percentage-point"),
            ("0.90-percentage-point decrease", "0.90-percentage-point increase"),
            (r"interaction contrast $I$.", r"interaction contrast $P_{11}$."),
            (r"the no-bonus policy exhibits a 14.05", r"the H(a) policy exhibits a 14.05"),
        ):
            with self.subTest(old=old, new=new), redirect_stdout(StringIO()):
                self.assertIn(old, self.source)
                with self.assertRaises(ValueError):
                    check.verify_contrasts(self.source.replace(old, new), self.myo, self.dogs)

    def test_paired_directions(self):
        rows = deepcopy(self.dogs)
        rows["none"][0]["P01"], rows["executed"][0]["P01"] = (
            rows["executed"][0]["P01"], rows["none"][0]["P01"])
        with redirect_stdout(StringIO()), self.assertRaises(ValueError):
            check.verify_contrasts(self.source, self.myo, rows)

    def test_motor(self):
        for old, new in (("10.21", "10.12"), ("first 300", "first 500"),
                         (r"$|y|\geq 0.9$", r"$|y|\geq 0.95$")):
            with self.subTest(old=old, new=new), redirect_stdout(StringIO()):
                self.assertIn(old, self.source)
                with self.assertRaises(ValueError):
                    check.verify_motor(self.source.replace(old, new))


if __name__ == "__main__":
    unittest.main()
