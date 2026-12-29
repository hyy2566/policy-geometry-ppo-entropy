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
            self.assertEqual(375, check.verify_tables(self.source, self.tables))
            self.assertEqual(375, check.verify_tables("".join(self.source.split()), self.tables))
            check.verify_contrasts(self.source, self.myo, self.dogs)
            check.verify_motor(self.source)
            check.verify_configuration(self.source)
            check.verify_dog_summaries(self.source, self.myo, self.dogs)

    def test_cell_and_condition_errors(self):
        cases = (
            (r"-9.16 \pm 1.31", r"-9.157"),
            (r"+1.35 \pm 0.16", r"+1.34 \pm 0.16"),
            (r"+0.05 \pm 0.02", r"+0.05 \pm 0.017"),
            (r"+0.89 \pm 0.12", r"-0.89 \pm 0.12"),
            (r"+3.06 \pm 0.68", r"+3.06 \pm 0.67"),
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
                source = "".join(self.source.split())
                key = "".join(old.split())
                self.assertIn(key, source)
                with self.assertRaises(ValueError):
                    check.verify_tables(source.replace(key, "".join(new.split()), 1), self.tables)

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

    def test_aggregate_errors(self):
        for old, new in (("1.82", "1.83"),
                         (r"4.13\% and 4.47\%", r"4.47\% and 4.13\%"),
                         ("0.475 and 0.489", "0.475 and 0.490"),
                         ("594.4", "594.7")):
            with self.subTest(old=old, new=new), redirect_stdout(StringIO()):
                self.assertIn(old, self.source)
                with self.assertRaises(ValueError):
                    check.verify_dog_summaries(self.source.replace(old, new), self.myo, self.dogs)

    def test_configuration_errors(self):
        for old, new in (("24,576 transitions", "24,567 transitions"),
                         ("671,393", "671,394"), ("39,565", "39,566")):
            with self.subTest(old=old, new=new), redirect_stdout(StringIO()):
                self.assertIn(old, self.source)
                with self.assertRaises(ValueError):
                    check.verify_configuration(self.source.replace(old, new))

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
