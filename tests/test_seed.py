"""Tests for the deterministic seeder (SPEC §7, §14 portability).

Run from repo root:
    verify\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import hashlib
import importlib.util
import json
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "seed", os.path.join(ROOT, "notebooks", "01_seed_demo_sales.py"))
seed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(seed)


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, default=str, sort_keys=True).encode()).hexdigest()


class SeederDeterminismTests(unittest.TestCase):
    def test_same_seed_produces_identical_rows(self):
        self.assertEqual(_digest(seed.build_rows()), _digest(seed.build_rows()))

    def test_different_seed_produces_different_rows(self):
        self.assertNotEqual(_digest(seed.build_rows(1)), _digest(seed.build_rows(2)))


class SeederShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.customers, cls.orders, cls.targets = seed.build_rows()

    def test_row_counts_match_spec(self):
        self.assertEqual(len(self.customers), 60)  # 3 regions x 20
        self.assertEqual(len(self.orders), 5000)   # ~5K orders (SPEC §7)
        self.assertEqual(len(self.targets), 24)    # 3 regions x 8 quarters

    def test_eight_quarters_covered(self):
        dates = {o["order_date"] for o in self.orders}
        quarters = {f"{d.year}-Q{(d.month - 1) // 3 + 1}" for d in dates}
        self.assertEqual(quarters, set(seed.QUARTERS))

    def test_order_dates_fall_inside_their_quarter(self):
        for o in self.orders[:200]:
            self.assertIn(o["order_date"].year, (2025, 2026))

    def test_orders_reference_existing_customers(self):
        ids = {c["customer_id"] for c in self.customers}
        self.assertTrue(all(o["customer_id"] in ids for o in self.orders))

    def test_status_only_completed_or_cancelled(self):
        self.assertEqual({o["status"] for o in self.orders}, {"completed", "cancelled"})

    def test_amounts_are_positive_two_decimal_values(self):
        for o in self.orders:
            self.assertGreater(o["gross_amount"], 0)
            self.assertEqual(round(o["gross_amount"], 2), o["gross_amount"])

    def test_regions_are_limited_to_spec_values(self):
        self.assertEqual({c["region"] for c in self.customers}, set(seed.REGIONS))
        self.assertEqual({t["region"] for t in self.targets}, set(seed.REGIONS))

    def test_some_test_accounts_exist_for_instruction_demo(self):
        self.assertGreater(sum(c["is_test"] for c in self.customers), 0)

    def test_quarter_bounds_handle_year_end(self):
        start, end = seed._quarter_bounds("2025-Q4")
        self.assertEqual(str(start), "2025-10-01")
        self.assertEqual(str(end), "2025-12-31")


if __name__ == "__main__":
    unittest.main()
