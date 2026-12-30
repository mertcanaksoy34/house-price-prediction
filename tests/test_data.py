import csv
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.data import SOURCE_INDEX, load_house_data, make_group_ids, prepare_sales


HEADER = ("", "property_type", "price", "location", "city", "baths", "purpose",
          "bedrooms", "Area_in_Marla")


def sale(index=0, price=100, location="Garden East", city="Karachi", area="5.0",
         purpose="For Sale", baths=2, bedrooms=0):
    return (index, "House", price, location, city, baths, purpose, bedrooms, area)


class DataTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sample.csv"

    def load(self, rows, header=HEADER):
        with self.path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
        return load_house_data(self.path)

    def test_valid_schema_and_types(self):
        loaded = self.load([sale()])
        self.assertEqual(loaded.frame.columns[0], SOURCE_INDEX)
        self.assertEqual(loaded.frame["price"].iloc[0], Decimal("100"))
        self.assertEqual(loaded.frame["Area_in_Marla"].iloc[0], Decimal("5.0"))
        self.assertEqual(loaded.frame["bedrooms"].iloc[0], 0)
        self.assertEqual(len(loaded.sha256), 64)

    def test_invalid_schema_and_field_count(self):
        for invalid in (HEADER[:-1], (*HEADER[:-1], "city"), (*HEADER[:-1], "area")):
            with self.subTest(header=invalid), self.assertRaisesRegex(ValueError, "schema mismatch"):
                self.load([sale()], invalid)
        with self.assertRaisesRegex(ValueError, "expected 9 fields"):
            self.load([(*sale(), "extra")])

    def test_missing_malformed_and_wrong_types(self):
        invalid_values = [(sale(price=""), "missing value in price"),
                          (sale(price="free"), "price must be numeric"),
                          (sale(area="large"), "Area_in_Marla must be numeric"),
                          (sale(baths="1.5"), "baths must be a non-negative integer"),
                          (sale(bedrooms=-1), "bedrooms must be a non-negative integer"),
                          (sale(purpose="Sold"), "purpose must be For Sale or For Rent")]
        for row, message in invalid_values:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.load([row])

    def test_sales_scope_and_sequential_exclusions(self):
        rows = [sale(), sale(1, purpose="For Rent"), sale(2, area=0), sale(3, area=-5),
                sale(4, area="NaN"), sale(5, price="Inf", area=0), sale(6, price=0),
                sale(7, price=-30), sale(8, price="NaN"), sale(9, area=194, price=1)]
        result = prepare_sales(self.load(rows).frame)
        expected = {"for_rent": 1, "for_sale": 9, "nonpositive_area": 2,
                    "nonfinite_area": 1, "nonpositive_price": 2, "nonfinite_price": 2,
                    "analysis_rows": 2}
        self.assertEqual({key: result.counts[key] for key in expected}, expected)
        self.assertEqual(result.frame["bedrooms"].tolist(), [0, 0])
        self.assertEqual(result.frame["Area_in_Marla"].max(), Decimal(194))

    def test_exact_repeats_removed_but_different_prices_preserved(self):
        rows = [sale(), sale(1, area="5.00"), sale(2, price=120)]
        result = prepare_sales(self.load(rows).frame)
        self.assertEqual(result.counts["eligible_sales"], 3)
        self.assertEqual(result.counts["exact_repeat_rows"], 2)
        self.assertEqual(result.counts["exact_repeat_groups"], 1)
        self.assertEqual(result.counts["exact_duplicates_removed"], 1)
        self.assertEqual(result.frame["price"].tolist(), [Decimal(100), Decimal(120)])
        self.assertEqual(result.frame["group_id"].nunique(), 1)
        self.assertEqual(result.groups["multiple_price_groups"], 1)

    def test_group_is_independent_of_price_and_export_index(self):
        prepared = prepare_sales(self.load([sale(), sale(1, area=8)]).frame).frame
        changed = prepared.assign(price=[Decimal(1), Decimal(222)], price_log=[0, 1])
        changed[SOURCE_INDEX] = [30, 70]
        self.assertTrue(make_group_ids(changed).equals(prepared["group_id"]))
        self.assertTrue(make_group_ids(changed.iloc[::-1]).sort_index().equals(prepared["group_id"]))

    def test_group_normalization_retains_city_and_exact_area(self):
        rows = [sale(), sale(1, location=" GARDEN  East ", city="KARACHI"),
                sale(2, city="Lahore"), sale(3, location="Garden West"),
                sale(4, area="5.0000000000000000000000000000001")]
        result = prepare_sales(self.load(rows).frame)
        group_ids = result.frame["group_id"]
        self.assertEqual(group_ids.iloc[0], group_ids.iloc[1])
        self.assertEqual(group_ids.nunique(), 4)
        self.assertEqual(result.groups["groups_merging_original_profiles"], 1)
        self.assertEqual(result.groups["rows_in_normalization_merges"], 2)


if __name__ == "__main__":
    unittest.main()
