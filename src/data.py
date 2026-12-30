"""Load the audited CSV and prepare an in-memory sales analysis population."""

import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import pandas as pd


SOURCE_INDEX = "Unnamed: 0"
GROUP_COLUMNS = ("city", "location", "property_type", "Area_in_Marla", "baths", "bedrooms")
EXPECTED_COLUMNS = (SOURCE_INDEX, "property_type", "price", "location", "city",
                    "baths", "purpose", "bedrooms", "Area_in_Marla")
OBSERVED_COLUMNS = tuple(column for column in EXPECTED_COLUMNS if column != SOURCE_INDEX)
GROUP_VERSION = "profile-v1"


@dataclass(frozen=True)
class LoadedData:
    frame: pd.DataFrame
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class SalesData:
    frame: pd.DataFrame
    counts: dict[str, int]
    groups: dict[str, int]


def _whole_number(value: str, column: str, row_number: int) -> int:
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"CSV row {row_number}: {column} must be a non-negative integer.")
    number = int(value)
    if number > 2**63 - 1:
        raise ValueError(f"CSV row {row_number}: {column} exceeds the supported integer range.")
    return number


def _decimal_number(value: str, column: str, row_number: int) -> Decimal:
    try:
        if "_" in value:
            raise InvalidOperation
        return Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"CSV row {row_number}: {column} must be numeric.") from error


def load_house_data(path: str | Path) -> LoadedData:
    """Read the expected UTF-8 CSV, keeping exact decimals and the export index."""
    payload = Path(path).read_bytes()
    try:
        content = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Expected a UTF-8 house prices CSV.") from error

    reader = csv.reader(StringIO(content, newline=""), strict=True)
    try:
        header = next(reader, [])
        header = [SOURCE_INDEX if index == 0 and name == "" else name
                  for index, name in enumerate(header)]
        if len(header) != len(EXPECTED_COLUMNS) or set(header) != set(EXPECTED_COLUMNS):
            missing = sorted(set(EXPECTED_COLUMNS) - set(header))
            unexpected = sorted(set(header) - set(EXPECTED_COLUMNS))
            raise ValueError(
                "CSV schema mismatch: expected each of the nine columns once. "
                f"Missing: {missing}. Unexpected: {unexpected}."
            )

        records = []
        for values in reader:
            row_number = reader.line_num
            if len(values) != len(header):
                raise ValueError(f"CSV row {row_number}: expected {len(header)} fields.")
            record = dict(zip(header, values))
            for column, value in record.items():
                if not value.strip():
                    raise ValueError(f"CSV row {row_number}: missing value in {column}.")
            if record["purpose"] not in {"For Sale", "For Rent"}:
                raise ValueError(f"CSV row {row_number}: purpose must be For Sale or For Rent.")
            for column in (SOURCE_INDEX, "baths", "bedrooms"):
                record[column] = _whole_number(record[column], column, row_number)
            for column in ("price", "Area_in_Marla"):
                record[column] = _decimal_number(record[column], column, row_number)
            records.append(record)
    except csv.Error as error:
        raise ValueError(f"Malformed CSV near line {reader.line_num}: {error}") from error

    if not records:
        raise ValueError("The house prices CSV has no data rows.")
    return LoadedData(pd.DataFrame.from_records(records, columns=EXPECTED_COLUMNS),
                      sha256(payload).hexdigest(), len(payload))


def _canonical_area(area: Decimal) -> str:
    """Remove redundant decimal zeroes exactly, without context rounding."""
    _, digits, exponent = area.as_tuple()
    trimmed = "".join(map(str, digits)).rstrip("0")
    return f"{trimmed}e{exponent + len(digits) - len(trimmed)}"


def make_group_ids(frame: pd.DataFrame) -> pd.Series:
    """Hash the normalized positive-area profile of each prepared sales record."""
    def group_id(city, location, property_type, area, baths, bedrooms):
        categories = [" ".join(value.casefold().split())
                      for value in (city, location, property_type)]
        payload = [GROUP_VERSION, *categories, _canonical_area(area), int(baths), int(bedrooms)]
        encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        return sha256(encoded).hexdigest()

    profiles = frame.loc[:, list(GROUP_COLUMNS)].itertuples(index=False, name=None)
    return pd.Series((group_id(*profile) for profile in profiles), index=frame.index,
                     name="group_id", dtype="string")


def prepare_sales(frame: pd.DataFrame) -> SalesData:
    """Filter sales, report exclusions and remove exact observed duplicates."""
    sales = frame.loc[frame["purpose"].eq("For Sale")].copy()
    counts = {"raw_rows": len(frame), "raw_columns": len(frame.columns),
              "for_rent": len(frame) - len(sales), "for_sale": len(sales)}
    for column, name in (("price", "price"), ("Area_in_Marla", "area")):
        finite = sales[column].map(Decimal.is_finite).astype(bool)
        counts[f"nonfinite_{name}"] = int((~finite).sum())
        sales = sales.loc[finite]
        positive = sales[column].map(lambda value: value > 0).astype(bool)
        counts[f"nonpositive_{name}"] = int((~positive).sum())
        sales = sales.loc[positive]

    counts["eligible_sales"] = len(sales)
    observed_columns = list(OBSERVED_COLUMNS)
    repeated = sales.duplicated(observed_columns, keep=False)
    counts["exact_repeat_rows"] = int(repeated.sum())
    counts["exact_repeat_groups"] = len(sales.loc[repeated].drop_duplicates(observed_columns))
    prepared = sales.drop_duplicates(observed_columns).reset_index(drop=True)
    counts["exact_duplicates_removed"] = len(sales) - len(prepared)
    counts["analysis_rows"] = len(prepared)
    if prepared.empty:
        raise ValueError("No eligible sales remain after price and area validation.")

    prepared["group_id"] = make_group_ids(prepared)
    original_profiles = prepared.loc[:, [*GROUP_COLUMNS, "group_id"]].drop_duplicates()
    profiles_per_group = original_profiles.groupby("group_id").size()
    collisions = profiles_per_group.index[profiles_per_group.gt(1)]
    group_sizes = prepared.groupby("group_id").size()
    distinct_prices = prepared.groupby("group_id")["price"].nunique()
    groups = {
        "original_profiles": len(original_profiles),
        "normalized_groups": len(group_sizes),
        "groups_merging_original_profiles": len(collisions),
        "rows_in_normalization_merges": int(prepared["group_id"].isin(collisions).sum()),
        "multirow_groups": int(group_sizes.gt(1).sum()),
        "multiple_price_groups": int(distinct_prices.gt(1).sum()),
        "largest_group_rows": int(group_sizes.max()),
    }
    return SalesData(prepared, counts, groups)
