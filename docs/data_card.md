# House Prices 2023 data card

## Dataset overview

The local CSV contains 99,499 records for properties offered for sale or rent across five Pakistani cities. The project uses the reported price of properties marked `For Sale`. Price values are kept in original price units.

## Source and provenance

The [Gigasheet page linked in the original README](https://www.gigasheet.com/sample-data/house-prices-2023-dataset) described 99,499 rows and 10 columns during Phase 01. The local file has the same row count and overlapping property fields, but nine columns including an export index. During Phase 02 the URL redirected to the general sample-data page. The linked [spreadsheet viewer](https://app.gigasheet.com/spreadsheet/house-prices-2023-dataset/61ca5153_1dff_4eca_992a_278d3c8733bf) exposed no column metadata in the readable response. The missing or additional source column, export steps and byte-level match could not be established.

A public dataset published on Kaggle under the name [Zameen.com Property Data Pakistan](https://www.kaggle.com/datasets/huzzefakhan/zameencom-property-data-pakistan) documents similar fields alongside dates, coordinates and property identifiers. A matching series of fields does not establish lineage. The primary publisher, acquisition method, dataset version and collection period of the local export remain unverified. The year in the filename is a title label.

The source labels area in Marla. The Capital Development Authority gives 272.25 square feet per Marla in its regulation for Islamabad Capital Territory. The CSV's conversion convention and whether the reported field means land, built or net area remain unverified. The project keeps the source values in Marla. [Islamabad Capital Territory regulation](https://www.cda.gov.pk/Assets/pdf/1700736985_7eabd8af_eb07_4aac_be0a_b6c25bb31421_.pdf#page=116).

## Dataset fingerprint

| Field | Value |
| --- | --- |
| Local filename | `house_prices_2023.csv` |
| Size | 7,702,167 bytes |
| SHA-256 | `ec39691461232eefd60cf32e3b72db166eb08cedebd0fbf8b748dc05d1b54ba8` |
| Dimensions | 99,499 data rows, 9 fields |
| Format | Comma-separated, ASCII-compatible UTF-8, no BOM, LF line endings |

The notebook recomputes the fingerprint and structural counts from the local file. The split record applies to this fingerprint.

## Data schema

| CSV field | Parsed type | Meaning and use |
| --- | --- | --- |
| Blank first header / `Unnamed: 0` | Non-negative integer | Export row index retained for local traceability. Excluded from exact duplicate comparison, group keys and prediction inputs. |
| `property_type` | Nonblank text | Reported property type. |
| `price` | Exact decimal | Reported price. Analysis requires a finite, positive value. |
| `location` | Nonblank text | Reported locality. Use the city and locality together. |
| `city` | Nonblank text | Reported city. |
| `baths` | Non-negative integer | Reported bathroom count. |
| `purpose` | Two categorical values | `For Sale` or `For Rent`. Used to define scope. |
| `bedrooms` | Non-negative integer | Reported bedroom count. Zero is permitted. |
| `Area_in_Marla` | Exact decimal | Reported area in Marla. Analysis requires a finite, positive value. |

## Target and geographic coverage

The target is the value in `price` for a property marked `For Sale`. The CSV and source description do not establish whether this value is an asking price or a completed transaction amount. The currency and any scaling convention remain unverified.

The five city labels are Karachi, Lahore, Islamabad, Rawalpindi and Faisalabad. Locality can repeat across cities. The counts describe this snapshot and provide no sampling frame for the wider market. [Pakistan Bureau of Statistics census report](https://www.pbs.gov.pk/wp-content/uploads/2020/07/National-Census-Report-2023.pdf#page=134).

## Data quality and inclusion rules

| Step | Rows |
| --- | ---: |
| Raw data | 99,499 |
| Excluded rental records | 28,552 |
| Sales before numeric eligibility checks | 70,947 |
| Excluded nonfinite price | 0 |
| Excluded nonpositive price | 0 |
| Excluded nonfinite area | 0 |
| Excluded nonpositive area | 8 |
| Eligible sales | 70,939 |
| Excluded additional exact duplicate rows | 27,373 |
| Analysis rows | 43,566 |

The exclusion counts are sequential. Malformed rows, blank values, unknown purpose and invalid integer fields fail validation with the field and CSV line. Numeric prices and areas are parsed exactly before eligibility checks. All eight area exclusions have zero area. Zero-bedroom records and unusually small or large finite, positive area and price values remain eligible. Statistical tail rules are diagnostic.

## Duplicate records

Across the eligible sales population, 36,179 rows belong to 8,806 exact-repeat sets. The analysis keeps one row per set based on all observed fields except the export index. Numerically equivalent spellings such as `5` and `5.0` represent the same observed area. The categorical values remain as supplied when checking exact duplicates.

Different reported prices for the same observable profile remain in the analysis. After deduplication, 6,116 profile groups contain more than one reported price. Repeated records and identical observable profiles can represent distinct properties. Giving each exact record one vote reduces the weight of frequently repeated records. A later sensitivity comparison can retain all eligible rows and apply the frozen group assignments to every copy.

## Intended use and limitations

Use this snapshot to study reported price patterns and evaluate predictions for unseen observable profiles in represented areas. Feature–price analysis uses development data. Coverage is uneven across cities, localities, property types and area bands. A single listing date, unique property identifier, address, coordinate or sale transaction identifier is absent. The dataset provides no evidence for current market value, transaction pricing or temporal generalization. See the [validation protocol](validation_protocol.md) for group and geographic validation.

## Availability and usage conditions

The local CSV is ignored by Git. The dataset-specific license and redistribution permission remain unverified. The repository's Apache 2.0 license covers the project code and does not establish rights to the source data. Obtain and document permission from an authorized source before redistributing the CSV or its row-level derivatives. The review bundle includes only aggregate results alongside the Phase 02 files. [Gigasheet terms of use](https://gigasheet.com/terms-of-use).
