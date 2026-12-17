# VirtualWorks Data Science Internship — Task 2
## Data Cleaning and Feature Engineering

This submission completes the supplied Task 2 brief using `used_car_listings.csv`.

### Files
- `cleaning_pipeline_starter.py` — reusable `clean_listings(df)` and `add_features(df)` functions, followed by categorical encoding and output generation.
- `used_car_listings_clean.csv` — cleaned, feature-engineered and one-hot-encoded dataset.
- `cleaning_log.xlsx` — row counts and rationale for each step, plus the feature definitions.
- `used_car_listings.csv` — original input data supplied with the task.
- `data_dictionary.csv` — original data dictionary.

### Run
Install the dependencies if needed:
```bash
pip install pandas numpy openpyxl
```
Keep the Python file and original CSV in the same folder, then run:
```bash
python cleaning_pipeline_starter.py
```
The script writes `used_car_listings_clean.csv` and `cleaning_log.xlsx` to the same folder. Paths are resolved relative to the script, so it can be launched from another working directory too.

### Cleaning decisions
1. Removed fully identical duplicate rows.
2. Removed re-posted cars by comparing every column except `listing_id`, as explicitly defined in the task.
3. Standardised fuel labels and case, converted `M`/`A` to `Manual`/`Automatic`, trimmed spaces, and consolidated `Bangalore` into `Bengaluru` and `New Delhi` into `Delhi`.
4. Converted numeric columns to numeric types and blank strings to missing values.
5. Corrected the three obvious 100x price-entry errors (`980`, `1450`, `1200` lakh to `9.80`, `14.50`, `12.00` lakh). Zero prices were treated as missing. Rows with more than 500,000 km or model years outside 2010–2025 were removed rather than capped.
6. Imputed non-electric mileage by fuel/body type and engine size by make, with a global median fallback. Missing owner labels were filled with the mode. Missing/zero prices were filled using the make-level median (then overall median). Electric vehicles retain missing engine and mileage values because those fields are not applicable to EVs.

### Engineered features
- `car_age`: `2025 - year`, floored at zero.
- `km_per_year`: `km_driven / max(car_age, 1)` to avoid division by zero.
- `is_first_owner`: 1 for first-owner listings, otherwise 0.
- `is_automatic`: 1 for automatic transmission, otherwise 0.
- `is_electric`: 1 for electric listings, otherwise 0.

Categorical predictors (`make`, `body_type`, `fuel`, `transmission`, `owners`, `city`, `seller_type`) are one-hot encoded. `listing_id` is retained as an identifier and is not encoded.

### Validation
The completed script was run successfully against the supplied dataset. It processed 4,269 raw rows and produced 4,174 rows and 48 columns. The final file contains no duplicate rows. Remaining missing values are limited to `engine_cc` and `mileage_kmpl` for electric vehicles (not applicable fields).
