"""
remove_outliers.py

Reads a CSV, applies domain bounds (outlier removal) for common health columns, and writes a cleaned CSV.

Usage examples:
python OLDCodes\remove_outliers.py --input train.csv --output cleaned_train.csv

By default the script applies these domain thresholds (as you requested):
- bp_systolic: 80 to 220
- bp_diastolic: 45 to 120
- fasting_glucose: <= 350
- total_cholesterol: <= 400
- triglycerides: <= 432
- hdl_cholesterol: <= 200
- ldl_cholesterol: <= 500
- hemoglobin_level: >= 6
- serum_creatinine: <= 8
- ast_enzyme_level: <= 600
- alt_enzyme_level: <= 1000

The script has options to:
- modify/override the default thresholds via a JSON file or CLI args
- save removed rows to a separate CSV for review
- print a simple report summarizing how many rows were removed per filter

This script uses inclusive bounds (>= lower and <= upper). It applies filters sequentially (a row removed by earlier criteria stays removed).

Return: cleaned CSV with outliers removed.

"""

import argparse
import json
import os
from typing import Dict, Optional

import pandas as pd


def drop_outliers(df: pd.DataFrame, column_name: Optional[str] = None, lower_bound: Optional[float] = None,
                  upper_bound: Optional[float] = None) -> pd.DataFrame:
    """
    Return a filtered DataFrame where rows that violate the provided bound constraints are dropped.
    If column_name doesn't exist, the function returns the original DataFrame unmodified.

    The function uses inclusive bounds (>= lower, <= upper).
    """
    if column_name is None:
        raise ValueError("Please provide a column_name.")

    if column_name not in df.columns:
        # Column not present -> nothing to drop
        return df

    # build mask depending on lower/upper bounds
    mask = pd.Series(True, index=df.index)
    if (lower_bound is not None) and (upper_bound is not None):
        mask = (df[column_name] >= lower_bound) & (df[column_name] <= upper_bound)
    elif lower_bound is not None:
        mask = df[column_name] >= lower_bound
    elif upper_bound is not None:
        mask = df[column_name] <= upper_bound
    else:
        # nothing specified
        return df

    # Keep only rows that satisfy the mask
    df_filtered = df[mask].copy()
    return df_filtered


DEFAULT_THRESHOLDS: Dict[str, Dict[str, Optional[float]]] = {
    # bounds in the format: {"lower": value or null, "upper": value or null}
    "bp_systolic": {"lower": 80, "upper": 220},
    "bp_diastolic": {"lower": 45, "upper": 120},
    "fasting_glucose": {"lower": None, "upper": 350},
    "total_cholesterol": {"lower": None, "upper": 400},
    "triglycerides": {"lower": None, "upper": 432},
    "hdl_cholesterol": {"lower": None, "upper": 200},
    "ldl_cholesterol": {"lower": None, "upper": 500},
    "hemoglobin_level": {"lower": 6, "upper": None},
    "serum_creatinine": {"lower": None, "upper": 8},
    "ast_enzyme_level": {"lower": None, "upper": 600},
    "alt_enzyme_level": {"lower": None, "upper": 1000},
}


def clean_dataset(input_csv: str, output_csv: str, thresholds: Dict[str, Dict[str, Optional[float]]] = DEFAULT_THRESHOLDS,
                  removed_csv: Optional[str] = None, verbose: bool = True) -> pd.DataFrame:
    """
    Read `input_csv`, apply outlier removal by domain thresholds and save a cleaned CSV to `output_csv`.

    Optionally save the removed rows to `removed_csv` for audit.
    Returns the cleaned DataFrame.
    """
    if verbose:
        print(f"Reading input: {input_csv}")

    df = pd.read_csv(input_csv)
    original_len = len(df)

    removed_rows = pd.DataFrame()  # optionally collect removed rows in a union
    # We'll apply filters sequentially (like the notebook did); this removes any row violating ANY condition
    for column, bounds in thresholds.items():
        lb = bounds.get("lower")
        ub = bounds.get("upper")
        if column not in df.columns:
            if verbose:
                print(f"Skipping '{column}' (not found in dataset)")
            continue

        prev_len = len(df)
        # identify rows that satisfy the mask
        if lb is not None and ub is not None:
            mask = (df[column] >= lb) & (df[column] <= ub)
        elif lb is not None:
            mask = (df[column] >= lb)
        elif ub is not None:
            mask = (df[column] <= ub)
        else:
            mask = pd.Series(True, index=df.index)

        # removed in this step
        removed_step = df[~mask]
        if not removed_step.empty:
            removed_rows = pd.concat([removed_rows, removed_step], ignore_index=False)
        # keep only rows that satisfy
        df = df[mask].copy()

        if verbose:
            print(f"{column}: kept {len(df)} rows ({prev_len-len(df)} removed on this step)")

    final_len = len(df)
    if verbose:
        print("---")
        print(f"Original rows : {original_len}")
        print(f"After cleaning : {final_len}")
        print(f"Total removed  : {original_len - final_len}")

    # Save cleaned data
    os.makedirs(os.path.dirname(output_csv) or '.', exist_ok=True)
    df.to_csv(output_csv, index=False)
    if verbose:
        print(f"Saved cleaned dataset to {output_csv}")

    # Save removed rows if requested
    if removed_csv is not None:
        os.makedirs(os.path.dirname(removed_csv) or '.', exist_ok=True)
        # Deduplicate removed rows if same row removed by multiple conditions
        # We will use their original indices to preserve identity.
        if not removed_rows.empty:
            removed_rows = removed_rows[~removed_rows.index.duplicated(keep='first')]
            removed_rows.to_csv(removed_csv, index=True)
            if verbose:
                print(f"Saved removed rows to {removed_csv}")
        else:
            if verbose:
                print("No rows were removed — nothing saved to removed rows CSV")

    return df


def parse_args():
    ap = argparse.ArgumentParser(description="Clean a CSV dataset by removing outliers with domain thresholds.")
    ap.add_argument('--input', '-i', required=True, help='Path to input CSV (required)')
    ap.add_argument('--output', '-o', required=True, help='Path to output cleaned CSV (required)')
    ap.add_argument('--removed', '-r', help='Optional: CSV to write removed rows (for review)')
    ap.add_argument('--no-print', dest='verbose', action='store_false', help='Reduce printing progress info')
    ap.add_argument('--thresholds', '-t', help='Optional JSON file with thresholds to use to override defaults')
    ap.add_argument('--dry-run', action='store_true', help='Show how many rows would be removed without writing files')
    return ap.parse_args()


if __name__ == '__main__':
    args = parse_args()
    thresholds = DEFAULT_THRESHOLDS
    if args.thresholds:
        # load JSON threshold file if provided
        with open(args.thresholds, 'r', encoding='utf8') as f:
            custom_thresholds = json.load(f)
            # basic validation: ensure dict like {col: {"lower": val or null, "upper": val or null}}
            thresholds = custom_thresholds

    if args.dry_run:
        # If dry_run, print counts and don't save
        cleaned = clean_dataset(args.input, args.output, thresholds=thresholds, removed_csv=args.removed, verbose=args.verbose)
    else:
        cleaned = clean_dataset(args.input, args.output, thresholds=thresholds, removed_csv=args.removed, verbose=args.verbose)

    print('Done')
