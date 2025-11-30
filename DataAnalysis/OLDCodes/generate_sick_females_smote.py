import pandas as pd
import numpy as np
from pathlib import Path
import os
from imblearn.over_sampling import SMOTE

# Config
TRAIN_CSV = Path(__file__).resolve().parents[1] / "chronic-obstructive-pulmonary-disease-copd-risk" / "train.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Parameters
SEX_COL = 'sex'  # female expected as 0, male as 1
TARGET_COL = 'has_copd_risk'
SYNTHETIC_TO_ADD = 7000  # approximate number of synthetic sick female examples to add
RANDOM_STATE = 42


def preprocess_minimal(df: pd.DataFrame):
    """Minimal preprocessing to prepare for SMOTE: encode sex, map binary fields, ensure numeric types."""
    df = df.copy()
    # Map sex if not numeric
    if df[SEX_COL].dtype == object:
        df[SEX_COL] = df[SEX_COL].map({'M': 1, 'F': 0})

    # Map Y/N to 1/0 binary
    for c in ["oral_health_status", "tartar_presence"]:
        if c in df.columns:
            df[c] = df[c].map({'Y': 1, 'N': 0}).fillna(0)

    # Ensure numeric columns are numeric
    numeric_like = [
        "age_group","height_cm","weight_kg","waist_circumference_cm","vision_left","vision_right",
        "hearing_left","hearing_right","bp_systolic","bp_diastolic","fasting_glucose","total_cholesterol",
        "triglycerides","hdl_cholesterol","ldl_cholesterol","hemoglobin_level","urine_protein_level",
        "serum_creatinine","ast_enzyme_level","alt_enzyme_level","ggt_enzyme_level"
    ]
    for col in numeric_like:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


def main():
    print(f"Loading training data: {TRAIN_CSV}")
    df = pd.read_csv(TRAIN_CSV)
    df = preprocess_minimal(df)

    # Ensure columns
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in training data")
    if SEX_COL not in df.columns:
        raise ValueError(f"Sex column '{SEX_COL}' not found in training data")

    # Patient ID handling
    has_patient_id = 'patient_id' in df.columns
    if has_patient_id:
        max_id = df['patient_id'].max()
    else:
        max_id = 0

    # Compute group counts
    total = len(df)
    groups = {
        'sick_females': df[(df[SEX_COL] == 0) & (df[TARGET_COL] == 1)],
        'healthy_females': df[(df[SEX_COL] == 0) & (df[TARGET_COL] == 0)],
        'sick_males': df[(df[SEX_COL] == 1) & (df[TARGET_COL] == 1)],
        'healthy_males': df[(df[SEX_COL] == 1) & (df[TARGET_COL] == 0)]
    }

    # Print group sizes
    print("Original counts:")
    for k, v in groups.items():
        print(f"  {k}: {len(v)}")

    curr_sick_females = len(groups['sick_females'])
    if curr_sick_females == 0:
        print("No sick females in the data. Exiting.")
        return

    # Define new target for Sick Females
    new_sick_count = curr_sick_females + SYNTHETIC_TO_ADD
    print(f"Target sick females after SMOTE: {new_sick_count} (adding approx {SYNTHETIC_TO_ADD})")

    # Female-only data for SMOTE
    female_df = df[df[SEX_COL] == 0].copy()
    X_fem = female_df.drop(columns=[TARGET_COL, 'patient_id']) if 'patient_id' in female_df.columns else female_df.drop(columns=[TARGET_COL])
    y_fem = female_df[TARGET_COL]

    # Remove the sex column since it's constant among female subset (all 0)
    if SEX_COL in X_fem.columns:
        X_fem = X_fem.drop(columns=[SEX_COL])

    # SMOTE requires numeric input; make sure there are no non-numeric columns
    non_numeric_cols = X_fem.select_dtypes(include=['object']).columns.tolist()
    if len(non_numeric_cols) > 0:
        # Attempt to convert or drop these
        print(f"Non-numeric columns detected in features: {non_numeric_cols}. Attempting to drop them for SMOTE.")
        X_fem = X_fem.drop(columns=non_numeric_cols)

    # Compute sampling_strategy as dict: set minority class count desired
    # SMOTE expects a mapping from class label to number of samples to generate after resampling
    sampling_strategy = {1: new_sick_count}

    print("Running SMOTE for female subset...")
    smote = SMOTE(sampling_strategy=sampling_strategy, random_state=RANDOM_STATE)
    X_fem_res, y_fem_res = smote.fit_resample(X_fem, y_fem)

    # Post-process resampled female DataFrame
    female_resampled = pd.DataFrame(X_fem_res, columns=X_fem.columns)
    female_resampled[TARGET_COL] = y_fem_res

    # Add back the sex column
    female_resampled[SEX_COL] = 0

    # For synthetic patient_id: generate new IDs starting at max_id + 1
    num_new_samples = len(female_resampled) - len(female_df)
    print(f"SMOTE created {num_new_samples} new female rows (approx expected). Total females: {len(female_resampled)}")

    synt_ids = None
    if has_patient_id:
        # preserve original patient_id for the original ones; for synthetic ones assign new ids
        orig_ids = female_df['patient_id'].astype(int).values
        # For resampled female dataset, the original samples are present multiple times; it's safer to drop original patient_id and generate new ones for all rows
        starting_id = int(max_id) + 1
        synt_ids = np.arange(starting_id, starting_id + len(female_resampled))
        female_resampled['patient_id'] = synt_ids

    # Reattach any non-feature columns that were dropped (like 'tartar_presence' if dropped?) -- already captured; we only dropped non-numeric columns

    # Now reconstruct male data (unchanged)
    male_df = df[df[SEX_COL] == 1].copy()

    # Concatenate
    final_df = pd.concat([female_resampled, male_df], axis=0, ignore_index=True)

    # Preserve column order of original df
    final_cols = df.columns.tolist()
    # If synthetic generation removed some columns, ensure they exist with NaNs or filled
    for c in final_cols:
        if c not in final_df.columns:
            final_df[c] = np.nan

    final_df = final_df[final_cols]

    # Shuffle final dataset
    final_df = final_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    # Save to CSV
    out_path = OUTPUT_DIR / f"train_balanced_sick_females_add_{SYNTHETIC_TO_ADD}.csv"
    final_df.to_csv(out_path, index=False)
    print(f"Saved balanced training data to: {out_path}")

    # Print final group counts
    sf_final = final_df[(final_df[SEX_COL] == 0) & (final_df[TARGET_COL] == 1)]
    print(f"Final Sick Females count: {len(sf_final)}")
    print("Final group counts:")
    print(final_df.groupby([SEX_COL, TARGET_COL]).size())

    # Also save an example of synthetic rows (those with new patient_id range) if patient_id exists
    if has_patient_id:
        synt_mask = final_df['patient_id'] >= starting_id
        synt_examples = final_df[synt_mask].head(50)
        synt_examples.to_csv(OUTPUT_DIR / "synthetic_sick_female_examples.csv", index=False)
        print(f"Saved few synthetic examples to: {OUTPUT_DIR / 'synthetic_sick_female_examples.csv'}")


if __name__ == '__main__':
    main()
