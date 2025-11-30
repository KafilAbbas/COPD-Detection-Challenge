import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC
import time

# Make sure we can import the feature engine
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "Feature_Engine"))
from feature_engine import apply_feature_config

# ---------------------------
# Configuration
# ---------------------------

# TRAIN_PATH = Path(__file__).resolve().parents[2] / "chronic-obstructive-pulmonary-disease-copd-risk" / "train_balanced_sick_females_add_7000.csv"
# TRAIN_PATH = Path(__file__).resolve().parents[2] / "chronic-obstructive-pulmonary-disease-copd-risk" / "train_balanced_sick_females_add_7000.csv"
# TRAIN_PATH = Path(__file__).resolve().parents[2] / "chronic-obstructive-pulmonary-disease-copd-risk" / "trainFemale.csv"
TRAIN_PATH = Path(__file__).resolve().parents[2] / "chronic-obstructive-pulmonary-disease-copd-risk" / "train.csv"

TEST_PATH = Path(__file__).resolve().parents[2] / "chronic-obstructive-pulmonary-disease-copd-risk" / "test.csv"
FEATURE_CONFIG = Path(__file__).resolve().parent / "feature_config.json"
TARGET_COLUMN = "has_copd_risk"
OUT_DIR = Path(__file__).resolve().parent / "SVN_outputs"
N_SPLITS = 5  # modest CV for first try
RANDOM_STATE = 42

# ---------------------------
# Domain Preprocessing
# ---------------------------

def domain_preprocessing(df: pd.DataFrame, is_train: bool = True):
    df = df.copy()
    id_series = df["patient_id"].copy() if "patient_id" in df.columns else None

    # Map categorical string columns
    def _map_sex_safe(series: pd.Series) -> pd.Series:
        """Map sex values robustly handling both 'M'/'F' and 1/0 encodings.
        Any values that are not convertible will be filled with 0 (female) by default.
        """
        # If it's object-like with string values, try to map common strings to 0/1
        s = series.copy()
        if s.dtype == object or s.apply(lambda x: isinstance(x, str)).any():
            s_str = s.astype(str).str.strip().str.upper()
            mapped = s_str.map({"M": 1, "F": 0, "MALE": 1, "FEMALE": 0, "1": 1, "0": 0})
            # If mapped contains NaN, try coercing to numeric (handles '1.0', '0.0')
            coerced = pd.to_numeric(s, errors="coerce")
            mapped = mapped.fillna(coerced)
        else:
            # Already numeric; coerce safely
            mapped = pd.to_numeric(s, errors="coerce")

        # Fill any remaining missing values with 0 (assume female) to avoid int casting errors
        mapped = mapped.fillna(0).astype(int)
        return mapped

    if "sex" in df.columns:
        df["sex"] = _map_sex_safe(df["sex"])
    def _map_binary_safe(series: pd.Series) -> pd.Series:
        s = series.copy()
        if s.dtype == object or s.apply(lambda x: isinstance(x, str)).any():
            s_str = s.astype(str).str.strip().str.upper()
            mapped = s_str.map({"Y": 1, "N": 0, "YES": 1, "NO": 0, "TRUE": 1, "FALSE": 0, "1": 1, "0": 0})
            coerced = pd.to_numeric(s, errors="coerce")
            mapped = mapped.fillna(coerced)
        else:
            mapped = pd.to_numeric(s, errors="coerce")
        mapped = mapped.fillna(0).astype(int)
        return mapped

    for col in ["oral_health_status", "tartar_presence"]:
        if col in df.columns:
            df[col] = _map_binary_safe(df[col])

    # dental_cavity_status already 0/1; ensure int
    if "dental_cavity_status" in df.columns:
        df["dental_cavity_status"] = pd.to_numeric(df["dental_cavity_status"], errors="coerce").fillna(0).astype(int)

    # Ensure numeric columns convert cleanly
    numeric_like = [
        "age_group","height_cm","weight_kg","waist_circumference_cm","vision_left","vision_right",
        "hearing_left","hearing_right","bp_systolic","bp_diastolic","fasting_glucose","total_cholesterol",
        "triglycerides","hdl_cholesterol","ldl_cholesterol","hemoglobin_level","urine_protein_level",
        "serum_creatinine","ast_enzyme_level","alt_enzyme_level","ggt_enzyme_level"
    ]
    for col in numeric_like:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop target from test if present (should not be)
    if not is_train and TARGET_COLUMN in df.columns:
        df = df.drop(columns=[TARGET_COLUMN])

    return df, id_series

# ---------------------------
# Feature Engineering Wrapper
# ---------------------------

def apply_features(df: pd.DataFrame, sort_corr: bool = False):
    # Apply feature engine config (raw columns only for first try)
    # Returns processed df with engineered/processed columns
    target_col_for_sorting = TARGET_COLUMN if TARGET_COLUMN in df.columns else None
    df_with_feats, created_features, column_to_expression = apply_feature_config(
        df, FEATURE_CONFIG, target_column=target_col_for_sorting, sort_by_correlation=sort_corr
    )
    return df_with_feats, created_features, column_to_expression

# ---------------------------
# Correlation Reporting
# ---------------------------

def compute_and_save_correlations(df: pd.DataFrame, target_col: str, out_dir: Path, column_to_expression: dict | None = None):
    # Compute Pearson correlations for numeric columns and save artifacts
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] == 0:
        print("No numeric columns found for correlation computation.")
        return

    corr = num.corr(method="pearson")
    out_dir.mkdir(parents=True, exist_ok=True)
    corr_path = out_dir / "correlations.csv"
    corr.to_csv(corr_path)
    try:
        corr.to_json(out_dir / "correlations.json")
    except Exception:
        pass
    print(f"Saved correlations to {corr_path}")

    # Optional bar plot (if matplotlib available)
    if target_col in num.columns:
        try:
            import matplotlib.pyplot as plt  # type: ignore
        except Exception:
            print("matplotlib not available; skipping correlation plot.")
            return

        target_corrs = corr[target_col].drop(target_col).abs().sort_values(ascending=True)

        labels_map = column_to_expression or {}
        labels = [labels_map.get(idx, idx) for idx in target_corrs.index]

        plt.figure(figsize=(14, 10))
        bars = plt.barh(range(len(target_corrs)), target_corrs.values)
        # simple coloring by magnitude
        for i, v in enumerate(target_corrs.values):
            if v > 0.7:
                bars[i].set_color('darkred')
            elif v > 0.5:
                bars[i].set_color('red')
            elif v > 0.3:
                bars[i].set_color('orange')
            elif v > 0.1:
                bars[i].set_color('lightcoral')
            else:
                bars[i].set_color('lightgray')

        plt.yticks(range(len(target_corrs)), labels, fontsize=9)
        plt.xlabel('Absolute Correlation with Target', fontsize=12)
        plt.title(f'Feature Correlations with {target_col}', fontsize=14)
        plt.grid(axis='x', alpha=0.3)
        for i, v in enumerate(target_corrs.values):
            plt.text(v + 0.01, i, f"{v:.3f}", va='center', fontsize=8)
        plt.tight_layout()
        plot_path = out_dir / 'correlation_barplot.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved correlation bar plot to {plot_path}")

# ---------------------------
# Training & Evaluation
# ---------------------------

def cross_validate_svm(df: pd.DataFrame, features: list):
    X = df[features].values
    y = df[TARGET_COLUMN].astype(int).values

    scaler = StandardScaler()
    # LinearSVC is much faster than SVC for large datasets
    model = LinearSVC(random_state=RANDOM_STATE, max_iter=2000, dual="auto", verbose=0)
    pipe = Pipeline([
        ("scaler", scaler),
        ("svc", model)
    ])

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_preds = np.zeros(len(X), dtype=int)
    fold_accuracies = []
    fold_f1s = []

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), start=1):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        print(f"Training Fold {fold}/{N_SPLITS}...", flush=True)
        start_time = time.time()
        pipe.fit(X_tr, y_tr)
        train_time = time.time() - start_time
        
        preds = pipe.predict(X_val)
        oof_preds[val_idx] = preds
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds)
        fold_accuracies.append(float(acc))
        fold_f1s.append(float(f1))
        print(f"Fold {fold} completed in {train_time:.1f}s - Accuracy: {acc:.4f} F1: {f1:.4f}")

    report = {
        "cv_accuracy_mean": float(np.mean(fold_accuracies)),
        "cv_accuracy_folds": fold_accuracies,
        "cv_f1_mean": float(np.mean(fold_f1s)),
        "cv_f1_folds": fold_f1s,
        "features_used": features,
        "n_splits": N_SPLITS,
        "model": "LinearSVC_default"
    }
    return pipe, oof_preds, report

# ---------------------------
# Main Execution
# ---------------------------

def main():
    print(f"Loading training data from {TRAIN_PATH}")
    train_df = pd.read_csv(TRAIN_PATH)
    train_df, train_ids = domain_preprocessing(train_df, is_train=True)

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in training data.")

    # Feature engineering (sort correlations to update config on first run)
    train_df_fe, created_features, column_to_expression = apply_features(train_df, sort_corr=True)

    if not created_features:
        # Fallback: use all columns except ID/target
        created_features = [c for c in train_df_fe.columns if c not in (TARGET_COLUMN, "patient_id")]
        print("WARNING: No features created from config; using fallback columns.")

    # STRICT MODE: Keep only created features + target
    train_df_strict = train_df_fe[created_features + [TARGET_COLUMN]]

    # Correlation report (like LinearRegression)
    compute_and_save_correlations(train_df_strict, TARGET_COLUMN, OUT_DIR, column_to_expression)

    print(f"Training SVM with {len(created_features)} features.")
    model, oof_preds, report = cross_validate_svm(train_df_strict, created_features)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save OOF predictions
    oof_df = pd.DataFrame({
        "patient_id": train_ids if train_ids is not None else np.arange(1, len(oof_preds) + 1),
        "oof_pred": oof_preds,
        TARGET_COLUMN: train_df[TARGET_COLUMN].astype(int).values
    })
    oof_df.to_csv(OUT_DIR / "oof_predictions.csv", index=False)
    print(f"Saved OOF predictions to {OUT_DIR / 'oof_predictions.csv'}")

    # Save CV report
    with open(OUT_DIR / "cv_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved CV report to {OUT_DIR / 'cv_report.json'}")

    # Train final model on full data
    print("\nTraining final model on full dataset...", flush=True)
    final_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", LinearSVC(random_state=RANDOM_STATE, max_iter=2000, dual="auto", verbose=0))
    ])
    final_pipe.fit(train_df_strict[created_features].values, train_df_strict[TARGET_COLUMN].astype(int).values)
    print("Final model trained on full training data.")

    # Predict on test
    if TEST_PATH.exists():
        print(f"Loading test data from {TEST_PATH}")
        test_df = pd.read_csv(TEST_PATH)
        test_df_proc, test_ids = domain_preprocessing(test_df, is_train=False)
        test_df_fe, _, _ = apply_features(test_df_proc, sort_corr=False)

        # Ensure only the training feature set
        missing = [f for f in created_features if f not in test_df_fe.columns]
        if missing:
            print(missing)
            print(f"WARNING: Missing features in test set: {missing}")
            print(f"Padding missing features with zeros.")
            # Add missing columns filled with zeros
            for feat in missing:
                test_df_fe[feat] = 0
        
        # Ensure same order as training
        testX = test_df_fe[created_features].values
        test_preds = final_pipe.predict(testX)

        test_out = pd.DataFrame({
            "patient_id": test_ids if test_ids is not None else np.arange(1, len(test_preds) + 1),
            TARGET_COLUMN: test_preds.astype(int)
        })
        test_out.to_csv(OUT_DIR / "test_predictions.csv", index=False)
        print(f"Saved test predictions to {OUT_DIR / 'test_predictions.csv'}")

        # Submission file(s)
        submission_path = OUT_DIR / "submission.csv"
        test_out.to_csv(submission_path, index=False)
        print(f"Saved submission to {submission_path}")

        central_sub_dir = Path(__file__).resolve().parents[2] / "SubmissionFiles"
        central_sub_dir.mkdir(parents=True, exist_ok=True)
        central_submission_path = central_sub_dir / "SVN_submission.csv"
        test_out.to_csv(central_submission_path, index=False)
        print(f"Saved submission copy to {central_submission_path}")
    else:
        print("Test file not found; skipping prediction phase.")

if __name__ == "__main__":
    main()
