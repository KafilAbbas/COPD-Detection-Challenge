import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")

# ---------------------------
# Configuration
# ---------------------------
TRAIN_PATH = Path(__file__).resolve().parents[1] / "chronic-obstructive-pulmonary-disease-copd-risk" / "smoking.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------
# Load Data
# ---------------------------
print("Loading dataset...")
df = pd.read_csv(TRAIN_PATH)

# Rename target column for consistency
TARGET_COL = "has_copd_risk"
if TARGET_COL in df.columns:
    df = df.rename(columns={TARGET_COL: "target"})
else:
    raise ValueError(f"Target column '{TARGET_COL}' not found in dataset")

print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}\n")

# ---------------------------
# Domain Preprocessing (same as models)
# ---------------------------
def preprocess_data(df):
    """Apply domain-specific preprocessing"""
    df = df.copy()
    
    # Map categorical columns
    if "sex" in df.columns:
        df["sex"] = df["sex"].map({"M": 1, "F": 0})
    
    for col in ["oral_health_status", "tartar_presence"]:
        if col in df.columns:
            df[col] = df[col].map({"Y": 1, "N": 0}).fillna(0)
    
    if "dental_cavity_status" in df.columns:
        df["dental_cavity_status"] = pd.to_numeric(df["dental_cavity_status"], errors="coerce").fillna(0)
    
    # Convert numeric columns
    numeric_cols = [
        "age_group", "height_cm", "weight_kg", "waist_circumference_cm",
        "vision_left", "vision_right", "hearing_left", "hearing_right",
        "bp_systolic", "bp_diastolic", "fasting_glucose", "total_cholesterol",
        "triglycerides", "hdl_cholesterol", "ldl_cholesterol", "hemoglobin_level",
        "urine_protein_level", "serum_creatinine", "ast_enzyme_level",
        "alt_enzyme_level", "ggt_enzyme_level"
    ]
    
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    return df

df = preprocess_data(df)

# Drop patient_id for analysis
if "patient_id" in df.columns:
    df = df.drop(columns=["patient_id"])

# ---------------------------
# 1. CLASS IMBALANCE CHECK
# ---------------------------
print("=" * 60)
print("1. CLASS IMBALANCE ANALYSIS")
print("=" * 60)

class_counts = df["target"].value_counts().sort_index()
class_0 = class_counts[0]
class_1 = class_counts[1]
total = len(df)

ratio = max(class_0, class_1) / min(class_0, class_1)

print(f"Class 0 (No COPD Risk): {class_0:,} ({100*class_0/total:.2f}%)")
print(f"Class 1 (Has COPD Risk): {class_1:,} ({100*class_1/total:.2f}%)")
print(f"Imbalance Ratio: {ratio:.2f}:1")

# Determine imbalance level
if ratio < 1.5:
    imbalance_status = "Balanced"
elif ratio < 3.0:
    imbalance_status = "Modestly Imbalanced"
else:
    imbalance_status = "Heavily Imbalanced"

print(f"Dataset Status: {imbalance_status}\n")

# Plot countplot with percentages
fig, ax = plt.subplots(figsize=(10, 6))
bars = sns.countplot(data=df, x="target", palette="Set2", ax=ax)

# Add percentages on top of bars
for i, bar in enumerate(bars.patches):
    height = bar.get_height()
    percentage = 100 * height / total
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height):,}\n({percentage:.1f}%)',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_xlabel("Target Class", fontsize=14, fontweight='bold')
ax.set_ylabel("Count", fontsize=14, fontweight='bold')
ax.set_title(f"Class Distribution - {imbalance_status}", fontsize=16, fontweight='bold')
ax.set_xticklabels(['No COPD Risk (0)', 'Has COPD Risk (1)'])
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_class_distribution.png", dpi=300, bbox_inches='tight')
print(f"Saved: {OUTPUT_DIR / '01_class_distribution.png'}")
plt.close()

# ---------------------------
# 2. CORRELATION ANALYSIS
# ---------------------------
print("\n" + "=" * 60)
print("2. CORRELATION ANALYSIS")
print("=" * 60)

# Get numeric columns only
numeric_df = df.select_dtypes(include=[np.number])

# Calculate correlations with target
correlations = numeric_df.corr()["target"].drop("target").abs().sort_values(ascending=False)

print("\nTop 15 Features Correlated with Target:")
print("-" * 40)
for idx, (feat, corr) in enumerate(correlations.head(15).items(), 1):
    print(f"{idx:2d}. {feat:30s}: {corr:.4f}")

# Plot heatmap of top 15 features
top_features = correlations.head(15).index.tolist() + ["target"]
corr_matrix = numeric_df[top_features].corr()

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap="coolwarm", 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
            ax=ax)
ax.set_title("Correlation Heatmap - Top 15 Features", fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_correlation_heatmap.png", dpi=300, bbox_inches='tight')
print(f"\nSaved: {OUTPUT_DIR / '02_correlation_heatmap.png'}")
plt.close()

# ---------------------------
# 3. DISTRIBUTION ANALYSIS (KDE)
# ---------------------------
print("\n" + "=" * 60)
print("3. DISTRIBUTION ANALYSIS (KDE)")
print("=" * 60)

# Get top 6 features for distribution plots
top_6_features = correlations.head(6).index.tolist()
print(f"\nAnalyzing distributions for: {top_6_features}")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for idx, feature in enumerate(top_6_features):
    ax = axes[idx]
    
    # Plot KDE for each class
    for target_class in [0, 1]:
        data = df[df["target"] == target_class][feature].dropna()
        label = f"Class {target_class} ({'No COPD' if target_class == 0 else 'Has COPD'})"
        sns.kdeplot(data=data, ax=ax, label=label, fill=True, alpha=0.5, linewidth=2)
    
    ax.set_xlabel(feature, fontsize=11, fontweight='bold')
    ax.set_ylabel("Density", fontsize=11, fontweight='bold')
    ax.set_title(f"Distribution: {feature}", fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle("KDE Plots - Top 6 Features by Class", fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_kde_distributions.png", dpi=300, bbox_inches='tight')
print(f"Saved: {OUTPUT_DIR / '03_kde_distributions.png'}")
plt.close()

# ---------------------------
# 4. OUTLIER DETECTION (BOXPLOTS)
# ---------------------------
print("\n" + "=" * 60)
print("4. OUTLIER DETECTION (BOXPLOTS)")
print("=" * 60)

print(f"\nCreating boxplots for: {top_6_features}")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for idx, feature in enumerate(top_6_features):
    ax = axes[idx]
    
    # Create boxplot separated by target class
    sns.boxplot(data=df, x="target", y=feature, palette="Set2", ax=ax)
    
    # Calculate and display outlier statistics
    q1 = df[feature].quantile(0.25)
    q3 = df[feature].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = df[(df[feature] < lower_bound) | (df[feature] > upper_bound)][feature]
    outlier_pct = 100 * len(outliers) / len(df[feature].dropna())
    
    ax.set_xlabel("Target Class", fontsize=11, fontweight='bold')
    ax.set_ylabel(feature, fontsize=11, fontweight='bold')
    ax.set_title(f"{feature}\n(Outliers: {outlier_pct:.1f}%)", fontsize=12, fontweight='bold')
    ax.set_xticklabels(['No COPD (0)', 'Has COPD (1)'])
    ax.grid(True, alpha=0.3, axis='y')

plt.suptitle("Boxplots - Top 6 Features (Outlier Detection)", fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_boxplots_outliers.png", dpi=300, bbox_inches='tight')
print(f"Saved: {OUTPUT_DIR / '04_boxplots_outliers.png'}")
plt.close()

# ---------------------------
# 5. SUMMARY STATISTICS
# ---------------------------
print("\n" + "=" * 60)
print("5. SUMMARY STATISTICS")
print("=" * 60)

summary_stats = df[top_6_features + ["target"]].groupby("target").describe().T
summary_file = OUTPUT_DIR / "05_summary_statistics.csv"
summary_stats.to_csv(summary_file)
print(f"\nSaved summary statistics to: {summary_file}")

print("\nSummary Statistics by Class:")
print("-" * 40)
print(summary_stats)

# ---------------------------
# 6. MISSING VALUES CHECK
# ---------------------------
print("\n" + "=" * 60)
print("6. MISSING VALUES ANALYSIS")
print("=" * 60)

missing = df.isnull().sum()
missing_pct = 100 * missing / len(df)
missing_df = pd.DataFrame({
    "Missing_Count": missing,
    "Missing_Percentage": missing_pct
}).sort_values("Missing_Count", ascending=False)

missing_features = missing_df[missing_df["Missing_Count"] > 0]

if len(missing_features) > 0:
    print("\nFeatures with Missing Values:")
    print("-" * 40)
    print(missing_features)
    
    # Plot missing values
    fig, ax = plt.subplots(figsize=(12, 6))
    missing_features["Missing_Percentage"].plot(kind='barh', ax=ax, color='coral')
    ax.set_xlabel("Missing Percentage (%)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Features", fontsize=12, fontweight='bold')
    ax.set_title("Missing Values by Feature", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_missing_values.png", dpi=300, bbox_inches='tight')
    print(f"\nSaved: {OUTPUT_DIR / '06_missing_values.png'}")
    plt.close()
else:
    print("\nNo missing values detected in the dataset!")

# ---------------------------
# FINAL SUMMARY
# ---------------------------
print("\n" + "=" * 60)
print("EDA COMPLETE - SUMMARY")
print("=" * 60)
print(f"Dataset Shape: {df.shape}")
print(f"Target Variable: 'target' (renamed from '{TARGET_COL}')")
print(f"Class Balance: {imbalance_status} (Ratio {ratio:.2f}:1)")
print(f"Top Feature (Correlation): {correlations.index[0]} ({correlations.iloc[0]:.4f})")
print(f"\nAll visualizations saved to: {OUTPUT_DIR}")
print("\nGenerated Files:")
print("  1. 01_class_distribution.png")
print("  2. 02_correlation_heatmap.png")
print("  3. 03_kde_distributions.png")
print("  4. 04_boxplots_outliers.png")
print("  5. 05_summary_statistics.csv")
if len(missing_features) > 0:
    print("  6. 06_missing_values.png")
print("\n" + "=" * 60)
