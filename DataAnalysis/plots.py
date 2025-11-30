# %%
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import math
import itertools
from plotly import graph_objects as go
from plotly.subplots import make_subplots

# 1. Setup Configuration
output_folder = 'raw_data_plots'
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"Created folder: {output_folder}")

# Define subfolder names for plot organization
subfolders = {
    'boxplots': os.path.join(output_folder, 'boxplots'),
    'kde': os.path.join(output_folder, 'kde'),
    'countplots': os.path.join(output_folder, 'countplots'),
    'stripplots': os.path.join(output_folder, 'stripplots'),
    'pointplots': os.path.join(output_folder, 'pointplots'),
    'bar_comparison': os.path.join(output_folder, 'bar_comparison'),
    'scatter': os.path.join(output_folder, 'scatter'),
    'correlation': os.path.join(output_folder, 'correlation'),
    'interactive': os.path.join(output_folder, 'interactive')
}

# Create each subfolder if it doesn't exist
for sf in subfolders.values():
    os.makedirs(sf, exist_ok=True)

# 2. Reload Raw Data (No row dropping)
df_raw = pd.read_csv('./chronic-obstructive-pulmonary-disease-copd-risk/train.csv')

# 3. Minimal Feature Engineering (Required for the plots to work)
# Calculate BMI
def calculate_bmi(weight_kg, height_cm):
    height_m = height_cm / 100 
    if weight_kg <= 0 or height_m <= 0:
        return np.nan
    else:
        return weight_kg / (height_m ** 2)

df_raw['BMI'] = df_raw.apply(lambda row: calculate_bmi(row['weight_kg'], row['height_cm']), axis=1)
df_raw['average_eyesight'] = df_raw[['vision_left', 'vision_right']].mean(axis=1)
df_raw['average_hearing'] = df_raw[['hearing_left', 'hearing_right']].mean(axis=1)

# Minimal Encoding (Required for the 'mean' calculations in your custom plots)
lbe = LabelEncoder()
if df_raw['sex'].dtype == 'object':
    df_raw['sex'] = lbe.fit_transform(df_raw['sex'].astype(str))
if df_raw['tartar_presence'].dtype == 'object':
    df_raw['tartar_presence'] = lbe.fit_transform(df_raw['tartar_presence'].astype(str))

print("Data loaded and features prepared. Starting image generation...")

# --- PLOTTING SECTION ---

# Helper to save figure
def save_plot(filename, subfolder=None):
    """Save the current Matplotlib figure into the given subfolder (or the root folder).
    If subfolder is None, it defaults to the main `output_folder`.
    """
    if subfolder and subfolder in subfolders:
        folder = subfolders[subfolder]
    elif subfolder:
        # Create custom subfolder inside output_root if not in the dict
        folder = os.path.join(output_folder, subfolder)
        os.makedirs(folder, exist_ok=True)
    else:
        folder = output_folder

    out_path = os.path.join(folder, filename)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

# 1. Age Group Boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(x='has_copd_risk', y='age_group', data=df_raw)
plt.title('Box Plot: COPD vs Age Group (Raw Data)')
save_plot('boxplot_age_group.png', subfolder='boxplots')

# 2. Age Group KDE
plt.figure(figsize=(10, 6))
sns.displot(data=df_raw, x='age_group', hue='has_copd_risk', kind='kde', fill=True)
plt.title('KDE: Age Group by COPD Risk')
save_plot('kde_age_group.png', subfolder='kde')

# 3. Sex Stacked Bar
plt.figure(figsize=(10, 6))
sns.countplot(x='sex', hue='has_copd_risk', data=df_raw, palette='pastel')
plt.title('Stacked Bar: Sex by COPD Risk')
save_plot('countplot_sex.png', subfolder='countplots')

# 4. BMI Boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(x='has_copd_risk', y='BMI', data=df_raw)
plt.title('Box Plot: COPD vs BMI')
save_plot('boxplot_bmi.png', subfolder='boxplots')

# 5. Weight Boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(x='has_copd_risk', y='weight_kg', data=df_raw)
plt.title('Box Plot: COPD vs Weight')
save_plot('boxplot_weight.png', subfolder='boxplots')

# 6. Waist Boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(x='has_copd_risk', y='waist_circumference_cm', data=df_raw)
plt.title('Box Plot: COPD vs Waist Circumference')
save_plot('boxplot_waist.png', subfolder='boxplots')

# 7. BMI Distribution
sns.displot(data=df_raw, x='BMI', hue='has_copd_risk', kind='kde', fill=True)
plt.title('KDE: BMI')
save_plot('kde_bmi.png', subfolder='kde')

# 8. Weight Distribution
sns.displot(data=df_raw, x='weight_kg', hue='has_copd_risk', kind='kde', fill=True)
plt.title('KDE: Weight')
save_plot('kde_weight.png', subfolder='kde')

# 9. Waist Distribution
sns.displot(data=df_raw, x='waist_circumference_cm', hue='has_copd_risk', kind='kde', fill=True)
plt.title('KDE: Waist Circumference')
save_plot('kde_waist.png', subfolder='kde')

# 10. Stripplot Weight
plt.figure(figsize=(10, 6))
sns.stripplot(x="weight_kg", y="has_copd_risk", data=df_raw, orient='h')
plt.title('Strip Plot: Weight vs COPD')
save_plot('stripplot_weight.png', subfolder='stripplots')

# 11. Pointplot Triglycerides
plt.figure(figsize=(10, 6))
sns.pointplot(x='has_copd_risk', y='triglycerides', data=df_raw)
plt.title('Point Plot: Triglycerides')
save_plot('pointplot_triglycerides.png', subfolder='pointplots')

# 12. Custom Bar Plot Function (Redefined to save)
def save_smoking_by_column(df):
    """
    Generate and save individual bar plots (one file per numeric column) comparing the mean
    of the column by `has_copd_risk` categories. Saves to `raw_data_plots/bar_comparison/`.
    """
    columns_to_plot = df.columns[(df.columns != 'has_copd_risk') & (df.columns != 'patient_id')]
    # Filter only numeric columns to avoid errors
    columns_to_plot = [c for c in columns_to_plot if np.issubdtype(df[c].dtype, np.number)]

    # Create an individual plot per column and save each
    for column in columns_to_plot:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.barplot(x='has_copd_risk', y=column, data=df, ax=ax)
        ax.set_title(f'COPD Risk vs {column}')
        ax.set_xlabel('has_copd_risk')
        ax.set_ylabel(column)

        # Annotate bar patches with numeric values (height)
        for bar in ax.patches:
            height = bar.get_height()
            if not math.isnan(height):
                ax.annotate(f'{height:.2f}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 6), textcoords='offset points', ha='center', fontsize=9)

        plt.tight_layout()
        safe_col = column.replace('/', '_').replace(' ', '_')
        filename = f'bar_{safe_col}.png'
        out_path = os.path.join(subfolders['bar_comparison'], filename)
        fig.savefig(out_path, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f"Saved: {out_path}")

save_smoking_by_column(df_raw)

# 13. Scatter Plot Matrix (Redefined to save)
def save_scatter_matrix(df):
    numeric_columns = [col for col in df.columns if col not in ['sex', 'has_copd_risk' ,'patient_id']]
    # Filter only numeric
    numeric_columns = [c for c in numeric_columns if np.issubdtype(df[c].dtype, np.number)]
    
    num_cols = len(numeric_columns)
    num_rows = int(math.ceil(num_cols / 2))
    
    fig, axes = plt.subplots(nrows=num_rows, ncols=2, figsize=(12, num_rows * 5))
    axes = axes.flatten() # Flatten to handle indexing easily

    for i in range(len(axes)):
        if i * 2 + 1 < len(numeric_columns): # Check if pair exists
            # Get specific pair
            # Note: Your original logic picked pairs sequentially. This is a simplified safe version.
            # We will just plot specific interesting pairs or standard iterator to avoid bounds errors
            pair = list(itertools.combinations(numeric_columns, 2))[i] 
            sns.scatterplot(x=pair[0], y=pair[1], data=df, ax=axes[i])
            axes[i].set_title(f'{pair[0]} vs {pair[1]}')
        else:
            axes[i].axis('off')
            
    plt.tight_layout()
    out_path = os.path.join(subfolders['scatter'], 'scatter_matrix.png')
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")

# Only run scatter if dataset isn't huge, otherwise it takes forever.
# save_scatter_matrix(df_raw) 
# (Uncomment above line if you want the scatter plots, keeping commented for speed)

# 14. Correlation Matrix
plt.figure(figsize=(16, 14))
# Drop non-numeric for correlation
df_corr = df_raw.select_dtypes(include=[np.number])
sns.heatmap(df_corr.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix (Raw Data)')
save_plot('correlation_matrix.png', subfolder='correlation')

# 15. Plotly Box Plot (Saved as HTML)
def save_plotly_box(df, columns):
    cols_per_row = 4
    num_rows = math.ceil(len(columns) / cols_per_row)
    actual_cols = min(len(columns), cols_per_row)

    fig = make_subplots(rows=num_rows, cols=actual_cols)

    for i, col in enumerate(columns):
        if col not in df.columns: continue
        row_pos = (i // cols_per_row) + 1
        col_pos = (i % cols_per_row) + 1
        fig.add_trace(go.Box(y=df[col], name=col), row=row_pos, col=col_pos)

    fig.update_layout(title='Box Plots (Raw)', height=400 * num_rows, width=250 * actual_cols)
    
    # Save as HTML
    file_path = os.path.join(subfolders['interactive'], 'interactive_boxplots.html')
    fig.write_html(file_path)
    print(f"Saved: {file_path}")

# Filter suitable columns for box plot
box_cols = [c for c in df_raw.columns if np.issubdtype(df_raw[c].dtype, np.number) and c not in ['patient_id']]
save_plotly_box(df_raw, box_cols)

print("\nAll raw data plots have been saved to the 'raw_data_plots' folder.")