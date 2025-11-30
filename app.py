"""
Streamlit EDA App for COPD / Smoker Status Prediction Dataset

Features:
- CSV Upload or sample dataset preload
- Automated Health Check ("Doctor") for Global and Conditional Class Imbalance
- Skewness detection for numeric columns
- Interactive tabs: Distributions, Interactions, Correlations
- Split-by-Sex option to reveal conditional bias

Tech: streamlit, pandas, plotly.express

Run: streamlit run app.py

"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from typing import Optional, Tuple, List, Dict

# ---------------------------
# Constants & Utility
# ---------------------------
SAMPLE_CSV_PATH = Path(__file__).resolve().parent / "chronic-obstructive-pulmonary-disease-copd-risk" / "smoking.csv"
TARGET_POSSIBLE_NAMES = ["has_copd_risk", "target", "has_copd", "smoker", "smoking_status"]
SEX_POSSIBLE_NAMES = ["sex", "gender"]

# ---------------------------
# Caching for performance
# ---------------------------
@st.cache_data
def read_csv_from_path(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

@st.cache_data
def read_csv_from_bytes(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)

# ---------------------------
# Data Helpers
# ---------------------------

def find_target_column(df: pd.DataFrame) -> Optional[str]:
    for candidate in TARGET_POSSIBLE_NAMES:
        if candidate in df.columns:
            return candidate
    # fallback: if there is a binary column with name 'target' or last column
    if 'target' in df.columns:
        return 'target'
    # try to find a binary column
    for col in df.columns:
        unique_vals = df[col].dropna().unique()
        if set(unique_vals).issubset({0, 1}) or set(map(str, unique_vals)).issubset({'0', '1'}):
            return col
    return None


def standardize_sex_column(df: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[str]]:
    """Find and normalize sex column to values 'M' and 'F'.
    Returns (df, sex_col_name) or (df, None) if not found.
    """
    sex_col = None
    for candidate in SEX_POSSIBLE_NAMES:
        if candidate in df.columns:
            sex_col = candidate
            break
    if sex_col is None:
        # try common variants
        for c in df.columns:
            if c.lower() in ["gender", "sex"]:
                sex_col = c
                break
    if sex_col is None:
        return df, None

    # Normalize values
    s = df[sex_col].dropna().unique()
    if all(str(v).upper() in {"M", "F", "MALE", "FEMALE"} for v in s):
        def map_val(v):
            if pd.isnull(v):
                return np.nan
            v = str(v).strip().upper()
            if v.startswith('M'):
                return 'M'
            if v.startswith('F'):
                return 'F'
            return np.nan
        df[sex_col] = df[sex_col].apply(map_val)
    else:
        # numeric mapping: assume 1/0 map to M/F or Male/Female
        if set(df[sex_col].dropna().unique()).issubset({0, 1}):
            df[sex_col] = df[sex_col].map({1: 'M', 0: 'F'})
        else:
            # try string '1'/'0'
            try:
                df[sex_col] = df[sex_col].astype(float).map({1.0: 'M', 0.0: 'F'})
            except Exception:
                # Leave as-is; return as string
                df[sex_col] = df[sex_col].astype(str)

    return df, sex_col


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Minimal preprocessing: convert recognized numeric columns to numeric and standardize common flags."""
    df = df.copy()

    # Standardize column names
    df.columns = [col.strip() for col in df.columns]

    # Try to coerce numeric-ish columns
    for col in df.columns:
        if df[col].dtype == object:
            # ignore if a likely string column like name or id
            if col.lower() not in {'patient_id', 'patient', 'id'}:
                # attempt to convert
                try:
                    df[col] = pd.to_numeric(df[col], errors='ignore')
                except Exception:
                    pass
    return df

# ---------------------------
# Doctor Module - Health Checks
# ---------------------------

def compute_global_class_balance(df: pd.DataFrame, target_col: str) -> Dict[str, float]:
    counts = df[target_col].value_counts(dropna=False)
    total = len(df)
    ratio = (counts.max() / counts.min()) if counts.min() > 0 else float('inf')
    return {
        'count_0': int(counts.get(0, 0)),
        'count_1': int(counts.get(1, 0)),
        'pct_0': float(counts.get(0, 0)) / total if total > 0 else 0.0,
        'pct_1': float(counts.get(1, 0)) / total if total > 0 else 0.0,
        'imbalance_ratio': ratio
    }


def compute_conditional_imbalance(df: pd.DataFrame, target_col: str, sex_col: str) -> Dict[str, float]:
    # compute positive-rate (target == 1) per sex
    stats = {}
    if sex_col is None:
        return {}
    for sex_val in ['M', 'F']:
        subset = df[df[sex_col] == sex_val]
        if len(subset) == 0:
            stats[f'{sex_val}_positive_rate'] = np.nan
            stats[f'{sex_val}_count'] = 0
            continue
        pos_rate = subset[target_col].dropna().astype(float).mean()
        stats[f'{sex_val}_positive_rate'] = float(pos_rate)
        stats[f'{sex_val}_count'] = int(len(subset))
    stats['diff_absolute'] = abs(stats.get('M_positive_rate', 0) - stats.get('F_positive_rate', 0))
    return stats


def detect_skewed_columns(df: pd.DataFrame, threshold: float = 1.0) -> List[str]:
    numeric_df = df.select_dtypes(include=[np.number])
    skewed_cols = []
    for col in numeric_df.columns:
        if numeric_df[col].dropna().shape[0] < 2:
            continue
        try:
            skewness = numeric_df[col].skew()
            if abs(skewness) > threshold:
                skewed_cols.append(col)
        except Exception:
            continue
    return skewed_cols

# ---------------------------
# Plot Functions
# ---------------------------

def plot_histogram(df: pd.DataFrame, column: str, target_col: str, nbins: int = 40, title: Optional[str] = None):
    fig = px.histogram(df, x=column, color=target_col, nbins=nbins, marginal='box', barmode='overlay', opacity=0.7,
                       color_discrete_map={0: '#1f77b4', 1: '#ff7f0e'})
    fig.update_layout(title=title or f"Histogram: {column}", xaxis_title=column, yaxis_title='Count')
    return fig


def plot_boxplot(df: pd.DataFrame, column: str, target_col: str, title: Optional[str] = None):
    fig = px.box(df, x=target_col, y=column, color=target_col, color_discrete_map={0: '#1f77b4', 1: '#ff7f0e'})
    fig.update_layout(title=title or f"Boxplot: {column}", xaxis_title='Target Class', yaxis_title=column)
    return fig


def plot_scatter_interaction(df: pd.DataFrame, x: str, y: str, target_col: str):
    fig = px.scatter(df, x=x, y=y, color=target_col, opacity=0.6,
                     color_discrete_map={0: '#1f77b4', 1: '#ff7f0e'}, hover_data=df.columns)
    fig.update_layout(title=f"Scatter: {y} vs {x}", xaxis_title=x, yaxis_title=y)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: List[str]):
    corr = df[numeric_cols].corr()
    fig = px.imshow(corr, text_auto='.2f', aspect='auto', color_continuous_scale='RdBu_r', origin='lower')
    fig.update_layout(title='Correlation Heatmap', xaxis_title='', yaxis_title='')
    return fig

# ---------------------------
# Streamlit Layout
# ---------------------------

def main():
    st.set_page_config(page_title='COPD: Interactive EDA', layout='wide', page_icon='🩺')
    st.title('🩺 COPD / Smoker Status — Interactive EDA')

    st.markdown(
        """
        Upload a CSV or use the sample dataset and explore: class imbalances, conditional imbalance by sex, skewed features, distributions,
        interactions and correlations.
        """
    )

    # Sidebar controls: upload or load sample
    st.sidebar.header("Data Options")
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=['csv'])
    use_sample = st.sidebar.checkbox("Use sample dataset (if available)", value=False)

    df = None
    if uploaded_file is not None:
        try:
            df = read_csv_from_bytes(uploaded_file)
            st.sidebar.success("Loaded uploaded file")
        except Exception as e:
            st.sidebar.error(f"Failed to read uploaded file: {e}")
            return
    elif use_sample and SAMPLE_CSV_PATH.exists():
        try:
            df = read_csv_from_path(SAMPLE_CSV_PATH)
            st.sidebar.success(f"Loaded sample dataset: {SAMPLE_CSV_PATH.name}")
        except Exception as e:
            st.sidebar.error(f"Failed to load sample dataset: {e}")
            return
    else:
        st.info("Upload a CSV or enable 'Use sample dataset' in the sidebar to begin")
        return

    # Basic preprocessing & find important columns
    df = preprocess(df)
    target_col = find_target_column(df)

    if target_col is None:
        st.error("Target column not found. Please ensure a binary target column exists (0/1) or named 'has_copd_risk' or 'target'.")
        st.write("Columns detected:", list(df.columns))
        return

    # ensure binary target type
    try:
        df[target_col] = df[target_col].astype(int)
    except Exception:
        df[target_col] = pd.to_numeric(df[target_col], errors='coerce').fillna(0).astype(int)

    df, sex_col = standardize_sex_column(df)

    # Run Doctor Checks
    st.header('🩺 Doctor: Automated Health Checks')
    col1, col2, col3 = st.columns(3)

    gstats = compute_global_class_balance(df, target_col)
    col1.metric(label="Class 0 Count", value=f"{gstats['count_0']:,}", delta=None)
    col2.metric(label="Class 1 Count", value=f"{gstats['count_1']:,}", delta=None)
    col3.metric(label="Imbalance Ratio", value=f"{gstats['imbalance_ratio']:.2f}:1")

    st.markdown("---")

    # Conditional imbalance
    if sex_col is None:
        st.warning("No 'sex' or 'gender' column found—conditional imbalance by sex cannot be assessed.")
        conditional_stats = {}
    else:
        conditional_stats = compute_conditional_imbalance(df, target_col, sex_col)
        # Display sex-specific rates
        m_pct = conditional_stats.get('M_positive_rate')
        f_pct = conditional_stats.get('F_positive_rate')
        diff = conditional_stats.get('diff_absolute', 0.0)

        row1, row2, row3 = st.columns(3)
        row1.metric(label='Male positive rate (target==1)', value=f"{m_pct:.2%}" if not np.isnan(m_pct) else 'N/A', delta=None)
        row2.metric(label='Female positive rate (target==1)', value=f"{f_pct:.2%}" if not np.isnan(f_pct) else 'N/A', delta=None)
        row3.metric(label='Absolute Difference', value=f"{diff:.2%}")

        # Visual and warning if diff > 10%
        if not np.isnan(diff) and diff > 0.10:
            st.error("Conditional Imbalance Detected: Model may overfit on Gender. Difference > 10% in positive class rate between sexes.")

        # quick bar chart of positive rate by sex
        # prepare data for small bar chart
        chart_df = pd.DataFrame({
            'sex': ['M', 'F'],
            'positive_rate': [m_pct, f_pct],
            'count': [conditional_stats.get('M_count', 0), conditional_stats.get('F_count', 0)]
        })
        fig_cond = px.bar(chart_df, x='sex', y='positive_rate', text='positive_rate', title='Positive (target==1) Rate by Sex', labels={'positive_rate': 'Positive Rate'})
        st.plotly_chart(fig_cond, use_container_width=True)

    st.markdown('---')

    # Skew detection
    skewed = detect_skewed_columns(df, threshold=1.0)
    if skewed:
        st.warning(f"Detected {len(skewed)} skewed numeric columns (abs(skew) > 1.0): {skewed}")
    else:
        st.success("No heavily skewed numeric columns (abs(skew) > 1.0) detected")

    # Tabs
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric_cols = [c for c in df.columns if c not in numeric_cols]

    st.header('📊 Interactive Analysis')
    tabs = st.tabs(['Distributions', 'Interactions', 'Correlations'])

    # ---------------------------
    # Tab: Distributions
    # ---------------------------
    with tabs[0]:
        st.subheader('Distributions & Boxplots')
        col_a, col_b = st.columns([3, 1])
        with col_a:
            feature = st.selectbox('Select numerical feature', options=numeric_cols, index=0 if len(numeric_cols) > 0 else None)
        with col_b:
            nbins = st.slider('Bins', min_value=10, max_value=200, value=40)
            split_by_sex_checkbox = st.checkbox('Split by Sex (M vs F)', value=False)

        if feature is None:
            st.info("No numeric features found to visualize")
        else:
            if split_by_sex_checkbox and sex_col is not None:
                # create two columns side-by-side
                col_m, col_f = st.columns(2)
                for ax_col, sex_value, label in [(col_m, 'M', 'Male'), (col_f, 'F', 'Female')]:
                    subset = df[df[sex_col] == sex_value]
                    if subset.empty:
                        ax_col.warning(f"No {label} rows found")
                    else:
                        hist_fig = plot_histogram(subset, feature, target_col, nbins=nbins, title=f"{label}: Histogram ({feature})")
                        box_fig = plot_boxplot(subset, feature, target_col, title=f"{label}: Boxplot ({feature})")
                        ax_col.plotly_chart(hist_fig, use_container_width=True)
                        ax_col.plotly_chart(box_fig, use_container_width=True)
            else:
                hist_fig = plot_histogram(df, feature, target_col, nbins=nbins)
                box_fig = plot_boxplot(df, feature, target_col)
                st.plotly_chart(hist_fig, use_container_width=True)
                st.plotly_chart(box_fig, use_container_width=True)

    # ---------------------------
    # Tab: Interactions
    # ---------------------------
    with tabs[1]:
        st.subheader('Interactions: Scatter / 2D Boundary Exploration')
        if len(numeric_cols) < 2:
            st.info('At least two numeric features are required to explore interactions')
        else:
            col_x, col_y, col_opt = st.columns([3, 3, 2])
            with col_x:
                x_feature = st.selectbox('X-axis', options=numeric_cols, index=0)
            with col_y:
                y_feature = st.selectbox('Y-axis', options=numeric_cols, index=1 if len(numeric_cols) > 1 else 0)
            with col_opt:
                point_size = st.slider('Point size', min_value=4, max_value=20, value=8)
                add_trendline = st.checkbox('Add trendline (loess)', value=False)

            interaction_df = df[[x_feature, y_feature, target_col] + ([sex_col] if sex_col is not None else [])].dropna()

            fig_scatter = px.scatter(interaction_df, x=x_feature, y=y_feature, color=target_col, size_max=point_size,
                                     opacity=0.7, color_discrete_map={0: '#1f77b4', 1: '#ff7f0e'}, hover_data=interaction_df.columns)
            if add_trendline:
                fig_scatter = px.scatter(interaction_df, x=x_feature, y=y_feature, color=target_col, trendline='lowess', opacity=0.7,
                                         color_discrete_map={0: '#1f77b4', 1: '#ff7f0e'})
            fig_scatter.update_layout(title=f"{y_feature} vs {x_feature}")
            st.plotly_chart(fig_scatter, use_container_width=True)

            # Optional split-by-sex for scatter
            if sex_col is not None and st.checkbox('Split scatter by Sex (two plots)', value=False):
                c1, c2 = st.columns(2)
                for ax_col, sex_val, label in [(c1, 'M', 'Male'), (c2, 'F', 'Female')]:
                    subset = interaction_df[interaction_df[sex_col] == sex_val]
                    if subset.empty:
                        ax_col.warning(f"No {label} rows to show")
                    else:
                        ax_fig = px.scatter(subset, x=x_feature, y=y_feature, color=target_col, opacity=0.75,
                                            color_discrete_map={0: '#1f77b4', 1: '#ff7f0e'})
                        ax_fig.update_layout(title=f"{label}: {y_feature} vs {x_feature}")
                        ax_col.plotly_chart(ax_fig, use_container_width=True)

    # ---------------------------
    # Tab: Correlations
    # ---------------------------
    with tabs[2]:
        st.subheader('Correlations Heatmap')
        if len(numeric_cols) == 0:
            st.info('No numeric features found for correlations')
        else:
            # Option to select a subset
            k = st.slider('Top K numeric features by absolute correlation to target', min_value=3, max_value=min(40, len(numeric_cols)), value=min(10, len(numeric_cols)))
            # Compute correlations with target
            corr_with_target = df[numeric_cols].corr()[target_col].abs().sort_values(ascending=False)
            top_k = corr_with_target.head(k).index.tolist()
            fig_heat = plot_correlation_heatmap(df, top_k)
            st.plotly_chart(fig_heat, use_container_width=True)

            # Optionally show a table of correlation values
            if st.checkbox('Show correlation values table', value=False):
                st.dataframe(df[top_k + [target_col]].corr()[[target_col]].sort_values(by=target_col, ascending=False))

    # Footer / Final summary
    with st.expander('Summary & Notes', expanded=False):
        st.markdown('''
        **Notes:**
        - If Conditional Imbalance is detected (>10% difference between male and female positive rates), consider stratified sampling, separate models per sex, or adding sex as a feature with care.
        - Skewed features may benefit from log or Box-Cox transforms before modeling.
        - Use the 'Split by Sex' view to reveal hidden biases that may be masked when aggregating groups.
        ''')

if __name__ == '__main__':
    main()
