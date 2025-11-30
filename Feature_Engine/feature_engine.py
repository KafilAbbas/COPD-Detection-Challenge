"""
Feature Engineering Engine
==========================
A modular, reusable feature engineering system that supports:
- Raw feature inclusion with preprocessing
- Expression-based feature creation (operators: +, -, *, /, ^)
- Math functions (log, exp, sqrt)
- Safe division to avoid zero-division errors
- Per-feature preprocessing (standard, minmax, robust, log, sqrt)

Usage:
    from feature_engine import FeatureEngine
    
    engine = FeatureEngine(config_path="feature_config.json")
    df_processed, feature_names = engine.apply(df)
"""

import json
import re
from pathlib import Path
from typing import List, Tuple, Union, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler


class FeatureEngine:
    """Feature engineering engine for creating and preprocessing features from JSON config."""
    
    def __init__(self, config_path: Union[str, Path]):
        """
        Initialize the feature engine.
        
        Args:
            config_path: Path to JSON configuration file containing feature specs
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()
        # Check if config already has sorted_by_correlation flag
        self.sorted_by_correlation = self.config.get('sorted_by_correlation', False)
        
    def _load_config(self) -> dict:
        """Load feature configuration from JSON file."""
        if not self.config_path.exists():
            print(f"Feature config not found at {self.config_path}")
            return {"features": []}
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        
        return cfg if isinstance(cfg, dict) else {"features": []}
    
    def apply(self, df: pd.DataFrame, verbose: bool = True, target_column: Optional[str] = None, 
              sort_by_correlation: bool = False) -> Tuple[pd.DataFrame, List[str], dict]:
        """
        Apply feature engineering to DataFrame.
        
        Args:
            df: Input DataFrame
            verbose: Print feature creation messages
            target_column: Target column name for correlation sorting (optional)
            sort_by_correlation: If True, sort features by correlation with target and save config
            
        Returns:
            Tuple of (processed_dataframe, list_of_created_feature_names, column_to_expression_mapping)
        """
        features = self.config.get('features', [])
        if not features:
            if verbose:
                print(f"No features listed in {self.config_path}; skipping.")
            return df, [], {}
        
        df = df.copy()
        col_map = self._build_column_map(df)
        funcs = self._get_safe_functions()
        created_features = []
        column_to_expression = {}  # New mapping dictionary
        
        for feat_spec in features:
            # Parse feature spec (can be string or dict)
            orig_expr, preprocessing, custom_name = self._parse_feature_spec(feat_spec)
            
            if not orig_expr:
                continue
            
            expr = self._sanitize_expr(orig_expr)
            
            # Check if expression is a raw column name
            key_l = expr.strip().lower()
            if key_l in col_map:
                new_col = self._include_raw_feature(
                    df, col_map[key_l], orig_expr, custom_name, preprocessing, verbose
                )
                if new_col:
                    created_features.append(new_col)
                    column_to_expression[new_col] = orig_expr  # Add to mapping
                continue
            
            # Create engineered feature from expression
            new_col = self._create_engineered_feature(
                df, orig_expr, expr, col_map, funcs, custom_name, preprocessing, verbose
            )
            if new_col:
                created_features.append(new_col)
                column_to_expression[new_col] = orig_expr  # Add to mapping
        
        # Sort features by correlation if requested
        if sort_by_correlation and target_column and not self.sorted_by_correlation:
            self._sort_and_save_by_correlation(df, created_features, column_to_expression, target_column, verbose)
            self.sorted_by_correlation = True
        
        return df, created_features, column_to_expression
    
    def _build_column_map(self, df: pd.DataFrame) -> dict:
        """Build mapping of possible column name variants to actual column names."""
        col_map = {}
        for col in df.columns:
            # Add exact column name (case-insensitive)
            col_map[col.lower()] = col
            
            # Replace underscores with spaces
            human = col.replace('_', ' ')
            col_map[human.lower()] = col
            
            # Replace hyphens with underscores and spaces
            if '-' in col:
                col_map[col.replace('-', '_').lower()] = col
                col_map[col.replace('-', ' ').lower()] = col
            
            # Handle both underscores and hyphens replaced with spaces
            normalized = col.replace('_', ' ').replace('-', ' ')
            col_map[normalized.lower()] = col
            
        return col_map
    
    def _get_safe_functions(self) -> dict:
        """Get dictionary of safe functions for expression evaluation."""
        return {
            "log": np.log,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "abs": np.abs,
        }
    
    def _parse_feature_spec(self, feat_spec) -> Tuple[str, Optional[str], Optional[str]]:
        """Parse feature specification into expression, preprocessing, and custom name."""
        if isinstance(feat_spec, str):
            return feat_spec, None, None
        elif isinstance(feat_spec, dict):
            expr = feat_spec.get("expression", "")
            preprocessing = feat_spec.get("preprocessing", None)
            custom_name = feat_spec.get("name", None)
            return expr, preprocessing, custom_name
        return "", None, None
    
    def _sanitize_expr(self, expr: str) -> str:
        """Sanitize feature expression: replace '^' with '**' and normalize spaces."""
        expr = expr.replace("^", "**")
        expr = " ".join(expr.split())
        return expr
    
    def _make_feature_name(self, expr: str) -> str:
        """Create a safe feature column name from expression."""
        name = expr
        for ch in "()+-*/^":
            name = name.replace(ch, " ")
        name = name.replace("**", "_")
        name = "_".join(name.split())
        name = ''.join(c for c in name if (c.isalnum() or c == '_'))
        name = name.strip('_').lower()
        if not name:
            name = "feat_unnamed"
        return name
    
    def _replace_insensitive(self, text: str, old: str, new: str) -> str:
        """Replace occurrences of old in text case-insensitively."""
        pattern = re.compile(re.escape(old), flags=re.IGNORECASE)
        return pattern.sub(new, text)
    
    def _include_raw_feature(
        self, 
        df: pd.DataFrame, 
        src_col: str, 
        orig_expr: str, 
        custom_name: Optional[str],
        preprocessing: Optional[str],
        verbose: bool
    ) -> Optional[str]:
        """Include a raw column as a feature with optional preprocessing."""
        new_col = custom_name if custom_name else self._make_feature_name(orig_expr)
        new_col = self._ensure_unique_name(df, new_col)
        
        df[new_col] = df[src_col]
        
        # Apply preprocessing if specified
        if preprocessing:
            df[new_col] = self._apply_preprocessing(df[new_col], preprocessing)
            if verbose:
                print(f"Included raw feature '{new_col}' from column: {src_col} (preprocessing: {preprocessing})")
        else:
            if verbose:
                print(f"Included raw feature '{new_col}' from column: {src_col}")
        
        return new_col
    
    def _create_engineered_feature(
        self,
        df: pd.DataFrame,
        orig_expr: str,
        expr: str,
        col_map: dict,
        funcs: dict,
        custom_name: Optional[str],
        preprocessing: Optional[str],
        verbose: bool
    ) -> Optional[str]:
        """Create an engineered feature from an expression."""
        # Replace human-friendly column names with underscored column names
        # Sort keys by length (longest first) to avoid partial replacements
        keys_sorted = sorted(col_map.keys(), key=lambda x: -len(x))
        transformed = expr
        for key in keys_sorted:
            actual_col = col_map[key]
            # If the column name contains a hyphen, wrap it in backticks for pandas eval
            if '-' in actual_col:
                replacement = f'`{actual_col}`'
            else:
                replacement = actual_col
            transformed = self._replace_insensitive(transformed, key, replacement)
        
        # Build a safe new column name
        new_col = custom_name if custom_name else self._make_feature_name(orig_expr)
        new_col = self._ensure_unique_name(df, new_col)
        
        # Expand safe_div(...) calls into explicit division expressions
        transformed_expanded = self._expand_safe_div(transformed)
        
        # Evaluate expression using DataFrame.eval with a safe local namespace
        try:
            df[new_col] = df.eval(transformed_expanded, engine='python', local_dict=funcs)
            
            # Apply preprocessing if specified
            if preprocessing:
                df[new_col] = self._apply_preprocessing(df[new_col], preprocessing)
                if verbose:
                    print(f"Created feature '{new_col}' from expression: {orig_expr} -> {transformed_expanded} (preprocessing: {preprocessing})")
            else:
                if verbose:
                    print(f"Created feature '{new_col}' from expression: {orig_expr} -> {transformed_expanded}")
            
            return new_col
        except Exception as e:
            if verbose:
                print(f"Failed to create feature from '{orig_expr}' (transformed: '{transformed_expanded}'): {e}")
            return None
    
    def _expand_safe_div(self, expr: str) -> str:
        """Expand safe_div(a, b) calls into explicit safe division expressions.
        Handles nested parentheses and complex expressions."""
        
        def find_matching_paren(s, start):
            """Find the matching closing parenthesis for an opening parenthesis."""
            count = 1
            i = start
            while i < len(s) and count > 0:
                if s[i] == '(':
                    count += 1
                elif s[i] == ')':
                    count -= 1
                i += 1
            return i - 1 if count == 0 else -1
        
        result = expr
        while 'safe_div(' in result:
            # Find the safe_div call
            pos = result.find('safe_div(')
            if pos == -1:
                break
            
            # Find the opening parenthesis
            open_paren = pos + len('safe_div')
            
            # Find the matching closing parenthesis
            close_paren = find_matching_paren(result, open_paren + 1)
            if close_paren == -1:
                break  # Malformed expression
            
            # Extract the content between parentheses
            content = result[open_paren + 1:close_paren]
            
            # Split by comma, but only at the top level (not inside nested parentheses)
            parts = []
            current = []
            paren_depth = 0
            for char in content:
                if char == '(' :
                    paren_depth += 1
                    current.append(char)
                elif char == ')':
                    paren_depth -= 1
                    current.append(char)
                elif char == ',' and paren_depth == 0:
                    parts.append(''.join(current).strip())
                    current = []
                else:
                    current.append(char)
            if current:
                parts.append(''.join(current).strip())
            
            if len(parts) != 2:
                break  # Malformed safe_div call
            
            a, b = parts[0], parts[1]
            # Create the safe division expression
            safe_expr = f"(({a}) / (({b}) + (({b})==0)*1e-8))"
            
            # Replace this safe_div call with the expanded expression
            result = result[:pos] + safe_expr + result[close_paren + 1:]
        
        return result
    
    def _ensure_unique_name(self, df: pd.DataFrame, name: str) -> str:
        """Ensure column name is unique in DataFrame."""
        base_name = name
        i = 1
        while name in df.columns:
            name = f"{base_name}_{i}"
            i += 1
        return name
    
    def _sort_and_save_by_correlation(self, df: pd.DataFrame, created_features: List[str], 
                                       column_to_expression: dict, target_column: str, verbose: bool):
        """Sort features by correlation with target and save updated config."""
        if target_column not in df.columns:
            if verbose:
                print(f"Target column '{target_column}' not found. Skipping correlation sorting.")
            return
        
        # Compute correlations
        correlations = {}
        for feat in created_features:
            if feat in df.columns and pd.api.types.is_numeric_dtype(df[feat]):
                try:
                    corr = abs(df[feat].corr(df[target_column]))
                    if not np.isnan(corr):
                        correlations[feat] = corr
                except Exception:
                    pass
        
        if not correlations:
            if verbose:
                print("No valid correlations computed. Skipping sorting.")
            return
        
        # Sort features by correlation (descending)
        sorted_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
        
        # Create new feature list with reassigned IDs
        new_features = []
        for idx, (feat_name, corr_value) in enumerate(sorted_features, start=1):
            expression = column_to_expression.get(feat_name, feat_name)
            
            # Find original preprocessing setting
            preprocessing = None
            for feat_spec in self.config.get('features', []):
                if isinstance(feat_spec, dict):
                    orig_expr = feat_spec.get('expression', '')
                    if orig_expr == expression:
                        preprocessing = feat_spec.get('preprocessing', 'minmax')
                        break
            
            if preprocessing is None:
                preprocessing = 'minmax'  # Default
            
            new_features.append({
                "id": idx,
                "expression": expression,
                "preprocessing": preprocessing,
                "correlation": round(corr_value, 6)
            })
        
        # Update config and save
        self.config['features'] = new_features
        self.config['feature_count'] = len(new_features)
        # self.config['sorted_by_correlation'] = True
        self.config['sorted_by_correlation'] = False
        
        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=2)
            if verbose:
                print(f"\n✓ Sorted {len(new_features)} features by correlation and saved to {self.config_path}")
                print(f"  Top 5 features:")
                for feat in new_features[:5]:
                    print(f"    ID {feat['id']}: {feat['expression'][:60]}... (corr: {feat['correlation']:.4f})")
        except Exception as e:
            if verbose:
                print(f"Warning: Could not save sorted config: {e}")
    
    def _apply_preprocessing(self, series: pd.Series, method: str) -> pd.Series:
        """Apply preprocessing transformation to a pandas Series."""
        if method is None or method.lower() == "none":
            return series
        
        series = series.copy()
        values = series.values.reshape(-1, 1)
        
        if method.lower() == "standard":
            scaler = StandardScaler()
            transformed = scaler.fit_transform(values).flatten()
            return pd.Series(transformed, index=series.index)
        elif method.lower() == "minmax":
            scaler = MinMaxScaler()
            transformed = scaler.fit_transform(values).flatten()
            return pd.Series(transformed, index=series.index)
        elif method.lower() == "robust":
            scaler = RobustScaler()
            transformed = scaler.fit_transform(values).flatten()
            return pd.Series(transformed, index=series.index)
        elif method.lower() == "log":
            # log(x+1) to handle zeros
            return np.log1p(series)
        elif method.lower() == "sqrt":
            # sqrt of absolute value to handle negatives
            return np.sqrt(np.abs(series))
        else:
            print(f"Unknown preprocessing method: {method}. Skipping.")
            return series


# Convenience function for quick usage
def apply_feature_config(df: pd.DataFrame, config_path: Union[str, Path], verbose: bool = True,
                        target_column: Optional[str] = None, sort_by_correlation: bool = False) -> Tuple[pd.DataFrame, List[str], dict]:
    """
    Convenience function to apply feature engineering from config file.
    
    Args:
        df: Input DataFrame
        config_path: Path to feature config JSON file
        verbose: Print feature creation messages
        target_column: Target column name for correlation sorting (optional)
        sort_by_correlation: If True, sort features by correlation with target and save config
        
    Returns:
        Tuple of (processed_dataframe, list_of_created_feature_names, column_to_expression_mapping)
    """
    engine = FeatureEngine(config_path)
    return engine.apply(df, verbose=verbose, target_column=target_column, sort_by_correlation=sort_by_correlation)
