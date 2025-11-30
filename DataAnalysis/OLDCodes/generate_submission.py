import pandas as pd
from sklearn.preprocessing import LabelEncoder

# This module expects that the training DataFrame 'df' and trained model 'rf_classifier' are persisted
# as pickled files (train_df.pkl and rf_classifier.pkl) in the working directory OR will try to load.

import os
import pickle

TRAIN_DF_PATH = os.path.join('..', 'train_df.pkl')
MODEL_PATH = os.path.join('..', 'rf_classifier.pkl')

# If pickled training df or model are not available, this script assumes the DataAnalysis.ipynb is run
# in the same session and 'df' and 'rf_classifier' exist in memory.


def load_resources():
    # Try to load pickles if present
    loaded = {}
    if os.path.exists(TRAIN_DF_PATH):
        try:
            with open(TRAIN_DF_PATH, 'rb') as f:
                loaded['df'] = pickle.load(f)
        except Exception:
            loaded['df'] = None
    else:
        loaded['df'] = None

    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                loaded['rf_classifier'] = pickle.load(f)
        except Exception:
            loaded['rf_classifier'] = None
    else:
        loaded['rf_classifier'] = None

    return loaded


def generate_submission(test_csv_path, df=None, rf_classifier=None, output_path='./outputs/submission_from_script.csv'):
    test_df = pd.read_csv(test_csv_path)
    patient_ids = test_df['patient_id']

    # Feature engineering
    def calculate_bmi_local(weight_kg, height_cm):
        try:
            height_m = height_cm / 100
            if weight_kg <= 0 or height_m <= 0:
                return 0
            return weight_kg / (height_m ** 2)
        except Exception:
            return 0

    if 'BMI' not in test_df.columns:
        test_df['BMI'] = test_df.apply(lambda row: calculate_bmi_local(row['weight_kg'], row['height_cm']), axis=1)
    if 'average_eyesight' not in test_df.columns:
        test_df['average_eyesight'] = test_df[['vision_left', 'vision_right']].mean(axis=1)
    if 'average_hearing' not in test_df.columns:
        test_df['average_hearing'] = test_df[['hearing_left', 'hearing_right']].mean(axis=1)

    cols_to_drop = ['height_cm' , 'oral_health_status' , 'vision_left', 'vision_right' , 'hearing_left','hearing_right']
    for col in cols_to_drop:
        if col in test_df.columns:
            test_df.drop(columns=[col], inplace=True)

    # For label encoding we need a df to fit encoders; the script uses the passed 'df' (training data)
    if df is not None:
        # Sex encoder
        if 'sex' in test_df.columns and 'sex' in df.columns:
            sex_encoder = LabelEncoder()
            sex_encoder.fit(df['sex'])
            test_df['sex'] = test_df['sex'].fillna(df['sex'].mode()[0])
            test_df['sex'] = sex_encoder.transform(test_df['sex'])

        # Tartar presence encoding
        if 'tartar_presence' in test_df.columns and 'tartar_presence' in df.columns:
            tartar_encoder = LabelEncoder()
            tartar_encoder.fit(df['tartar_presence'])
            test_df['tartar_presence'] = test_df['tartar_presence'].fillna(df['tartar_presence'].mode()[0])
            test_df['tartar_presence'] = tartar_encoder.transform(test_df['tartar_presence'])

    # Prepare features: remove patient_id
    X_test_input = test_df.drop(columns=['patient_id'], errors='ignore')

    # If df is provided, make sure all columns present as in training X
    if df is not None:
        X = df.drop(columns=['has_copd_risk', 'patient_id'])
        for col in X.columns:
            if col not in X_test_input.columns:
                if X[col].dtype.kind in 'biufc':
                    X_test_input[col] = X[col].median()
                else:
                    try:
                        X_test_input[col] = X[col].mode()[0]
                    except Exception:
                        X_test_input[col] = 0
        X_test_input = X_test_input[X.columns]

        for col in X.columns:
            if X_test_input[col].isnull().any():
                if X[col].dtype.kind in 'biufc':
                    X_test_input[col].fillna(X[col].median(), inplace=True)
                else:
                    X_test_input[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 0, inplace=True)

    # Predict
    if rf_classifier is None:
        raise ValueError('rf_classifier is None; please provide trained classifier or create rf_classifier.pkl')

    preds = rf_classifier.predict(X_test_input)
    submission = pd.DataFrame({'patient_id': patient_ids, 'has_copd_risk': preds})
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    submission.to_csv(output_path, index=False)
    print(f"Saved submission to {output_path}")


if __name__ == '__main__':
    loaded = load_resources()
    df_local = loaded.get('df')
    rf_local = loaded.get('rf_classifier')
    generate_submission('./chronic-obstructive-pulmonary-disease-copd-risk/test.csv', df=df_local, rf_classifier=rf_local)
