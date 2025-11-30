# %%
import warnings
warnings.filterwarnings('ignore')


# %%


# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
# for encoding
from sklearn.preprocessing import LabelEncoder
# for visualization
import itertools
import math
#for plotting
from plotly import express as px
from plotly import graph_objects as go
from plotly.subplots import make_subplots
# for modeling
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import xgboost as xgb
from sklearn.metrics import confusion_matrix
#for overfitting
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold
#for roc
from sklearn.metrics import roc_curve, auc
import os

# %%
#to display the whole columns
pd.set_option('display.max_columns', None)
#to set the width
pd.set_option('display.width', 1000)

# %%
# Load data
df = pd.read_csv('./chronic-obstructive-pulmonary-disease-copd-risk/train.csv')
df

# %%
df.info()

# %%
df.isnull().sum()

# %%
df.duplicated().any()

# %%
# the patient_id is unique
df['patient_id'].unique().any()

# %%
def get_value_counts(data):
    value_counts_dict = {}
    for column in data.columns:
        value_counts_dict[column] = data[column].value_counts()
    return value_counts_dict

# %%
value_counts_dict = get_value_counts(df)
value_counts_dict

# %%
df.describe()

# %%
df = df[df['height_cm']>=140]

# i want to drop the values 30 from height before going to the BMi
df = df[df['weight_kg']>=35]

# %%
def calculate_bmi(weight_kg, height_cm):
    height_m = height_cm / 100  # converting height from cm to meters
    if weight_kg <= 0 or height_m <= 0:
        return "Invalid input"
    else:
        bmi = weight_kg / (height_m ** 2)
        return bmi

# Applying the BMI calculation function to each row and storing the result in a new column 'BMI'
df['BMI'] = df.apply(lambda row: calculate_bmi(row['weight_kg'], row['height_cm']), axis=1)

# %%
df['average_eyesight'] = df[['vision_left', 'vision_right']].mean(axis=1)
df['average_hearing'] = df[['hearing_left', 'hearing_right']].mean(axis=1)

# %%
df.drop(columns=['height_cm' , 'oral_health_status' , 'vision_left', 'vision_right' , 'hearing_left','hearing_right'], inplace=True)

# %%
# List the columns you want to keep at the beginning 
first_columns = ['patient_id','sex', 'age_group' , 'BMI', 'weight_kg' , 'waist_circumference_cm' , 'average_eyesight' , 'average_hearing']

# Get the list of remaining columns excluding the ones in first_columns
remaining_columns = [col for col in df.columns if col not in first_columns]

# Reorder columns by concatenating the first columns and the remaining columns
df = pd.concat([df[first_columns], df[remaining_columns]], axis=1)

df

# %%
lbe = LabelEncoder()
lbe.fit_transform(df["sex"])
df["sex"] = lbe.fit_transform(df["sex"])

# %%
lbe = LabelEncoder()
lbe.fit_transform(df["tartar_presence"])
df["tartar_presence"] = lbe.fit_transform(df["tartar_presence"])

# %%
df

# %%
df.info()

# %%
# Box plot
sns.boxplot(x='has_copd_risk', y='age_group', data=df)
plt.xlabel('has_copd_risk')
plt.ylabel('age_group')
plt.title('Box Plot between has_copd_risk and age_group')
plt.show()

# %%
# distibution plot
sns.displot(data=df, x='age_group', hue='has_copd_risk', kind='kde', fill=True)
plt.xlabel('age_group Column')
plt.ylabel('Density')
plt.title('Kernel Density Plot of age_group by has_copd_risk')
plt.show()

# %%
# Stacked Bar Plot
sns.countplot(x='sex', hue='has_copd_risk', data=df , palette='pastel')
plt.xlabel('sex')
plt.ylabel('has_copd_risk')
plt.title('Stacked Bar Plot of sex by has_copd_risk')
plt.show()

# %%
# Box plot for BMI
sns.boxplot(x='has_copd_risk', y='BMI', data=df)
plt.xlabel('has_copd_risk')
plt.ylabel('BMI')
plt.title('Box Plot between has_copd_risk and BMI')
plt.show()

# %%
# Box plot for weight
sns.boxplot(x='has_copd_risk', y='weight_kg', data=df)
plt.xlabel('has_copd_risk')
plt.ylabel('weight_kg')
plt.title('Box Plot between has_copd_risk and weight_kg')
plt.show()

# %%
sns.boxplot(x='has_copd_risk', y='waist_circumference_cm', data=df)
plt.xlabel('has_copd_risk')
plt.ylabel('waist_circumference_cm')
plt.title('Box Plot between has_copd_risk and waist_circumference_cm')
plt.show()

# %%
# distibution plot for BMI
sns.displot(data=df, x='BMI', hue='has_copd_risk', kind='kde', fill=True)
plt.xlabel('BMI')
plt.ylabel('Density')
plt.title('Kernel Density Plot of BMI by has_copd_risk')
plt.show()

# %%
# distibution plot for weight
sns.displot(data=df, x='weight_kg', hue='has_copd_risk', kind='kde', fill=True)
plt.xlabel('weight_kg')
plt.ylabel('Density')
plt.title('Kernel Density Plot of weight_kg by has_copd_risk')
plt.show()

# %%
# distibution plot for weight
sns.displot(data=df, x='waist_circumference_cm', hue='has_copd_risk', kind='kde', fill=True)
plt.xlabel('waist_circumference_cm')
plt.ylabel('Density')
plt.title('Kernel Density Plot of waist_circumference_cm by has_copd_risk')
plt.show()

# %%
#stripplot for weight
sns.stripplot(x="weight_kg", y="has_copd_risk", data=df) 

# %%
#Point plot : A point plot can be used to show the central tendency and spread of the numeric column for each category
#in the binary column. It is useful when you have multiple data points for each category.
sns.pointplot(x='has_copd_risk', y='triglycerides', data=df)
plt.xlabel('has_copd_risk')
plt.ylabel('triglycerides')
plt.show()

# %%
def plot_smoking_by_column(df):
    # Get the list of columns (excluding 'smoking' and ID)
    columns_to_plot = df.columns[(df.columns != 'has_copd_risk') & (df.columns != 'patient_id')]
    
    # Set the number of rows and columns for subplots
    num_rows = len(columns_to_plot) // 2
    num_cols = 2
    
    # Create subplots|
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(18, 4*num_rows))
    
    # Flatten the axes if there is more than one row
    axes = axes.flatten()
    
    height_differences = {}  # Dictionary to store height differences
    
    # Iterate through columns and create bar plots
    for i, column in enumerate(columns_to_plot):
        ax = axes[i]
        sns.barplot(x='has_copd_risk', y=column, data=df, ax=ax)
        ax.set_xlabel('has_copd_risk', fontsize=14)
        ax.set_ylabel(column , fontsize=14)
        ax.set_title(f'Smoking vs {column}' , fontsize=20)
        
        # Set tick label font size for both x and y axes
        ax.tick_params(axis='both', labelsize=18)
        
        # Calculate the difference in heights between bars corresponding to 'smoking=1' and 'smoking=0'
        height_smoking_1 = df[df['has_copd_risk'] == 1][column].mean()
        height_smoking_0 = df[df['has_copd_risk'] == 0][column].mean()
        difference_range = abs(height_smoking_1 - height_smoking_0)
        height_differences[column] = difference_range  # Store the difference in the dictionary
    
        # Annotate the maximum height on each bar
        for bar in ax.patches:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}', 
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 6),  # 6 points vertical offset
                        textcoords="offset points", ha='center', fontsize=18)  # Adjust fontsize here


    # Remove any empty subplots
    for j in range(len(columns_to_plot), len(axes)):
        fig.delaxes(axes[j])
    
    # Adjust layout and display the plots
    plt.tight_layout()
    plt.show()

    # Print the difference in heights after plotting
    print("Difference in heights between 'has_copd_risk=1' and 'has_copd_risk=0' for each column:")
    for column, difference in height_differences.items():
        print(f"{column}: {difference:.2f}")

# Call the function with your DataFrame
plot_smoking_by_column(df)

# %%
def scatter_plot_columns(df):
    # Exclude 'gender' and 'smoking' columns from numeric columns
    numeric_columns = [col for col in df.columns if col not in ['sex', 'has_copd_risk' ,'patient_id']]
    num_cols = len(numeric_columns)
    
    # Calculate the number of rows and columns for subplots
    num_rows = int(math.ceil(num_cols / 2))  # 2 scatter plots per row
    
    # Generate scatter plots for all unique pairs of numeric columns
    fig, axes = plt.subplots(nrows=num_rows, ncols=2, figsize=(12, num_rows * 5))
    
    for i, ax_row in enumerate(axes):
        for j, ax in enumerate(ax_row):
            if i * 2 + j < num_cols:
                pair = itertools.islice(itertools.combinations(numeric_columns, 2), i * 2 + j, i * 2 + j + 1).__next__()
                sns.scatterplot(x=pair[0], y=pair[1], data=df, ax=ax)
                ax.set_xlabel(pair[0])
                ax.set_ylabel(pair[1])
                ax.set_title(f'Scatter Plot: {pair[0]} vs {pair[1]}')
            else:
                ax.axis('off')  # Turn off extra empty subplots
    
    # Adjust layout
    plt.tight_layout()
    
    # Show the plot
    plt.show()

# %%
scatter_plot_columns(df)

# %%
import math
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def box_plot(columns):
    # 1. Define grid settings
    cols_per_row = 4
    # Calculate how many rows we need (ceiling division)
    num_rows = math.ceil(len(columns) / cols_per_row)
    # Ensure the grid isn't wider than the number of columns if we have less than 4
    actual_cols = min(len(columns), cols_per_row)

    # 2. Create subplots with the calculated dimensions
    fig = make_subplots(rows=num_rows, cols=actual_cols)

    # 3. Iterate over columns
    for i, col in enumerate(columns):
        
        # Calculate the position for this specific plot (1-based index)
        row_pos = (i // cols_per_row) + 1
        col_pos = (i % cols_per_row) + 1

        # Create Box trace (assuming df is your global DataFrame)
        box_trace = go.Box(y=df[col], name=col)

        # Add Box trace to the specific grid position
        fig.add_trace(box_trace, row=row_pos, col=col_pos)

        # Update axis labels
        fig.update_xaxes(title_text=col, row=row_pos, col=col_pos)

    # 4. Update layout
    # Dynamically set height: 400px per row gives enough space
    fig.update_layout(
        title='Box Plots', 
        height=400 * num_rows, 
        width=250 * actual_cols
    )
    fig.update_yaxes(title_text='Values')
    
    fig.show()

# %%
box_plot(df.columns)

# %%
def drop_outliers(df, column_name=None, lower_bound=None, upper_bound=None):
    if column_name is None:
        raise ValueError("Please provide a column_name.")
    
    if lower_bound is not None and upper_bound is not None:
        mask = (df[column_name] >= lower_bound) & (df[column_name] <= upper_bound)
    elif lower_bound is not None:
        mask = (df[column_name] >= lower_bound)
    elif upper_bound is not None:
        mask = (df[column_name] <= upper_bound)
    else:
        raise ValueError("At least one of lower_bound or upper_bound must be provided.")
    
    df_filtered = df[mask]
    return df_filtered

# %%
# for systolic values according to the domain is 80 to 220
df= drop_outliers(df, column_name="bp_systolic", lower_bound=80, upper_bound=220)

# for diastolic values according to the domain is 45 to 120
df= drop_outliers(df, column_name="bp_diastolic", lower_bound=45, upper_bound=120)

# for fasting blood sugar values according to the domain is 350 as max
df= drop_outliers(df, column_name="fasting_glucose", upper_bound=350)

# for Cholesterol values according to the domain is 400 as max
df= drop_outliers(df, column_name="total_cholesterol", upper_bound=400)

# for triglyceride values according to the domain is 432
df= drop_outliers(df, column_name="triglycerides", upper_bound=432)

# for HDL values according to the domain is 200
df= drop_outliers(df, column_name="hdl_cholesterol", upper_bound=200)

# for LDL values according to the domain is 500
df= drop_outliers(df, column_name="ldl_cholesterol", upper_bound=500)

# for hemoglobin values according to the domain is 6
df= drop_outliers(df, column_name="hemoglobin_level", lower_bound=6)

# for serum creatinine values according to the domain is 8
df= drop_outliers(df, column_name="serum_creatinine", upper_bound=8)

# for AST values according to the domain is 600
df= drop_outliers(df, column_name="ast_enzyme_level", upper_bound=600)
               
# for ALT values according to the domain is 1000
df= drop_outliers(df, column_name="alt_enzyme_level", upper_bound=1000)

# %%
df.shape

# %%
df.duplicated().any()

# %%
# Compute the correlation matrix
correlation_matrix = df.corr()

# Visualize the correlation matrix using a heatmap
plt.figure(figsize=(16, 14))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.show()

# %%
data = df.copy()

# %%
# X contains the features (all columns except the smoking and ID column)
X = data.drop(columns=['has_copd_risk' , 'patient_id'])

# y contains the target cloumn 
y = data['has_copd_risk']

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# %%
rf_classifier = RandomForestClassifier(random_state=42)

# Train the model
rf_classifier.fit(X_train, y_train)

# Predict on the test data
y_pred = rf_classifier.predict(X_test)

# Calculate accuracy, precision, recall, and F1 score
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Generate classification report
class_report = classification_report(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("Confusion Matrix:")
print(cm)
print("Classification Report:")
print(class_report)

# %%
# Make predictions on the training set
train_predictions = rf_classifier.predict(X_train)

# Make predictions on the test set
test_predictions = rf_classifier.predict(X_test)

# Calculate the F1 score for the training set
train_f1_score = f1_score(y_train, train_predictions)

# Calculate the F1 score for the test set
test_f1_score = f1_score(y_test, test_predictions)

print("Training F1 Score:", train_f1_score)
print("Test F1 Score:", test_f1_score)

# Check for overfitting
if train_f1_score > test_f1_score:
    print("The model might be overfitting the training data.")
else:
    print("The model is performing similarly on the training and test data.")

# %%
# Plotting the confusion matrix using seaborn
plt.figure(figsize=(4, 4))  # Set the figure size as needed
sns.set(font_scale=1.2)  # Adjust the font scale for better visualization
sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', 
            xticklabels=['Predicted 0', 'Predicted 1'], 
            yticklabels=['Actual 0', 'Actual 1'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# %%
def plot_roc_curve(y_test, y_predict, title='ROC Curve'):
    fpr, tpr, thresholds = roc_curve(y_test, y_predict)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = {:.2f})'.format(roc_auc))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.show()

# %%
plot_roc_curve(y_test, y_pred, title='ROC Curve for Test Data')

# %%
# Perform cross-validation
scores = cross_val_score(rf_classifier, X, y, cv=5, scoring='f1')
print("Cross-Validation F1 Scores:", scores)

# %%
df

# %%
test_dataset = pd.read_csv('./chronic-obstructive-pulmonary-disease-copd-risk/test.csv')
test_dataset['average_eyesight'] = test_dataset[['vision_left', 'vision_right']].mean(axis=1)
test_dataset['average_hearing'] = test_dataset[['hearing_left', 'hearing_right']].mean(axis=1)
test_dataset['BMI'] = test_dataset.apply(lambda row: calculate_bmi(row['weight_kg'], row['height_cm']), axis=1)
test_dataset.drop(columns=['height_cm' , 'oral_health_status' , 'vision_left', 'vision_right' , 'hearing_left','hearing_right'], inplace=True)
# first_columns = ['patient_id','sex', 'age_group' , 'BMI', 'weight_kg' , 'waist_circumference_cm' , 'average_eyesight' , 'average_hearing']

# # Get the list of remaining columns excluding the ones in first_columns
# remaining_columns = [col for col in df.columns if col not in first_columns]

# # Reorder columns by concatenating the first columns and the remaining columns
# test_dataset = pd.concat([test_dataset[first_columns], test_dataset[remaining_columns]], axis=1)

test_dataset

# %%
test_dataset

# %%
# Save patient ids for submission
patient_ids = test_dataset['patient_id'].copy()

# 1) Drop patient_id before prediction
X_test = test_dataset.drop(columns=['patient_id'], errors='ignore')

# 2) (Optional) Print diagnostics to know what's different
train_cols = list(X.columns)
test_cols  = list(X_test.columns)
print("train_cols length:", len(train_cols))
print("test_cols length:", len(test_cols))
missing_cols = [c for c in train_cols if c not in test_cols]
extra_cols   = [c for c in test_cols if c not in train_cols]
print("missing_cols:", missing_cols)
print("extra_cols:", extra_cols)

# 3) Add any missing columns with appropriate default values (median or mode)
for col in missing_cols:
    if X[col].dtype.kind in 'biufc':  # numeric -> fill median
        X_test[col] = X[col].median()
    else:  # categorical -> fill mode
        try:
            X_test[col] = X[col].mode()[0]
        except Exception:
            X_test[col] = 0

# 4) Drop any extra columns (like 'patient_id' or other metadata)
if len(extra_cols) > 0:
    X_test.drop(columns=extra_cols, inplace=True)

# 5) Make sure categorical encodings match the training mapping
#    If you used LabelEncoder in the notebook earlier, re-fit on training df and then transform test.
#    Example for 'sex' and 'tartar_presence' columns:
from sklearn.preprocessing import LabelEncoder
if 'sex' in X.columns and 'sex' in X_test.columns:
    sex_encoder = LabelEncoder()
    sex_encoder.fit(df['sex'])  # df is the training DataFrame you have earlier in the notebook
    X_test['sex'] = X_test['sex'].fillna(df['sex'].mode()[0])
    X_test['sex'] = sex_encoder.transform(X_test['sex'])

if 'tartar_presence' in X.columns and 'tartar_presence' in X_test.columns:
    tartar_encoder = LabelEncoder()
    tartar_encoder.fit(df['tartar_presence'])
    X_test['tartar_presence'] = X_test['tartar_presence'].fillna(df['tartar_presence'].mode()[0])
    X_test['tartar_presence'] = tartar_encoder.transform(X_test['tartar_presence'])

# 6) Match column order to the training X
X_test = X_test[train_cols]

# 7) Align dtypes if needed (helps avoid dtype mismatch)
for c in train_cols:
    try:
        X_test[c] = X_test[c].astype(X[c].dtype)
    except Exception:
        pass

# 8) Now predict
test_predictions = rf_classifier.predict(X_test)

# 9) Build submission
submission = pd.DataFrame({'patient_id': patient_ids, 'has_copd_risk': test_predictions})
submission.to_csv('./outputs/submission.csv', index=False)
print("Saved submission to ./outputs/submission.csv")

# %%

first_columns = ['patient_id','sex', 'age_group' , 'BMI', 'weight_kg' , 'waist_circumference_cm' , 'average_eyesight' , 'average_hearing']

# # Get the list of remaining columns excluding the ones in first_columns
remaining_columns = [col for col in test_dataset.columns if col not in first_columns]

# # Reorder columns by concatenating the first columns and the remaining columns
test_dataset = pd.concat([test_dataset[first_columns], test_dataset[remaining_columns]], axis=1)

patient_ids = test_dataset['patient_id'].copy()

lbe = LabelEncoder()
lbe.fit_transform(test_dataset["tartar_presence"])
test_dataset["tartar_presence"] = lbe.fit_transform(test_dataset["tartar_presence"])
lbe = LabelEncoder()

lbe.fit_transform(test_dataset["sex"])
test_dataset["sex"] = lbe.fit_transform(test_dataset["sex"])
# 1) Drop patient_id before prediction
X_test = test_dataset.drop(columns=['patient_id'], errors='ignore')
X_test
test_dataset

test_predictions = rf_classifier.predict(X_test)
test_predictions
submission = pd.DataFrame({'patient_id': patient_ids, 'has_copd_risk': test_predictions})
submission.to_csv('./outputs/submission.csv', index=False)
print("Saved submission to ./outputs/submission.csv")

# %%



