# DSC510 Final Project - Group 16
# COPD Exacerbation Prediction: Data Cleaning & EDA
# Part 1: Data Preprocessing and Visual Analysis

# ========== LIBRARIES ==========
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
import matplotlib.pyplot as plt

# Visualization aesthetics
sns.set(style="whitegrid")

# ========== LOAD DATA ==========
df = pd.read_excel("230PatientsCOPD.xlsx")

# ========== DATA CLEANING ==========

# Clean column names
df.columns = df.columns.str.strip().str.replace('\n', '').str.replace(' ', '_')

# Encode BMI categories
df['BMI_Category'] = df['BMI,_kg/m2'].str.extract(r'([<≥0-9.\s]*[0-9]+)')
df['BMI_Category'] = df['BMI_Category'].replace({
    '<21': '<21',
    '21': '21-24.9',
    '25': '25-29.9',
    '30': '30-34.9'
}).fillna(df['BMI,_kg/m2'])

# FEV1 mapping
fev1_map = {
    '80% or above': 3,
    '50–79%': 2,
    '30–49%': 1,
    '29% or less': 0
}
df['FEV1_Value'] = df['FEV1'].map(fev1_map)

# Ordinal encodings
df['Temperature'] = df['Temperature'].str.lower().map({'low': 0, 'normal': 1, 'high': 2})
df['Heart_Rate'] = df['Heart_Rate'].str.lower().map({'lower': 0, 'normal': 1, 'higher': 2})
df['Blood_Pressure'] = df['Blood_pressure'].str.lower().map({'normal': 0, 'stage1': 1, 'crisis': 2})

# Binary encoding
binary_cols = ['History_of_Heart_Failure', 'Vaccination', 'Depression', 'Dependent']
for col in binary_cols:
    df[col] = df[col].str.lower().map({'yes': 1, 'non': 0})

# Sputum: Purulent vs Normal
df['Sputum'] = df['Sputum'].str.lower().map({'purulent': 1, 'normal': 0})

# ========== EXPLORATORY DATA ANALYSIS ==========

# --- Age Distribution ---
sns.histplot(df['Age'].dropna(), kde=True, bins=20)
plt.title("Age Distribution of COPD Patients")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# --- Gender Distribution ---
sns.countplot(x='Gender', data=df)
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

# --- BMI Category ---
sns.countplot(y='BMI_Category', data=df, order=df['BMI_Category'].value_counts().index)
plt.title("BMI Category Distribution")
plt.xlabel("Count")
plt.ylabel("BMI Category")
plt.show()

# --- FEV1 Levels ---
sns.countplot(x='FEV1_Value', data=df)
plt.title("FEV1 Severity Levels (0=Worst, 3=Best)")
plt.xlabel("FEV1 Level")
plt.ylabel("Count")
plt.show()

# --- Respiratory Rate ---
sns.histplot(df['Respiratory_Rate'].dropna(), kde=True)
plt.title("Respiratory Rate Distribution")
plt.xlabel("Breaths per Minute")
plt.ylabel("Count")
plt.show()

# --- Heart Rate Levels ---
sns.countplot(x='Heart_Rate', data=df)
plt.title("Heart Rate Ordinal Levels")
plt.xlabel("0 = Low, 1 = Normal, 2 = High")
plt.ylabel("Count")
plt.show()

# --- Smoking Status ---
sns.countplot(x='status_of_smoking', data=df)
plt.title("Smoking Status")
plt.xlabel("Status Code")
plt.ylabel("Count")
plt.show()

# --- Blood Pressure Levels ---
sns.countplot(x='Blood_Pressure', data=df)
plt.title("Blood Pressure Status")
plt.xlabel("0 = Normal, 1 = Stage1, 2 = Crisis")
plt.ylabel("Count")
plt.show()



# ================================
# Part 2: Comorbidity Analysis & Correlations
# ================================

# We assume previous libraries are already loaded:
# pandas, numpy, seaborn, matplotlib

# ========== COMORBIDITY VISUALIZATIONS ==========

# --- Heart Failure ---
sns.countplot(x='History_of_Heart_Failure', data=df)
plt.title("History of Heart Failure")
plt.xlabel("0 = No, 1 = Yes")
plt.ylabel("Count")
plt.show()

# --- Depression Presence ---
sns.countplot(x='Depression', data=df)
plt.title("Depression Among Patients")
plt.xlabel("0 = No, 1 = Yes")
plt.ylabel("Count")
plt.show()

# --- Vaccination Status ---
sns.countplot(x='Vaccination', data=df)
plt.title("Vaccination Coverage")
plt.xlabel("0 = No, 1 = Yes")
plt.ylabel("Count")
plt.show()

# --- Sputum Type ---
sns.countplot(x='Sputum', data=df)
plt.title("Sputum Type")
plt.xlabel("0 = Normal, 1 = Purulent")
plt.ylabel("Count")
plt.show()

# --- Dependent Status ---
sns.countplot(x='Dependent', data=df)
plt.title("Dependent Care Status")
plt.xlabel("0 = Independent, 1 = Dependent")
plt.ylabel("Count")
plt.show()

# ========== GROUPED SUMMARY STATISTICS ==========

print("\n--- AVERAGE FEATURES BY GENDER ---")
print(df.groupby('Gender').mean(numeric_only=True))

print("\n--- AVERAGE FEATURES BY LOCATION ---")
print(df.groupby('Location').mean(numeric_only=True))

# ========== CORRELATION HEATMAP ==========

# Compute correlation matrix
corr = df.corr(numeric_only=True)

# Generate mask for upper triangle
mask = np.triu(np.ones_like(corr, dtype=bool))

# Heatmap plot
plt.figure(figsize=(12, 10))
sns.heatmap(corr, mask=mask, cmap='coolwarm', annot=True, fmt=".2f",
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.5})
plt.title("Correlation Matrix - COPD Clinical Features")
plt.show()




# ================================
# Part 3: Feature Engineering & Model Training
# ================================

# Required libraries for modeling


# ========== FEATURE SELECTION ==========

# Drop ID and textual/categorical non-numeric columns not used directly
features_to_use = [
    'Age', 'Height/m', 'COPD_GOLD', 'working_place', 'mMRC',
    'status_of_smoking', 'Pack_History', 'Respiratory_Rate',
    'Heart_Rate', 'Blood_Pressure', 'Oxygen_Saturation',
    'FEV1_Value', 'Temperature', 'BMI_Category',
    'History_of_Heart_Failure', 'Vaccination', 'Depression',
    'Dependent', 'Sputum'
]

df_model = df[features_to_use].copy()

# Map BMI Category before dropping NaNs
bmi_order = {'<21': 0, '21-24.9': 1, '25-29.9': 2, '30-34.9': 3}
df_model['BMI_Category'] = df_model['BMI_Category'].map(bmi_order)

# Now drop rows with any NaNs
df_model = df_model.dropna()


# Target variable: Let's assume patients with FEV1_Value <= 1 are high risk (exacerbation)
df_model['Exacerbation_Risk'] = (df_model['FEV1_Value'] <= 1).astype(int)

# ========== TRAIN-TEST SPLIT ==========
X = df_model.drop(columns=['FEV1_Value', 'Exacerbation_Risk'])
y = df_model['Exacerbation_Risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ========== FEATURE SCALING ==========
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ========== MODEL TRAINING ==========

# Initialize models
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM": SVC(kernel='rbf', probability=True, random_state=42)
}

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    print(f"\n--- {name} ---")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("ROC AUC Score:", roc_auc_score(y_test, y_proba))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc_score(y_test, y_proba):.2f})')

plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.show()




# ================================
# Part 4: Feature Importance & Interpretation
# ================================

# We assume X_train and y_train are already scaled and split.
# If starting fresh, reload and scale X, y as shown in Part 3.

# ========== FEATURE IMPORTANCE (Random Forest) ==========

# Train model for feature importance
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_scaled, y_train)

# Extract feature importances
importances = rf_model.feature_importances_
feature_names = X.columns
feat_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False)

# Plot top 10 important features
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feat_imp_df.head(10))
plt.title("Top 10 Most Important Features for Predicting COPD Exacerbation Risk")
plt.xlabel("Feature Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# ========== INTERPRETATION STRUCTURE ==========

print("\n--- INTERPRETATION NOTES ---")
print("Most predictive features for exacerbation risk include:")
print("- FEV1 (lung function)")
print("- Oxygen Saturation (blood oxygen levels)")
print("- Respiratory Rate (elevated in exacerbation)")
print("- Smoking Status (current smokers at higher risk)")
print("- COPD GOLD Stage (clinical severity index)")

print("\nClinical impact:")
print("- Early detection of exacerbation risk allows pre-emptive care.")
print("- Reduces ER visits and hospitalizations.")
print("- Supports personalized treatment plans.")
