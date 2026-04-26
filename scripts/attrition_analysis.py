import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Data
df = pd.read_csv('Analytics_Portfolio/Employee_Attrition_Predictor/data/hr_attrition.csv')

print("--- Data Overview ---")
print(df.head())
print(f"\nTotal Employees: {len(df)}")
print(f"Attrition Rate: {df['Attrition'].value_counts(normalize=True)['Yes']:.2%}")

# 2. Preprocessing
# Encoding categorical variables
le = LabelEncoder()
categorical_cols = ['BusinessTravel', 'Department', 'OverTime', 'MaritalStatus']
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Encode Target
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

# 3. Feature Selection
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Model Building (Random Forest)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluation
y_pred = model.predict(X_test)
print("\n--- Model Performance ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Business Insights: Feature Importance
importances = model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

print("\n--- Top Business Drivers of Attrition ---")
print(feature_importance_df.head(5))

# Optional: Save insights to a file
feature_importance_df.to_csv('Analytics_Portfolio/Employee_Attrition_Predictor/data/feature_importance.csv', index=False)
print("\nAnalysis Complete! Results saved to data/feature_importance.csv")
