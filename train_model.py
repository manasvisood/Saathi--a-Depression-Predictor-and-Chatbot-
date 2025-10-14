# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
#SMOTE-Synthetic Minority Oversampling Technique balances dataset when one class 
# (e.g., “Depressed”) is much smaller than the other.
from imblearn.over_sampling import SMOTE 

# Load the dataset
data = pd.read_csv(r"C:\Users\Dell\Downloads\student_depression_dataset.csv")
print("✅ Dataset loaded successfully!")
print(f"🧹 Data shape: {data.shape}")
print(f"📋 Columns: {data.columns.tolist()}")

# Drop unrelated columns
data.drop(columns=[
    'id', 
    'City', 
    'Profession',
    'Age',
    'Study Satisfaction',
    'Dietary Habits','Degree'
], inplace=True,  errors='ignore')

# Handle missing values
data.dropna(inplace=True)

# Encode categorical columns
# Automatically encode all categorical columns
categorical_cols = data.select_dtypes(include=['object']).columns
data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

# 🔥 Correlation Heatmap Focused on Depression
plt.figure(figsize=(10, 14))
corr_with_target = data.select_dtypes(include=[np.number]).corr()['Depression'].drop('Depression').sort_values(ascending=False)

sns.heatmap(
    corr_with_target.to_frame(), 
    annot=True, 
    cmap='coolwarm', 
    linewidths=0.5, 
    cbar=False, 
    fmt=".2f",
    annot_kws={"size": 10}
)
plt.title('Feature Correlation with Depression', fontsize=18)
plt.xticks(fontsize=12)
plt.yticks(fontsize=10)
plt.tight_layout()
plt.show(block=False)
plt.pause(3)
plt.close()

# Feature and Target separation
X = data.drop(columns=['Depression'])
y = data['Depression']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Handle class imbalance with SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Random Forest Model - Depression Classifier
param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 10, 20],
    'criterion': ['gini', 'entropy'],
    'max_features': ['sqrt', 'log2']
}

rf = RandomForestClassifier(random_state=42)
random_search = RandomizedSearchCV(
    rf, 
    param_distributions=param_dist, 
    n_iter=50, 
    cv=5, 
    random_state=42, 
    verbose=2, 
    n_jobs=-1
)

# Fit the model
random_search.fit(X_train_resampled, y_train_resampled)

# Best parameters
print(f"🔵 Best Parameters for Depression Classifier: {random_search.best_params_}")

# Evaluate the model
y_pred = random_search.best_estimator_.predict(X_test)
from sklearn.metrics import accuracy_score

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 Accuracy on Test Set: {accuracy:.4f}")

print("\n=== Depression Prediction Evaluation ===")
print(classification_report(y_test, y_pred))
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Generate the confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot the confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=random_search.best_estimator_.classes_)
disp.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.show()

# Feature importance
importances = random_search.best_estimator_.feature_importances_
indices = np.argsort(importances)

plt.figure(figsize=(10, 8))
plt.title('Feature Importances', fontsize=16)
plt.barh(range(len(indices)), importances[indices], align='center', color='skyblue')
plt.yticks(range(len(indices)), [X.columns[i] for i in indices], fontsize=10)
plt.xlabel('Relative Importance', fontsize=12)
plt.tight_layout()
plt.show()

# Save the model
os.makedirs('models', exist_ok=True)
with open('models/depression_model.pkl', 'wb') as f:
    pickle.dump(random_search.best_estimator_, f)

print("\n✅ Depression model saved successfully!")