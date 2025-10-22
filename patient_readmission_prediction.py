import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, classification_report
import joblib

# ----- Sample healthcare dataset -----
data = {
    'Age': [45, 70, 60, 30, 50, 80, 55, 40, 65, 75],
    'DaysInHospital': [4, 10, 7, 2, 5, 12, 6, 3, 8, 9],
    'ChronicCondition': [1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
    'MedicationCount': [5, 8, 3, 2, 6, 9, 4, 3, 7, 8],
    'Readmitted': [0, 1, 0, 0, 1, 1, 0, 0, 1, 1]
}

df = pd.DataFrame(data)
X = df.drop('Readmitted', axis=1)
y = df['Readmitted']

# ----- Preprocessing -----
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ----- Model -----
model = LogisticRegression(random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ----- Evaluation -----
cm = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("Confusion Matrix:\n", cm)
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ----- Save Model -----
joblib.dump(model, 'patient_readmission_model.pkl')
print("\nModel saved as patient_readmission_model.pkl")
