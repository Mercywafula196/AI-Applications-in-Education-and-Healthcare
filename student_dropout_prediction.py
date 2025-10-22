import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib

# ----- Sample dataset -----
data = {
    'GPA': [3.1, 2.5, 3.6, 1.9, 2.8, 3.4, 2.2, 3.0, 2.7, 3.8],
    'Attendance': [88, 60, 95, 55, 70, 90, 65, 85, 75, 98],
    'Gender': ['F', 'M', 'F', 'M', 'M', 'F', 'M', 'F', 'F', 'M'],
    'SocioEconomicStatus': ['High', 'Low', 'High', 'Low', 'Medium', 'High', 'Low', 'Medium', 'Low', 'High'],
    'DroppedOut': [0, 1, 0, 1, 0, 0, 1, 0, 0, 0]
}

df = pd.DataFrame(data)
X = df.drop('DroppedOut', axis=1)
y = df['DroppedOut']

# ----- Preprocessing -----
numeric = ['GPA', 'Attendance']
categorical = ['Gender', 'SocioEconomicStatus']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric),
    ('cat', OneHotEncoder(drop='first'), categorical)
])

# ----- Model -----
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42))
])

# ----- Training and Evaluation -----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ----- Save Model -----
joblib.dump(model, 'student_dropout_model.pkl')
print("\nModel saved as student_dropout_model.pkl")
