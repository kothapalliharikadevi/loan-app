"""Rebuilds credit_risk_model.pkl with the same settings as the notebook."""
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

df = pd.read_csv("credit_risk_dataset.csv").drop_duplicates()
df = df[df.person_age.between(18, 100)
        & (df.person_emp_length <= df.person_age)
        & (df.person_emp_length <= 60)
        & (df.loan_amnt > 0)]
X, y = df.drop(columns="loan_status"), df.loan_status
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

numeric = ["person_age", "person_income", "person_emp_length", "loan_amnt",
           "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length"]
categorical = ["person_home_ownership", "loan_intent", "loan_grade",
               "cb_person_default_on_file"]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical),
])

# Best settings found by the notebook's random search
classifier = XGBClassifier(
    n_estimators=528, max_depth=7, learning_rate=0.09213289896549647,
    subsample=0.8535034254880709, colsample_bytree=0.6806509280190978,
    min_child_weight=3, gamma=0.8182797143285225,
    scale_pos_weights=(y_train == 0).sum() / (y_train == 1).sum(),
)

model = CalibratedClassifierCV(
    Pipeline([("preprocessor", preprocessor), ("classifier", classifier)]),
    method="sigmoid", cv=5)
model.fit(X_train, y_train)

joblib.dump(model, "credit_risk_model.pkl")
joblib.load("credit_risk_model.pkl")  # confirms the new file can be read
print("Model saved. Test accuracy:", round(model.score(X_test, y_test), 3))
