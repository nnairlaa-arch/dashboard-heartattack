"""Fungsi bersama untuk notebook analisis dan aplikasi Streamlit."""
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
TARGET = "heart_disease"

NUM_COLS = ["age", "resting_bp", "cholesterol", "max_hr", "st_depression",
            "num_major_vessels"]
CAT_COLS = ["sex", "chest_pain", "fasting_bs", "rest_ecg", "exercise_angina",
            "slope", "thalassemia"]
FEATURES = NUM_COLS + CAT_COLS

RENAME = {"cp": "chest_pain", "trtbps": "resting_bp", "chol": "cholesterol",
          "fbs": "fasting_bs", "restecg": "rest_ecg", "thalachh": "max_hr",
          "exng": "exercise_angina", "oldpeak": "st_depression", "slp": "slope",
          "caa": "num_major_vessels", "thall": "thalassemia"}

# Pengkodean versi Kaggle, sudah dicocokkan dengan definisi UCI Cleveland
CODES = {
    "sex": {0: "Female", 1: "Male"},
    "chest_pain": {3: "Typical angina", 1: "Atypical angina",
                   2: "Non-anginal pain", 0: "Asymptomatic"},
    "fasting_bs": {0: "No", 1: "Yes"},
    "rest_ecg": {1: "Normal", 2: "ST-T abnormality", 0: "LV hypertrophy"},
    "exercise_angina": {0: "No", 1: "Yes"},
    "slope": {2: "Upsloping", 1: "Flat", 0: "Downsloping"},
    "thalassemia": {2: "Normal", 1: "Fixed defect", 3: "Reversible defect"},
}

LABELS = {
    "age": "Age", "sex": "Sex", "chest_pain": "Chest pain type",
    "resting_bp": "Resting blood pressure", "cholesterol": "Serum cholesterol",
    "fasting_bs": "Fasting blood sugar > 120 mg/dl", "rest_ecg": "Resting ECG",
    "max_hr": "Maximum heart rate", "exercise_angina": "Exercise-induced angina",
    "st_depression": "ST depression", "slope": "ST slope",
    "num_major_vessels": "Number of major vessels", "thalassemia": "Thallium test result",
}


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Hapus duplikat, balik target, tandai missing tersembunyi, decode kategori."""
    df = raw.drop_duplicates().reset_index(drop=True).rename(columns=RENAME)
    # output Kaggle: 1 = TIDAK sakit. Dibalik agar 1 = penyakit jantung.
    df[TARGET] = 1 - df.pop("output")
    df["num_major_vessels"] = df["num_major_vessels"].replace(4, np.nan)
    df["thalassemia"] = df["thalassemia"].replace(0, np.nan)
    for col, mapping in CODES.items():
        df[col] = df[col].map(mapping).astype(object)
    return df[FEATURES + [TARGET]]


def mi_score(X, y):
    """Mutual information yang reproducible; kolom 0/1 dianggap diskret."""
    X = np.asarray(X)
    discrete = np.array([np.isin(np.unique(c), [0, 1]).all() for c in X.T])
    return mutual_info_classif(X, y, discrete_features=discrete,
                               random_state=RANDOM_STATE)


def make_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                 sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUM_COLS),
                              ("cat", categorical, CAT_COLS)])


def make_pipe(clf):
    return Pipeline([("prep", make_preprocessor()),
                     ("select", SelectKBest(mi_score)),
                     ("clf", clf)])


def model_grids():
    k = [8, 12, "all"]
    svm = CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False, cv=5)
    return {
        "Logistic Regression": (
            make_pipe(LogisticRegression(max_iter=5000)),
            {"select__k": k, "clf__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (
            make_pipe(RandomForestClassifier(n_estimators=300,
                                             random_state=RANDOM_STATE)),
            {"select__k": k, "clf__max_depth": [3, 5, None],
             "clf__min_samples_leaf": [1, 3]}),
        "Gradient Boosting": (
            make_pipe(GradientBoostingClassifier(random_state=RANDOM_STATE)),
            {"select__k": k, "clf__n_estimators": [100, 200],
             "clf__learning_rate": [0.03, 0.1], "clf__max_depth": [2, 3]}),
        "SVM (RBF)": (
            make_pipe(svm),
            {"select__k": k, "clf__estimator__C": [0.1, 1, 10],
             "clf__estimator__gamma": ["scale", 0.01, 0.1]}),
    }
