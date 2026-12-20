"""Fungsi bersama untuk notebook analisis dan aplikasi Streamlit."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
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



class MISelector(BaseEstimator, TransformerMixin):
    """Pilih k VARIABEL (kolom asli, bukan hasil one-hot) berdasarkan Mutual Information.
    Dihitung ulang di setiap data latih (di dalam fold), sehingga tidak ada kebocoran data."""

    def __init__(self, k="all"):
        self.k = k

    def fit(self, X, y):
        cols = [c for c in FEATURES if c in X.columns]
        M = np.zeros((len(X), len(cols)))
        discrete = []
        for j, c in enumerate(cols):
            s = X[c]
            if c in CAT_COLS:                       # kategorik -> kode ordinal, diskret
                s = s.fillna(s.mode().iloc[0])
                M[:, j] = pd.factorize(s, sort=True)[0]
                discrete.append(True)
            else:                                   # numerik -> median bila kosong
                s = pd.to_numeric(s)
                M[:, j] = s.fillna(s.median()).to_numpy(float)
                discrete.append(c == "num_major_vessels")   # cacah 0-3 dianggap diskret
        mi = mutual_info_classif(M, np.asarray(y), discrete_features=np.array(discrete),
                                 random_state=RANDOM_STATE)
        self.scores_ = pd.Series(mi, index=cols).sort_values(ascending=False)
        n = len(cols) if self.k == "all" else int(self.k)
        self.selected_ = list(self.scores_.index[:n])
        return self

    def transform(self, X):
        return X[self.selected_]


def _num_in(X):
    return [c for c in NUM_COLS if c in X.columns]


def _cat_in(X):
    return [c for c in CAT_COLS if c in X.columns]


def make_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                 sparse_output=False))])
    return ColumnTransformer([("num", numeric, _num_in), ("cat", categorical, _cat_in)])


def make_pipe(clf, k="all"):
    return Pipeline([("select", MISelector(k)),
                     ("prep", make_preprocessor()),
                     ("clf", clf)])


def model_grids(k="all"):
    """Empat model: Random Forest, KNN, Naive Bayes, SVM. k = jumlah variabel hasil MI."""
    svm = CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False, cv=5)
    return {
        "Random Forest": (
            make_pipe(RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE), k),
            {"clf__max_depth": [3, 5, None], "clf__min_samples_leaf": [1, 3]}),
        "KNN": (
            make_pipe(KNeighborsClassifier(), k),
            {"clf__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31], "clf__weights": ["uniform", "distance"],
             "clf__p": [1, 2]}),
        "Naive Bayes": (
            make_pipe(GaussianNB(), k),
            {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 3e-1, 1.0]}),
        "SVM (RBF)": (
            make_pipe(svm, k),
            {"clf__estimator__C": [0.1, 1, 10], "clf__estimator__gamma": ["scale", 0.01, 0.1]}),
    }
