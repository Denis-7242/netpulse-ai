"""TASK C - CLASSIFICATION: will the network be Good / Fair / Poor `horizon` steps from now? (Random Forest)
Target is the FUTURE condition. Classifying the current one from latency/loss would be circular (the label IS a rule on them)."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from netpulse.features.engineering import feature_columns

TARGET = "target_condition_next"
LABELS = ["Good", "Fair", "Poor"]


def train(df, n_estimators=200, seed=42):
    feats = feature_columns(df)
    clf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=3, class_weight="balanced",
                                 n_jobs=-1, random_state=seed)
    clf.fit(df[feats], df[TARGET])
    return {"model": clf, "features": feats}


def train_svm(df, seed=42):
    """Support Vector Machine. Needs scaled inputs, hence the pipeline (impute -> scale -> SVM)."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    feats = feature_columns(df)
    clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        SVC(kernel="rbf", C=3, class_weight="balanced", random_state=seed))
    clf.fit(df[feats], df[TARGET])
    return {"model": clf, "features": feats}


def predict(m, df):
    return m["model"].predict(df[m["features"]])


def predict_proba(m, df):
    """Class probabilities, e.g. P(Poor) is the 'degradation risk' shown on the dashboard."""
    return m["model"].predict_proba(df[m["features"]]), list(m["model"].classes_)


def _scores(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_F1": f1_score(y, p, average="macro", labels=LABELS, zero_division=0),
            "confusion": confusion_matrix(y, p, labels=LABELS)}


def evaluate(m, df):
    return _scores(df[TARGET], predict(m, df))


def evaluate_naive(df):
    """Baseline: 'condition in 10 min = condition now'."""
    return _scores(df[TARGET], df["condition"])
