"""Classification models for churn prediction."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


def get_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=42, n_jobs=-1),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
        "svm": SVC(probability=True, random_state=42),
        "knn": KNeighborsClassifier(n_neighbors=10, n_jobs=-1),
    }


def train_model(model, X_train, y_train, class_weight: str | dict | None = "balanced"):
    if class_weight and hasattr(model, "set_params"):
        try:
            model.set_params(class_weight=class_weight)
        except ValueError:
            pass
    model.fit(X_train, y_train)
    return model


def predict_proba_safely(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
