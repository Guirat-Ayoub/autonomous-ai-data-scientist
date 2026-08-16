from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier
from configs.settings import settings

MODEL_CONFIGS = {
    "logistic_regression": {
        "model": LogisticRegression(random_state=settings.random_seed, max_iter=1000),
        "param_grid": {"C": [0.1, 1.0, 10.0]},
    },
    "random_forest": {
        "model": RandomForestClassifier(random_state=settings.random_seed),
        "param_grid": {"n_estimators": [100, 200], "max_depth": [5, 10, None]},
    },
    "xgboost": {
        "model": XGBClassifier(random_state=settings.random_seed, eval_metric="logloss"),
        "param_grid": {"n_estimators": [100, 200], "max_depth": [3, 5, 7]},
    },
}


def train_ml_model(model_key: str, X_train, y_train, cv_folds: int = 5):
    config = MODEL_CONFIGS[model_key]

    search = GridSearchCV(
        estimator=config["model"],
        param_grid=config["param_grid"],
        cv=cv_folds,
        scoring="roc_auc",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    return {
        "model_key": model_key,
        "best_model": search.best_estimator_,
        "best_params": search.best_params_,
        "best_cv_score": search.best_score_,
    }