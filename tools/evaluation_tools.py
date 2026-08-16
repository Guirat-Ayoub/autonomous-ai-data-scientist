from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
)
from schemas.evaluation import EvaluationResult


def evaluate_binary_classification(model, X_test, y_test, model_key: str) -> EvaluationResult:
    probs = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)

    metrics = {
        "roc_auc": roc_auc_score(y_test, probs),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
    }

    cm = confusion_matrix(y_test, preds).tolist()

    return EvaluationResult(
        model_key=model_key,
        problem_type="binary_classification",
        metrics=metrics,
        confusion_matrix=cm,
    )


def evaluate_regression(model, X_test, y_test, model_key: str) -> EvaluationResult:
    preds = model.predict(X_test)

    metrics = {
        "mae": mean_absolute_error(y_test, preds),
        "rmse": mean_squared_error(y_test, preds, squared=False),
        "r2": r2_score(y_test, preds),
    }

    return EvaluationResult(
        model_key=model_key,
        problem_type="regression",
        metrics=metrics,
    )


EVALUATORS = {
    "binary_classification": evaluate_binary_classification,
    "regression": evaluate_regression,
}


def evaluate_model(model, X_test, y_test, model_key: str, problem_type: str) -> EvaluationResult:
    evaluator_fn = EVALUATORS[problem_type]
    return evaluator_fn(model, X_test, y_test, model_key)