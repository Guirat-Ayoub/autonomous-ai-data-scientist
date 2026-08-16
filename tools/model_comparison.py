from sklearn.metrics import roc_auc_score
from tools.ml_training import train_ml_model, MODEL_CONFIGS


def compare_models(X_train, y_train, X_val, y_val) -> list[dict]:
    results = []

    for model_key in MODEL_CONFIGS.keys():
        print(f"Training {model_key}...")
        train_result = train_ml_model(model_key, X_train, y_train)

        val_probs = train_result["best_model"].predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_probs)

        results.append({
            "model_key": model_key,
            "best_params": train_result["best_params"],
            "cv_score": train_result["best_cv_score"],
            "val_score": val_auc,
            "fitted_model": train_result["best_model"],
        })

    return results


def print_comparison_table(results: list[dict]) -> None:
    print(f"\n{'Model':<20} {'CV AUC':>10} {'Val AUC':>10}")
    print("-" * 42)
    for r in sorted(results, key=lambda x: x["val_score"], reverse=True):
        print(f"{r['model_key']:<20} {r['cv_score']:>10.4f} {r['val_score']:>10.4f}")