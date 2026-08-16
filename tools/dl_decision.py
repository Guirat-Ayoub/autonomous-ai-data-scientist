def should_use_deep_learning(n_rows: int, n_features: int, classical_ml_best_score: float) -> tuple[bool, str]:
    if n_rows < 5000:
        return False, (
            f"Dataset has only {n_rows} rows. Deep learning typically requires "
            f"substantially more data than classical ML to outperform it, since neural "
            f"networks have many more parameters to fit reliably. Classical ML "
            f"(best score: {classical_ml_best_score:.4f}) is likely sufficient here."
        )

    if n_features < 10:
        return False, (
            f"Dataset has only {n_features} features. With few features, there is "
            f"limited complex interaction structure for a neural network to exploit "
            f"that tree-based models or logistic regression can't already capture."
        )

    return True, (
        f"Dataset has {n_rows} rows and {n_features} features, large enough that "
        f"a neural network may learn useful representations beyond what classical "
        f"ML captured (best classical score: {classical_ml_best_score:.4f})."
    )