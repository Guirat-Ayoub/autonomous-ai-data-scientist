from tools.data_tools import load_dataset
from tools.data_splitting import split_dataset, extract_features_and_target
from tools.feature_engineering import FeatureEngineer
from tools.model_comparison import compare_models
from tools.evaluation_tools import evaluate_model
from tools.explainability_tools import explain_single_prediction
from agents.explainability_agent import explainability_agent
from agents.research_agent import research_agent
from state import PipelineState
import mlflow


def data_analysis_node(state: PipelineState) -> dict:
    df = load_dataset(state["csv_path"])
    train_df, val_df, test_df = split_dataset(df, state["target_column"])
    fe = FeatureEngineer()
    fe.fit(train_df, state["target_column"])
    return {
        "dataset_profile": {
            "n_rows": len(df),
            "train_df": train_df, "val_df": val_df, "test_df": test_df,
            "feature_engineer": fe,
        }
    }


def ml_training_node(state: PipelineState) -> dict:
    profile = state["dataset_profile"]
    fe = profile["feature_engineer"]
    target = state["target_column"]

    train_processed = fe.transform(profile["train_df"], target)
    val_processed = fe.transform(profile["val_df"], target)

    X_train, y_train = extract_features_and_target(train_processed, target)
    X_val, y_val = extract_features_and_target(val_processed, target)

    mlflow.set_experiment("telco-churn-prediction")

    results = compare_models(X_train, y_train, X_val, y_val)

    for r in results:
        with mlflow.start_run(run_name=r["model_key"]):
            mlflow.log_param("model_key", r["model_key"])
            mlflow.log_params(r["best_params"])
            mlflow.log_metric("cv_score", r["cv_score"])
            mlflow.log_metric("val_score", r["val_score"])

    best = max(results, key=lambda r: r["val_score"])
    return {"ml_results": {"best": best, "X_val": X_val, "y_val": y_val}}


def evaluation_node(state: PipelineState) -> dict:
    ml = state["ml_results"]
    evaluation = evaluate_model(
        model=ml["best"]["fitted_model"], X_test=ml["X_val"], y_test=ml["y_val"],
        model_key=ml["best"]["model_key"], problem_type="binary_classification",
    )
    return {"evaluation": evaluation.model_dump()}


def explainability_node(state: PipelineState) -> dict:
    ml = state["ml_results"]
    explanation = explain_single_prediction(model=ml["best"]["fitted_model"], X_sample=ml["X_val"], row_index=0)
    summary = explainability_agent(explanation)
    return {"explanation": {"explanation": explanation.model_dump(), "summary": summary.model_dump()}}


def research_node(state: PipelineState) -> dict:
    result = research_agent("What features are most predictive of customer churn?")
    return {"research_findings": result.model_dump()}