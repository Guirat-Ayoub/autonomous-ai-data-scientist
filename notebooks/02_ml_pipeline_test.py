from dotenv import load_dotenv

load_dotenv()


from tools.data_tools import load_dataset
from tools.data_splitting import split_dataset, extract_features_and_target
from tools.feature_engineering import FeatureEngineer
from tools.model_comparison import compare_models, print_comparison_table
from tools.evaluation_tools import evaluate_model
from tools.explainability_tools import explain_single_prediction
from agents.explainability_agent import explainability_agent
from tools.dl_decision import should_use_deep_learning
from deep_learning.train_tabular import train_tabular_model
from rag.ingestion import ingest_document
from agents.research_agent import research_agent
from agents.report_agent import report_agent
df = load_dataset("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

train_df, val_df, test_df = split_dataset(df, "Churn")


fe = FeatureEngineer()

fe.fit(train_df, "Churn")

train_processed = fe.transform(train_df, "Churn")
val_processed = fe.transform(val_df, "Churn")


X_train, y_train = extract_features_and_target(
    train_processed,
    "Churn"
)

X_val, y_val = extract_features_and_target(
    val_processed,
    "Churn"
)


results = compare_models(
    X_train,
    y_train,
    X_val,
    y_val
)

print_comparison_table(results)


test_processed = fe.transform(
    test_df,
    "Churn"
)

X_test, y_test = extract_features_and_target(
    test_processed,
    "Churn"
)


best_result = max(
    results,
    key=lambda r: r["val_score"]
)

print(
    f"\nWinning model (by validation score): "
    f"{best_result['model_key']}"
)


evaluation = evaluate_model(
    model=best_result["fitted_model"],
    X_test=X_test,
    y_test=y_test,
    model_key=best_result["model_key"],
    problem_type="binary_classification",
)


print("\nEVALUATION RESULT")

print(
    f"Model: {evaluation.model_key}"
)

print(
    f"Metrics: {evaluation.metrics}"
)

print(
    f"Confusion Matrix: "
    f"{evaluation.confusion_matrix}"
)
explanation = explain_single_prediction(
    model=best_result["fitted_model"],
    X_sample=X_test,
    row_index=0,
)

print("Base value:", explanation.base_value)
print("Predicted value:", explanation.predicted_value)
for c in explanation.top_contributions:
    print(f"  {c.feature}: {c.shap_value:.4f}")

summary = explainability_agent(explanation)
print(f"\nSUMMARY: {summary.summary}")
print(f"\nLIMITATIONS: {summary.limitations}")


n_rows = len(X_train)
n_features = X_train.shape[1]
best_classical_score = best_result["val_score"]

use_dl, reasoning = should_use_deep_learning(n_rows, n_features, best_classical_score)
print(f"Use deep learning: {use_dl}")
print(f"Reasoning: {reasoning}")


dl_model = train_tabular_model(X_train, y_train, X_val, y_val)
n_chunks = ingest_document("rag_sources/ml_notes.txt")
print(f"Ingested {n_chunks} chunks.")

result = research_agent("Why might a simpler model outperform XGBoost on a small dataset?")
print(f"\nANSWER: {result.answer}")
print(f"\nSOURCES USED: {result.sources_used}")
print(f"CONFIDENCE: {result.confidence}")

top_feature_names = [c.feature for c in explanation.top_contributions]

final_report = report_agent(
    problem_type="binary_classification",
    best_model_key=evaluation.model_key,
    metrics=evaluation.metrics,
    top_features=top_feature_names,
    explanation_summary=summary.summary,
    explanation_limitations=summary.limitations,
    research_answer=result.answer,
)

print("\n" + "=" * 60)
print("FINAL REPORT")
print("=" * 60)
print(f"Problem type: {final_report.problem_type}")
print(f"Best model: {final_report.best_model}")
print(f"Metrics: {final_report.best_model_metrics}")
print(f"Key features: {final_report.key_features}")
print(f"\nExplanation: {final_report.explanation_summary}")
print(f"\nLimitations: {final_report.explanation_limitations}")
print(f"\nResearch findings: {final_report.research_findings}")
print(f"\nRecommended actions:")
for action in final_report.recommended_actions:
    print(f"  - {action}")