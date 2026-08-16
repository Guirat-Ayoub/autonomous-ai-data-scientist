from dotenv import load_dotenv
load_dotenv()

from graph import graph

initial_state = {
    "csv_path": "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "target_column": "Churn",
    "dataset_profile": None,
    "ml_results": None,
    "evaluation": None,
    "explanation": None,
    "research_findings": None,
    "final_report": None,
    "supervisor_history": [],
}

result = graph.invoke(initial_state, config={"recursion_limit": 25})

print("=" * 60)
print("SUPERVISOR DECISION HISTORY")
print("=" * 60)
for entry in result["supervisor_history"]:
    print(f"  - {entry}")

print("\n" + "=" * 60)
print("FINAL STATE SUMMARY")
print("=" * 60)
print(f"dataset_profile: {'done' if result.get('dataset_profile') else 'not done'}")
print(f"ml_results: {'done' if result.get('ml_results') else 'not done'}")
print(f"evaluation: {'done' if result.get('evaluation') else 'not done'}")
print(f"explanation: {'done' if result.get('explanation') else 'not done'}")
print(f"research_findings: {'done' if result.get('research_findings') else 'not done'}")

if result.get("evaluation"):
    print(f"\nEvaluation metrics: {result['evaluation']['metrics']}")