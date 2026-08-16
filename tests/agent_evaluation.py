from dotenv import load_dotenv
load_dotenv()

from graph import graph
from pydantic import BaseModel
class EvalScenario(BaseModel):
    name: str
    initial_state: dict
    expected_agents_called: set[str]
    should_call_research: bool


SCENARIOS = [
    EvalScenario(
        name="telco_churn_basic",
        initial_state={
            "csv_path": "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
            "target_column": "Churn",
            "dataset_profile": None, "ml_results": None, "evaluation": None,
            "explanation": None, "research_findings": None, "final_report": None,
            "supervisor_history": [],
        },
        expected_agents_called={"data_analysis", "ml_training", "evaluation", "explainability"},
        should_call_research=False,
    ),
]


def extract_called_agents(supervisor_history: list[str]) -> set[str]:
    called = set()
    for entry in supervisor_history:
        agent_name = entry.split(":")[0].strip()
        if agent_name != "finalize":
            called.add(agent_name)
    return called


def run_evaluation(scenario: EvalScenario) -> dict:
    result = graph.invoke(scenario.initial_state, config={"recursion_limit": 25})
    actual_called = extract_called_agents(result["supervisor_history"])

    missing_required = scenario.expected_agents_called - actual_called
    unnecessary = actual_called - scenario.expected_agents_called
    research_called = "research" in actual_called
    research_correct = research_called == scenario.should_call_research

    passed = (len(missing_required) == 0) and research_correct

    return {
        "scenario": scenario.name,
        "passed": passed,
        "missing_required_agents": missing_required,
        "unnecessary_agents": unnecessary,
        "research_called": research_called,
        "research_expected": scenario.should_call_research,
    }


def run_all_evaluations():
    results = [run_evaluation(s) for s in SCENARIOS]

    print("=" * 60)
    print("AGENT EVALUATION RESULTS")
    print("=" * 60)
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"\n[{status}] {r['scenario']}")
        if r["missing_required_agents"]:
            print(f"  Missing required agents: {r['missing_required_agents']}")
        if r["unnecessary_agents"]:
            print(f"  Unnecessary agents called: {r['unnecessary_agents']}")
        print(f"  Research called: {r['research_called']} (expected: {r['research_expected']})")

    pass_rate = sum(r["passed"] for r in results) / len(results)
    print(f"\nOverall pass rate: {pass_rate:.0%}")


if __name__ == "__main__":
    run_all_evaluations()