import json
import dotenv
dotenv.load_dotenv()

from typing import Dict, Any, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from state import AppState
from pm_agent import product_manager_node
from architect_agent import architect_node
from tester_agent import tester_node
from coder_agent import coder_node
from executor_node import executor_node
from arbiter_agent import arbiter_node


def route_after_pm(state: AppState) -> Literal["architect", "__end__"]:
    if state.total_api_calls >= state.max_api_calls:
        print("\n🛑 FATAL: Max API Call limit reached. Halting to save tokens.")
        return "__end__"

    if state.prd:
        return "architect"
    else:
        # No PRD yet — the outer while loop will collect user answers and resume.
        return "__end__"


def route_after_sandbox(state: AppState) -> Literal["tester", "coder", "arbiter", "__end__"]:
    if state.total_api_calls >= state.max_api_calls:
        print("\n🛑 FATAL: Max API Call limit reached. Halting to save tokens.")
        return "__end__"

    if state.test_results == "SUCCESS":
        completed_names = list(state.completed_features) + [state.current_feature.name]
        next_feature = next(
            (f for f in state.prd.features if f.name not in completed_names), None
        )
        return "tester" if next_feature else "__end__"
    else:
        return "arbiter" if state.tdd_loop_count >= 3 else "coder"


def route_after_arbiter(state: AppState) -> Literal["coder", "executor", "__end__"]:
    if state.total_api_calls >= state.max_api_calls:
        print("\n🛑 FATAL: Max API Call limit reached. Halting to save tokens.")
        return "__end__"

    return "executor"


def build_factory_graph() -> StateGraph:
    workflow = StateGraph(AppState)

    workflow.add_node("product_manager", product_manager_node)
    workflow.add_node("architect", architect_node)
    workflow.add_node("tester", tester_node)
    workflow.add_node("coder", coder_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("arbiter", arbiter_node)

    workflow.add_edge(START, "product_manager")
    workflow.add_edge("architect", "tester")
    workflow.add_edge("tester", "coder")
    workflow.add_edge("coder", "executor")

    workflow.add_conditional_edges("product_manager", route_after_pm)
    workflow.add_conditional_edges("executor", route_after_sandbox)
    workflow.add_conditional_edges("arbiter", route_after_arbiter)

    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)

    return app


def run_factory(user_idea: str):
    app = build_factory_graph()
    config = {"configurable": {"thread_id": "1"}}
    inputs = {
        "title": "User Setup",
        "raw_requirements": user_idea
    }

    print("--- STARTING AI SOFTWARE FACTORY ---")

    while True:
        try:
            for output in app.stream(inputs, config, stream_mode="values"):
                state = output

            def _get(key, default=None):
                if isinstance(state, dict):
                    return state.get(key, default)
                return getattr(state, key, default)

            completed = set(_get("completed_features", []))
            all_features = [f.name for f in _get("prd").features] if _get("prd") else []
            all_done = _get("prd") and all(f in completed for f in all_features)

            if all_done and _get("app_code"):
                print("\n🎉 All features are built and unit-tested!")

                import os
                output_dir = "output_app"
                os.makedirs(output_dir, exist_ok=True)
                print(f"Saving files to ./{output_dir}/:")

                for filename, code in _get("app_code", {}).items():
                    file_path = os.path.join(output_dir, filename)
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(code)
                    print(f"  - Created {filename}")

                print("\nDone! You can now run your application.")
                break

            elif _get("pm_questions") and not _get("prd"):
                print("\n--- The Product Manager needs more information before proceeding ---")

                pm_questions = _get("pm_questions", [])
                user_answers = _get("user_answers", {})
                unanswered = [q for q in pm_questions if q.question not in user_answers]

                if not unanswered:
                    inputs = None
                    continue

                for q in unanswered:
                    print(f"\n[{q.topic}] {q.question}")
                    print(f"Rationale: {q.rationale}")
                    user_ans = input("Your Answer: ")

                    current_answers = dict(user_answers)
                    current_answers[q.question] = user_ans
                    inputs = {"user_answers": current_answers}

            else:
                print("\n⚠️ The graph has stopped. Check the output above for details.")
                break

        except Exception as e:
            print(f"\nCRITICAL GRAPH ERROR: {e}")
            import traceback
            traceback.print_exc()
            break


if __name__ == "__main__":
    print("Welcome to the AI Software Factory!")
    test_idea = input("\nWhat application would you like to build? (e.g. A Python CLI calculator): ")

    if not test_idea.strip():
        test_idea = "A simple python CLI that acts as a calculator. No database needed."
        print(f"No input provided, defaulting to: {test_idea}")

    run_factory(test_idea)
