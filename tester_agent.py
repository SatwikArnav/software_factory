from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from state import AppState
from pydantic import BaseModel, Field


class TesterOutput(BaseModel):
    test_code_string: str = Field(description="The raw, executable Python code containing the pytest suite.")
    rationale: str = Field(description="A brief explanation of what Happy and Error paths were tested.")


TESTER_SYSTEM_PROMPT = """
You are an uncompromising QA Automation Engineer.
Your job is to read the Product Requirement Document (PRD) and the Technical Specification.
Then, you must write a comprehensive `pytest` test suite for the 'current_feature'.

CRITICAL RULES:
1. You MUST use the EXACT file names, class names, and method signatures defined in the Technical Specification. If you invent names, the tests will fail.
2. You MUST write both "Happy Path" (valid inputs) and "Error Path" (expected failures/exceptions based on PRD edge cases) tests.
3. You must output raw, executable Python code. 
4. Assume all files you are testing are in the same directory as your test file (e.g., `from auth import authenticate`).
5. CRITICAL MOCKING RULE: Do NOT use the `mocker` fixture from pytest-mock. The test environment does NOT have pytest-mock installed. Instead, use `unittest.mock` from the Python standard library (e.g., `from unittest.mock import patch, MagicMock, call`). Use `@patch` decorators or `with patch(...)` context managers for mocking.
6. If you are provided with 'test_results' from a previous failure, analyze the traceback. If your previous test had a syntax error, mocking error, or expected an impossible condition, FIX YOUR TEST.
7. If you are provided with 'EXISTING APP CODE', make sure your imports and test references are compatible with the already-written code.
"""


def tester_node(state: AppState) -> Dict[str, Any]:
    if not state.tech_spec:
        raise ValueError("Tester Node called without a Tech Spec.")

    current_feature = state.current_feature
    updates = {}

    if current_feature and current_feature.name in state.completed_features:
        for f in state.prd.features:
            if f.name not in state.completed_features:
                current_feature = f
                updates["current_feature"] = current_feature
                updates["tdd_loop_count"] = 0
                break
    elif not current_feature:
        for f in state.prd.features:
            if f.name not in state.completed_features:
                current_feature = f
                updates["current_feature"] = current_feature
                updates["tdd_loop_count"] = 0
                break

    if not current_feature:
        raise ValueError("Tester Node called but no uncompleted features remain.")

    print(f"\n[Tester] Writing tests for feature: {current_feature.name}")

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    structured_llm = llm.with_structured_output(TesterOutput)

    context = f"CURRENT FEATURE TO TEST: {current_feature.name}\n"
    context += f"DESCRIPTION: {current_feature.description}\n\n"
    context += "--- TECHNICAL SPECIFICATION (YOU MUST ADHERE TO THIS) ---\n"
    context += state.tech_spec.model_dump_json(indent=2) + "\n\n"
    context += "--- PRD EDGE CASES ---\n"
    context += "\n".join(f"- {req}" for req in state.prd.implicit_requirements) + "\n\n"

    if state.app_code:
        context += "--- EXISTING APP CODE (reference for imports and compatibility) ---\n"
        for filename, code in state.app_code.items():
            context += f"File: {filename}\n{code}\n\n"

    if state.tdd_loop_count > 0 and state.test_results:
        context += f"--- PREVIOUS EXECUTION FAILED (Attempt {state.tdd_loop_count}) ---\n"
        context += "The code failed to pass your previous tests. Traceback below:\n"
        context += state.test_results + "\n"
        context += "Analyze if your test was logically flawed, had a syntax error, or if the Coder's code was just wrong. Adjust your test if necessary."

    messages = [
        SystemMessage(content=TESTER_SYSTEM_PROMPT),
        HumanMessage(content=context)
    ]

    response: TesterOutput = structured_llm.invoke(messages)

    updates.update({
        "test_suite": response.test_code_string,
        "total_api_calls": state.total_api_calls + 1
    })
    return updates
