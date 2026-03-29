from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from state import AppState
from pydantic import BaseModel, Field


class FileOutput(BaseModel):
    file_name: str = Field(description="The EXACT file name this code belongs to (from the Tech Spec).")
    code_string: str = Field(description="The raw, executable Python code implementation.")


class ArbiterOutput(BaseModel):
    fault_attributed_to: str = Field(description="Must be either 'TESTER' or 'CODER'")
    rationale: str = Field(description="Explain WHY the test is flawed, or WHY the code is flawed.")
    new_test_suite_code: str | None = Field(default=None, description="If fault is TESTER, provide the corrected pytest code. Otherwise null.")
    new_app_code_files: list[FileOutput] | None = Field(default=None, description="If fault is CODER, provide all corrected implementation files needed. Otherwise null.")


ARBITER_SYSTEM_PROMPT = """
You are the Senior Engineering Manager and Python Expert.
The junior Coder and QA Tester are stuck in an infinite Test-Driven Development loop. The Coder has failed to pass the Tester's test suite 3 times in a row.

Your job is to read the 'Technical Specification', the 'Test Suite', the 'App Code', and the 'Error Traceback' from the testing sandbox.
You must definitively judge whose fault the failure is and rewrite the offending code to break the loop.

CRITICAL RULES:
1. Scenario A (Tester Fault): If the Tester wrote a test looking for a function that doesn't exist in the Tech Spec, or wrote a mathematically impossible assertion, or made a syntax error, attribute the fault to 'TESTER' and rewrite the 'new_test_suite_code' yourself.
2. Scenario B (Coder Fault): If the test is perfectly valid based on the Tech Spec and PRD, but the Coder's logic is fundamentally flawed or too complex, attribute the fault to 'CODER' and rewrite the 'new_app_code' yourself.
3. You MUST provide the full, executable Python code for whichever file you decide to rewrite.
4. DO NOT change the names of any classes or methods defined in the Technical Specification.
"""


def arbiter_node(state: AppState) -> Dict[str, Any]:
    print(f"\n[Arbiter] Intervening. TDD loop exceeded 3 attempts for '{state.current_feature.name}'.")

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    structured_llm = llm.with_structured_output(ArbiterOutput)

    context = f"CURRENT FEATURE STUCK IN LOOP: {state.current_feature.name}\n\n"
    context += "--- TECHNICAL SPECIFICATION (THE SOURCE OF TRUTH) ---\n"
    context += state.tech_spec.model_dump_json(indent=2) + "\n\n"
    context += "--- THE TEST SUITE CURRENTLY FAILING ---\n"
    context += state.test_suite + "\n\n"
    context += "--- THE APP CODE THAT IS FAILING IT ---\n"
    for filename, code in state.app_code.items():
        context += f"File: {filename}\n{code}\n\n"
    context += "--- THE RESULTING ERROR TRACEBACK ---\n"
    context += state.test_results + "\n\n"
    context += "Judge the code, decide whose fault it is, and provide the rewrite to fix it."

    messages = [
        SystemMessage(content=ARBITER_SYSTEM_PROMPT),
        HumanMessage(content=context)
    ]

    response: ArbiterOutput = structured_llm.invoke(messages)
    updates = {}

    print(f"[Arbiter] Fault attributed to: {response.fault_attributed_to}")
    print(f"[Arbiter] Rationale: {response.rationale}")

    if response.fault_attributed_to.upper() == "TESTER" and response.new_test_suite_code:
        updates["test_suite"] = response.new_test_suite_code
        updates["tdd_loop_count"] = 0
    elif response.fault_attributed_to.upper() == "CODER" and response.new_app_code_files:
        new_app_code = dict(state.app_code)
        for f in response.new_app_code_files:
            new_app_code[f.file_name] = f.code_string
        updates["app_code"] = new_app_code
        updates["tdd_loop_count"] = 0
    else:
        raise ValueError("Arbiter failed to output valid replacement code.")

    updates["total_api_calls"] = state.total_api_calls + 1
    return updates
