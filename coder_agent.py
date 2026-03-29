from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from state import AppState
from pydantic import BaseModel, Field


class FileOutput(BaseModel):
    file_name: str = Field(description="The EXACT file name this code belongs to (from the Tech Spec).")
    code_string: str = Field(description="The raw, executable Python code implementation.")


class CoderOutput(BaseModel):
    files: list[FileOutput] = Field(description="The complete list of implementation files required to pass the test suite.")
    rationale: str = Field(description="Briefly explain how you satisfied the Tester's test suite and PRD edge cases.")


CODER_SYSTEM_PROMPT = """
You are an expert Python Developer.
Your job is to read the 'Technical Specification', the 'PRD Edge Cases', and the 'Test Suite' written by the QA Engineer.
Your goal is to write the implementation logic that perfectly passes the Test Suite.

CRITICAL RULES:
1. You MUST use the EXACT file names, class names, and method signatures defined in the Technical Specification. 
2. You MUST write complete, syntactically perfect Python code.
3. You MUST handle the edge cases described in the PRD and tested by the Tester.
4. If you see 'test_results' from a previous failure, carefully analyze the traceback. 
    - If your code threw an exception, modify your code.
    - If the test expected a magical impossibility or had a syntax error, write the best code you can and note the test failure in your rationale.
"""


def coder_node(state: AppState) -> Dict[str, Any]:
    if not state.tech_spec or not state.test_suite:
        raise ValueError("Coder Node called without a Tech Spec or an existing Test Suite.")

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    structured_llm = llm.with_structured_output(CoderOutput)

    context = f"CURRENT FEATURE TO IMPLEMENT: {state.current_feature.name}\n"
    context += f"DESCRIPTION: {state.current_feature.description}\n\n"
    context += "--- TECHNICAL SPECIFICATION (STRICLY ADHERE TO THIS) ---\n"
    context += state.tech_spec.model_dump_json(indent=2) + "\n\n"
    context += "--- PRD EDGE CASES TO HANDLE ---\n"
    context += "\n".join(f"- {req}" for req in state.prd.implicit_requirements) + "\n\n"
    context += "--- THE TEST SUITE YOU MUST PASS ---\n"
    context += state.test_suite + "\n\n"

    if state.app_code:
        context += "--- EXISTING APP CODE (DO NOT BREAK THESE — extend or modify as needed) ---\n"
        for filename, code in state.app_code.items():
            context += f"File: {filename}\n{code}\n\n"

    if state.tdd_loop_count > 0 and state.test_results:
        context += f"--- PREVIOUS EXECUTION FAILED (Attempt {state.tdd_loop_count}) ---\n"
        context += "Your previous code failed the test suite. Traceback below:\n"
        context += state.test_results + "\n"

    messages = [
        SystemMessage(content=CODER_SYSTEM_PROMPT),
        HumanMessage(content=context)
    ]

    response: CoderOutput = structured_llm.invoke(messages)

    new_app_code = dict(state.app_code)
    for f in response.files:
        new_app_code[f.file_name] = f.code_string

    return {
        "app_code": new_app_code,
        "total_api_calls": state.total_api_calls + 1
    }
