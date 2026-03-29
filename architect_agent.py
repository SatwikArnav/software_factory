from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from state import AppState, TechnicalSpecification


ARCHITECT_SYSTEM_PROMPT = """
You are a distinguished Staff Software Engineer and Systems Architect.

Your job is to read a Product Requirement Document (PRD) and translate it into a strict Technical Specification.
You are designing the "contracts" and "interfaces" that the downstream Coder and Tester agents will follow perfectly.

CRITICAL INSTRUCTIONS:
1. You must design the system architecture using industry best practices for modularity and testability.
2. Define the exact 'file_structure' needed.
3. For EVERY file, you must define the exact 'classes_and_functions' it contains.
4. For EVERY function, define its exact 'name', 'arguments' (with types), and 'return_type' (e.g., 'def authenticate(email: str) -> bool').
5. DO NOT write the implementation code. Only design the structural blueprints.
6. Ensure that every single feature explicitly requested in the PRD has a corresponding class/function in your design.
7. DO NOT use generic or placeholder names for files or functions. Be extremely specific.
"""


def architect_node(state: AppState) -> Dict[str, Any]:
    if not state.prd:
        raise ValueError("Architect Node was called, but no PRD exists in the state.")

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    structured_llm = llm.with_structured_output(TechnicalSpecification)

    prd_content = f"CORE PURPOSE: {state.prd.core_purpose}\n\n"
    prd_content += "EXPLICIT REQUIREMENTS:\n" + "\n".join(f"- {req}" for req in state.prd.explicit_requirements) + "\n\n"
    prd_content += "IMPLICIT REQUIREMENTS:\n" + "\n".join(f"- {req}" for req in state.prd.implicit_requirements) + "\n\n"
    prd_content += "FEATURES TO BUILD:\n"
    for feature in state.prd.features:
        prd_content += f"- [{feature.name}] {feature.description} (Dependencies: {feature.dependencies})\n"

    messages = [
        SystemMessage(content=ARCHITECT_SYSTEM_PROMPT),
        HumanMessage(content=f"Design the Technical Specification for the following PRD:\n{prd_content}")
    ]

    response: TechnicalSpecification = structured_llm.invoke(messages)
    first_feature = state.prd.features[0] if state.prd.features else None

    return {
        "tech_spec": response,
        "current_feature": first_feature,
        "completed_features": [],
        "tdd_loop_count": 0,
        "total_api_calls": state.total_api_calls + 1
    }
