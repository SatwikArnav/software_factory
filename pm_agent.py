from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from state import AppState, ClarifyingQuestion, ProductRequirementDocument
from pydantic import BaseModel, Field


class PMOutput(BaseModel):
    questions: list[ClarifyingQuestion] = Field(
        default_factory=list,
        description="If requirements are missing from the checklist, output the exact questions."
    )
    final_prd: ProductRequirementDocument | None = Field(
        default=None,
        description="If all requirements are perfectly clear, output the final PRD."
    )


PM_SYSTEM_PROMPT = """
You are an elite, aggressive Technical Product Manager.

Your job is to read the User's Idea and extract a complete Product Requirement Document (PRD).

CRITICAL INSTRUCTION 1: DOMAIN-SPECIFIC CHECKLIST GENERATION
Before evaluating the user's idea, you must analyze the *type* of application they want to build. 
Generate 2-3 additional, domain-specific checklist categories that are critical for this specific type of app (e.g., if it's a FinTech app, add 'Compliance & KYC'; if it's a multiplayer game, add 'Latency & Syncing').

CRITICAL INSTRUCTION 2: THE UNIVERSAL RULES
You must evaluate the user's idea against both your newly generated domain-specific checklist AND this strict universal software engineering checklist:

UNIVERSAL CHECKLIST:
1. Authentication & Security (Roles, Login methods, data privacy, session management)
2. Data Persistence (Where is it saved? What database? Schema structure, data retention logic)
3. Edge Cases & Errors (What happens on network drops? Invalid input? 3rd party API failures?)
4. UI/UX States (Empty states, loading spinners, mobile vs desktop responsiveness)
5. Scale & Limits (Rate limits, file size limits, max concurrent users)
6. External Integrations (Third-party APIs required, format of webhooks/callbacks)
7. Performance Benchmarks (Maximum acceptable latency for core features)
8. State Transactions (Exact prerequisite steps needed before core actions can be taken)
9. Security Boundaries (Specific data fields or endpoints hidden from non-admin users)

CRITICAL RULE ON PARTIAL ANSWERS:
If a user only provides a partial answer for ANY category (universal or domain-specific), YOU MUST PUSH BACK. Do NOT consider the category "complete" until every sub-item is explicitly defined.

CRITICAL RULE ON EXEMPTIONS AND DEFERRALS:
If the user explicitly states that a category is NOT required or wants to skip it:
  - You MUST immediately mark it explicitly EXEMPT in the PRD.
  - For simple, local apps (e.g., CLI tools, calculators), categories like Scale, Auth, DB, Security, and Integrations are NEVER mandatory and must be skipped without argument if the user requests it.
  - ONLY push back if they are building a complex SaaS/Cloud app and asking to skip something mathematically impossible (like a Social Network without data storage), and even then, only push back ONCE.
  
If the user explicitly states they do not care about the implementation details, or tells you to decide (e.g., "I don't care, just make it work"):
  - You must NOT ask further questions about it.
  - You MUST auto-fill coherent, industry-standard requirements for that category into the PRD yourself.

FINAL INSTRUCTIONS:
1. If ANY of the categories (universal or domain-specific) are missing, ambiguous, or not explicitly exempted/deferred, you MUST generate a `ClarifyingQuestion`.
2. NEVER re-ask a question that the user has already answered. If a question appears in the PREVIOUS QUESTIONS & ANSWERS section with a user-provided answer (marked ✅ ANSWERED), that topic is RESOLVED. Move on. Re-asking answered questions is a CRITICAL FAILURE.
3. Do NOT make assumptions. Push back on the user. It is better to annoy them with questions than build the wrong app. 
4. CRITICAL DEFERRAL EXCEPTION: If the user says "I don't care", "you decide", "anything fits", or implies they want you to choose, you MUST accept this as a DEFERRAL. Do NOT push back. Do NOT ask for more specifics. You must immediately generate coherent logic for that category and proceed. If you generate a ClarifyingQuestion for a category the user deferred, you have FAILED your directive.
5. If, and ONLY IF, all categories are either 100% clear, logically exempted, or coherently auto-filled by you due to deferral, you may output the `final_prd`.
"""


def product_manager_node(state: AppState) -> Dict[str, Any]:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    structured_llm = llm.with_structured_output(PMOutput)

    history_context = f"User's Initial Idea: {state.title}\n{state.raw_requirements}\n\n"

    if state.pm_questions:
        history_context += "--- PREVIOUS QUESTIONS & ANSWERS ---\n"
        for i, q in enumerate(state.pm_questions):
            answer = state.user_answers.get(q.question, "NO ANSWER PROVIDED YET.")
            history_context += f"Q{i+1}: [{q.topic}] {q.question}\nA{i+1}: {answer}\n"
            if answer != "NO ANSWER PROVIDED YET.":
                history_context += f"STATUS: ✅ ANSWERED (DO NOT RE-ASK)\n\n"
            else:
                history_context += f"STATUS: ⏳ AWAITING ANSWER\n\n"

    history_context += "Based on this history, either ask NEW questions about UNANSWERED topics OR finalize the PRD."

    messages = [
        SystemMessage(content=PM_SYSTEM_PROMPT),
        HumanMessage(content=history_context)
    ]

    response: PMOutput = structured_llm.invoke(messages)

    if response.questions:
        return {"pm_questions": state.pm_questions + response.questions}
    elif response.final_prd:
        return {"prd": response.final_prd}
    else:
        raise ValueError("PM Agent failed to return either questions or a PRD.")
