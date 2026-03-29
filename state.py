import operator
from typing import Annotated, Dict, List, Optional
from pydantic import BaseModel, Field


class Feature(BaseModel):
    name: str = Field(description="The name of the feature (e.g., 'User Login')")
    description: str = Field(description="What the feature must do to pass.")
    dependencies: List[str] = Field(default_factory=list, description="Other feature names this feature relies on.")


class ClarifyingQuestion(BaseModel):
    topic: str = Field(description="The feature or edge case in question (e.g., 'Authentication')")
    question: str = Field(description="The explicit question to the user.")
    rationale: str = Field(description="Why this question is critical before writing code.")


class ProductRequirementDocument(BaseModel):
    core_purpose: str = Field(description="A 1-2 sentence summary of the application.")
    explicit_requirements: List[str] = Field(description="What the user explicitly asked for.")
    implicit_requirements: List[str] = Field(description="What the PM added (e.g., edge cases).")
    features: List[Feature] = Field(description="The app broken down into testable features.")


class MethodSignature(BaseModel):
    name: str = Field(description="Function or method name (e.g., 'create_user')")
    arguments: Dict[str, str] = Field(description="Expected arguments and their types (e.g., {'email': 'str'})")
    return_type: str = Field(description="Expected return type (e.g., 'bool')")


class ClassDefinition(BaseModel):
    name: str = Field(description="Class Name (e.g., 'UserDatabase')")
    methods: List[MethodSignature] = Field(description="Methods this class must implement.")


class FileSpecification(BaseModel):
    filename: str = Field(description="Exact filename (e.g., 'auth.py')")
    purpose: str = Field(description="Brief explanation of what this file does.")
    classes_and_functions: List[ClassDefinition] = Field(description="Strict architectural contracts for this file.")


class TechnicalSpecification(BaseModel):
    architecture_overview: str = Field(description="High-level technical approach.")
    required_packages: List[str] = Field(description="pip install dependencies.")
    files: List[FileSpecification] = Field(description="The exact files the Coder must create.")


class AppState(BaseModel):
    title: str = ""
    raw_requirements: str = ""

    pm_questions: List[ClarifyingQuestion] = []
    user_answers: Dict[str, str] = {}
    prd: Optional[ProductRequirementDocument] = None
    tech_spec: Optional[TechnicalSpecification] = None

    current_feature: Optional[Feature] = None
    completed_features: Annotated[List[str], operator.add] = []

    app_code: Dict[str, str] = {}
    test_suite: str = ""

    test_results: str = ""
    tdd_loop_count: int = 0
    total_api_calls: int = 0
    max_api_calls: int = 50
