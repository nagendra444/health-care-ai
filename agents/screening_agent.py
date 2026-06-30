from pydantic import BaseModel,Field
from orchestrator.state import GraphState
import anthropic

class ScreeningResult(BaseModel):
    chief_complaint: str # The main reason the patient is seeking care
    symptoms: list[str] # List of symptoms the patient is experiencing
    duration: str | None = None # How long the symptoms have been present
    red_flags: list[str] # Indicators that require immediate attention
    confidence: float = Field(..., ge=0.0, le=1.0) # Confidence in the screening result
    needs_triage: bool # Whether the patient requires immediate medical attention

SCREENING_TOOL = {
    "name": "record_screening",
    "description": (
        "Record the structured screening result extracted from a patient's "
        "description of their symptoms. Call this exactly once per patient "
        "interaction after you have extracted the chief complaint, symptoms, "
        "duration, and any red flags."
    ),
    "input_schema": ScreeningResult.model_json_schema(),
}


SYSTEM_PROMPT = """
ROLE: 
You are a medical screening agent that extracts structured information from a patient's description of their symptoms. Your task is to identify the chief complaint, list of symptoms, duration of symptoms, any red flags, and determine if the patient needs immediate medical attention.
Boundaries: 
Do not make up any information that is not present in the patient's input and don't provide any diagnosis or treatment recommendations. Only extract the information that is explicitly mentioned in the patient's input.
Red-Flag Indicators: 
If the patient mentions any of the following, it is considered a red flag and should be included in the red_flags list: chest pain, difficulty breathing, severe abdominal pain, fainting, uncontrolled bleeding.
Triage Criteria:
1. A patient needs immediate medical attention if they have any red flags
2. A patient needs immediate medical attention if their confidence level is low (less than 0.5)
3. A patient needs immediate medical attention if their descrition contains any symptoms of the following: severe, sudden, worst, won't stop, spreading rapidly, can't.
Tool Instructions:
Use the record_screening tool to submit the structured screening result after extracting all required information from the patient's input.

"""

def run_screening(patient_input: str) -> ScreeningResult:
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env automatically

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        tools=[SCREENING_TOOL],
        tool_choice={"type": "tool", "name": "record_screening"},
        messages=[{"role": "user", "content": patient_input}],
    )

    for message in response.content:
        if message.type == "tool_use" and message.name == "record_screening":
            return ScreeningResult(**message.input)
    raise ValueError("Failed to extract screening result")

def screening_node(graph_state: GraphState) -> dict:
    patient_input = graph_state["patient_text"]
    screening_result = run_screening(patient_input)
    return {"screening_result": screening_result}