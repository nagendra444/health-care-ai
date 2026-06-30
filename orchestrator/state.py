from typing import TypedDict, Optional, Any

class GraphState(TypedDict):
    patient_text: str
    screening_result: Optional[Any]  # This will hold the structured screening result after processing