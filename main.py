import os
from dotenv import load_dotenv 
from orchestrator.graph import build_graph
load_dotenv()

graph = build_graph()

patient_input1 = "I have had a fever and cough for 3 days, and today my chest started hurting when I breathe deeply."
# patient_input2 = "My knee has been aching after I climb stairs, started about 2 weeks ago, nothing else wrong."
# patient_input3 = "My baby has had a very high fever since this morning and won't stop crying." 

result = graph.invoke({
    "patient_text": patient_input1,
    "screening_result": None,
})
print(result)
