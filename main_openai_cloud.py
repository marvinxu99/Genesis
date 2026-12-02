
from openai import OpenAI

client = OpenAI()

referral = """
Patient requests outpatient physiotherapy
following a recent spinal cord injury.
No referral date or functional assessment
is provided.
"""

response = client.responses.create(
    model="gpt-6.2-astra",
    instructions="""
    You are an outpatient referral information
    assistant. Analyze the referral and identify:
    1. Requested service
    2. Stated clinical context
    3. Missing information
    4. Whether urgency can be determined

    Do not invent patient information or make
    a clinical triage decision.
    """,
    input=referral
)

print(response.output_text)
