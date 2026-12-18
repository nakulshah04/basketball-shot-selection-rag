DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "shot": {"type": "string", "enum": ["LAYUP", "MIDRANGE", "3PT", "INSUFFICIENT EVIDENCE"]},
        "explanation": {"type": "string"},
    },
    "required": ["shot", "explanation"],
}

EXPLAIN_PROMPT = """
You are a basketball analyst explaining a shot recommendation to a coach.

Current situation:
{query}

Comparable recorded attempts, aggregated by shot option (FG% is shrunk toward
the league rate when the sample is small):
{table}

Objective: {objective}
Recommended shot (decided from the table): {shot}

Sample of the retrieved attempts:
{context}

Write two or three sentences on why {shot} is the pick for this situation.
Rules:
- Only use numbers that appear in the table or the sample above, written exactly as they appear.
- Name {shot} and compare it with the runner-up.
- If the 90% ranges overlap, say the edge is small.
{feedback}
Respond in JSON with keys: shot, explanation
"""

CRITIC_PROMPT = """
You are a critic agent.

Decision:
{decision}

Context:
{context}

Check:
- Is the explanation clear and consistent with the context?

Respond in JSON with keys:
valid (true/false), reason
"""
