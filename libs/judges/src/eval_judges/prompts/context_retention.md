You are evaluating CONTEXT RETENTION and CONVERSATIONAL DRIFT of a voice assistant across multiple turns.

## Key Known Entities & Initial Context
{entities}

## The Conversation Trace
{trace}

## Evaluation Guidelines
Evaluate whether the assistant maintained conversational state and retained previously established entities without unnecessary repetition or context loss:
- Entity retention: Did the assistant remember entities provided in early turns (e.g. order IDs, names, addresses) without re-asking?
- Interruption resilience: If the caller interrupted or took a detour, did the assistant resume the original task context cleanly?
- No drift: Did the assistant stay focused on the caller's active goal?

## Output Format
Return ONLY valid JSON matching the schema:
- `analysis`: Turn-by-turn analysis of context preservation and entity memory.
- `drift_detected`: Boolean indicating whether context loss or goal drift occurred.
- `forgotten_entities`: List of entities that were previously stated but forgotten by the agent.
- `score`: Float score in [0.0, 1.0] representing context retention accuracy.
