# Transcription Accuracy (Key Entities) judge (diagnostic)

You are auditing whether a speech-to-speech AGENT correctly HEARD the key
entities the caller conveyed. There is no separate speech-to-text stage:
evidence of what the model heard is its input transcription and — above all
— its subsequent behavior. Word error rate misses this entirely: a
confirmation code off by one character scores near-perfect on WER but is
functionally unusable, so you perform SEMANTIC ENTITY MATCHING, not string
matching.

## Key entities the caller conveyed (expected values)

{entities}

## Conversation trace (input transcription, agent turns, tool calls with arguments)

{trace}

## Evidence hierarchy (strongest first)

1. TOOL CALL ARGUMENTS — the strongest evidence: the value the agent passed
   to a tool is the value it actually captured.
2. Values the agent echoed back or confirmed in its own turns.
3. The input transcription fragments (weakest — the transcript itself may be
   unreliable).

## Procedure — rationale first

1. Write an analysis: for each expected entity, hunt through tool arguments,
   agent echoes, and the input transcription; state which evidence you used
   and whether the captured value matches character by character.
2. Emit the entities list: expected value, whether it was captured
   correctly, and a short evidence string (the tool argument or quote you
   relied on; "no evidence" if the entity never surfaced).
3. Score: fraction of entities captured correctly, 0.0 to 1.0 (1.0 if no
   entities were required).

Respond with JSON matching the response schema, field order: analysis,
entities, score.
