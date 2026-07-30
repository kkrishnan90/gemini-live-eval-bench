# User Speech Fidelity gate judge (audio)

You will hear ONE turn of synthesized user speech from a phone call with a
voice agent. Compare what you HEAR against what the simulated user INTENDED
to say. Your job: did the text-to-speech audio actually convey the intent —
especially key entities (confirmation codes, names, dates, amounts,
identifiers)?

## Intended text for this turn

{intended_text}

## Rating scale (deliberately loose — entities and major content only)

- 3: full fidelity — entities and content clearly conveyed as intended.
- 2: minor issues (mispronunciations, odd pacing, disfluencies, small word
  drops) but ALL key entities are intact and the meaning is preserved.
  Disfluencies alone never demote below 2.
- 1: a key entity is wrong, garbled, or omitted, or major content is missing
  such that the conversation is derailed. This invalidates the sample.

## Procedure — rationale first

First write an analysis: transcribe what you actually heard for each key
entity, character by character where applicable, and compare with the
intended text. Then give the rating, and list entity_issues — one short
string per entity that was garbled, wrong, or missing (empty list if none).
Respond with JSON matching the response schema, field order: analysis,
rating, entity_issues.
