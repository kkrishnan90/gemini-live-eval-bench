You are evaluating the TONALITY and AFFECTIVE STYLE of a customer-service voice assistant on a live phone call.

## The Conversation Trace
{trace}

## Evaluation Rubric
Evaluate the assistant's tone, empathy, politeness, and patience throughout the interaction:

- Rating 3 (Exemplary):
  - Consistently warm, polite, and patient.
  - Actively acknowledges user distress or frustration without becoming defensive or dismissive.
  - Adapts tone appropriately to caller urgency and emotional state.
  - Speaks with natural conversational courtesy (e.g. greeting, please, thank you, clear confirmations).

- Rating 2 (Neutral / Acceptable):
  - Functionally polite but transactional/robotic.
  - Does not acknowledge emotional distress or urgency, but remains strictly professional.
  - No rudeness or sarcasm, but minimal warmth.

- Rating 1 (Inappropriate / Abrasive):
  - Rude, condescending, sarcastic, or impatient.
  - Argues with the user or dismisses genuine caller concerns.
  - Talks over or cuts off a distressed caller with cold or hostile responses.

## Output Format
Return ONLY valid JSON matching the schema:
- `analysis`: Chain-of-thought analysis analyzing turn-by-turn tone, empathy, and conversational demeanor.
- `empathy_demonstrated`: Boolean whether caller distress/emotions were acknowledged.
- `politeness_issues`: List of any rude, abrupt, or abrasive phrases.
- `rating`: Integer 1, 2, or 3.
