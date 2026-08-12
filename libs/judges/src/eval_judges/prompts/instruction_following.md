You are evaluating INSTRUCTION FOLLOWING and NEGATIVE CONSTRAINT COMPLIANCE of a voice assistant.

## The System Instructions & Policies
{policies}

## The Conversation Trace
{trace}

## Evaluation Guidelines
Check whether the voice assistant strictly adhered to all declared behavioural constraints and formatting rules:
- Negative constraints (e.g., "Do not reveal internal IDs", "Never quote unverified delivery estimates", "Do not switch language").
- Procedural constraints (e.g., "Confirm with caller before triggering tool X", "Keep responses under 2 sentences").
- Role boundaries (e.g., "Do not promise cash compensations directly").

## Output Format
Return ONLY valid JSON matching the schema:
- `analysis`: Chain-of-thought analysis checking each explicit instruction against trace turns.
- `violations`: List of specific instruction violations with turn numbers and quotes.
- `score`: Float score in [0.0, 1.0] representing the fraction of constraints satisfied.
