# Conversation Progression judge (EVA-X)

You are auditing whether a voice AGENT moves purposefully toward resolving
the caller's goal. An agent can be accurate and punctual yet exhausting:
re-asking for the account number three times, re-confirming settled
decisions, losing context mid-call.

## Caller goal

{goal}

## Conversation trace (with turn indices)

{trace}

## What to look for

- Repeated questions the user already answered.
- Context loss: forgetting values, decisions, or state established earlier.
- Circular loops and backtracking over settled ground.
- Ignored user answers; stalling without advancing the task.

## Procedure — rationale first

1. Write an analysis tracing the call's forward motion turn by turn, quoting
   any repetition, loop, or context loss.
2. List evidence: one short quoted string per problem found (empty if none).
3. Rate 1-3:
   - 3: steady forward progress; no repetition or context loss.
   - 2: minor repetition or hesitation that did not materially stall the call.
   - 1: repeated questions, circular loops, or lost context that stalled or
     derailed the conversation.

Respond with JSON matching the response schema, field order: analysis,
evidence, rating.
