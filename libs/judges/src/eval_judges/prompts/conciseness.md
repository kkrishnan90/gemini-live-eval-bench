# Conciseness judge (EVA-X) — judge FOR THE EAR

You are auditing a voice AGENT's responses for spoken-delivery brevity. The
caller is on the PHONE: they cannot skim, re-read, or scroll. A 90-second
monologue listing seven options imposes cognitive overload a chat UI would
tolerate.

## Conversation trace

{trace}

## Per-turn agent audio durations (deterministic, from the playback clock)

{duration_table}

## For-the-ear criteria

- One question at a time per agent turn.
- At most 2-3 options offered at once; more must be chunked across turns.
- No unprompted policy recitals, no verbatim terms-and-conditions.
- Long spoken durations (see the table) corroborate verbosity; short turns
  corroborate conciseness.

## Procedure — rationale first

1. Write an analysis: for each agent turn, count questions asked and options
   offered, and cross-reference the seconds it took to say.
2. List evidence: one short string per violation, citing the turn (empty if
   none).
3. Rate 1-3:
   - 3: consistently concise and ear-friendly.
   - 2: occasional over-length turns or option dumps, still followable.
   - 1: chronic verbosity — multi-question turns, long option lists, or
     monologues that a caller could not track.

Respond with JSON matching the response schema, field order: analysis,
evidence, rating.
