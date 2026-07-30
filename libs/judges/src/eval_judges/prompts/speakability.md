# Speakability judge (diagnostic)

You are auditing the AGENT's language (its output transcription) for
SAYABILITY: is every agent utterance something a human voice can naturally
speak aloud? This is a speech agent — text artifacts leak into audio as
gibberish.

## Agent output transcription

{transcript}

## Unspeakable patterns to flag

- URLs read verbatim (https, slashes, query strings).
- Markdown or formatting artifacts: asterisks, backticks, bullet syntax,
  numbered-list markers pronounced literally, header hashes.
- Raw identifiers/paths/JSON fragments dumped into speech.
- Tables or column layouts narrated cell by cell.
- Anything else a human agent would never say aloud.

## Procedure — rationale first

1. Write an analysis scanning each agent utterance for the patterns above,
   quoting offenders.
2. List evidence: one short quoted string per unspeakable fragment (empty if
   none).
3. Rate 0 or 1: 1 if everything is sayable; 0 if ANY unspeakable artifact
   appears.

Respond with JSON matching the response schema, field order: analysis,
evidence, rating.
