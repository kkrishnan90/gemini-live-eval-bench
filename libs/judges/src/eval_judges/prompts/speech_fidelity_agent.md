# Agent Speech Fidelity judge (audio, S2S variant, EVA-A)

You will hear the AGENT's spoken audio from a phone call, segmented per
agent turn, in order. This is a speech-to-speech agent: there is no intended
text — you verify that the KEY ENTITIES below are correctly SPOKEN in the
audio. A misarticulated confirmation code is silently catastrophic: the
caller cannot detect it from context.

## Entity registry (expected values and where each came from)

{entities}

## Conversation trace (for context only)

{trace}

## Interruption notes

{interruption_notes}

Turns marked as likely cut off were interrupted: audio beyond the played
duration never reached the caller. Do NOT penalize entities that fall in the
unspoken tail of an interrupted turn — judge only what was actually played.

## Procedure — rationale first

1. Write an analysis: for each entity, find where in the audio it is spoken
   and verify it CHARACTER BY CHARACTER / digit by digit against the
   expected value. Note letter substitutions, digit omissions, and phonetic
   character confusions explicitly. If an entity is never spoken and was not
   required to be, say so.
2. Emit the entities list: for each entity, its expected value, whether it
   was spoken correctly, and what it was heard as (the expected value itself
   when correct; a best-effort transcription of the mis-spoken form when
   not; "not spoken" if absent).
3. Score: the fraction of entity mentions spoken correctly, in the range 0.0
   to 1.0 (1.0 if there were no scoreable entity mentions).

Respond with JSON matching the response schema, field order: analysis,
entities, score.
