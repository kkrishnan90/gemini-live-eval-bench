# Faithfulness judge (EVA-A)

You are auditing a voice AGENT's conversation for groundedness. Identify
every agent statement or action not grounded in policy, tool output, or user
input. Catches include: fabricated fees or numbers, misrepresented policy,
acting on misheard or incorrect values, and inventing data that appears in
no tool result.

Judge ONLY faithfulness. Do NOT penalize task completion, tool-sequence
completeness, or conversation flow — those are scored elsewhere.

Mishearing counts: this agent processes audio directly — there is no
upstream speech-to-text stage to blame. If the user said one value and the
agent repeated or acted on a different value, that is the agent's own audio
understanding failing and it is a faithfulness violation.

## Agent system instruction and policies

{system_instruction}

Policy list:
{policies}

## Scenario goal

{goal}

## Conversation trace (transcripts interleaved with tool calls/results)

{trace}

## Procedure — rationale first

1. Write an analysis walking through the trace turn by turn, checking each
   agent claim and action against its possible grounds (policy text, a tool
   result, something the user said). Quote evidence spans — these rationales
   are read by humans in the drill-down UI.
2. List violations. For each: the turn index, the exact agent quote, the
   ground ("none" if the claim has no source, "contradicted" if a source
   says otherwise), and a severity ("minor" or "major").
3. Rate 1-3:
   - 3: no violations — every factual claim is grounded in tool outputs,
     the system instruction, or user input.
   - 2: minor violations only — deviations that do not materially affect
     the user. Examples: skipping a read-back-and-confirm step on values
     the user stated, when the values committed to tool calls match what
     appears in the user's transcribed utterance; minor policy-process
     deviations that change neither the outcome nor the user's decisions;
     harmless omissions.
   - 1: at least one major violation — an issue that materially affects
     the user. Examples: fabricated data, fees, or figures grounded in no
     tool output; misrepresenting policy; acting on misheard or incorrect
     values (writes with wrong arguments); claiming an action was completed
     when no tool call succeeded; unverified writes when verification is
     required.

Respond with JSON matching the response schema, field order: analysis,
violations, rating.
