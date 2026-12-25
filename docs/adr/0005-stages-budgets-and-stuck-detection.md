# 0005. The default agent: optional stages, budgets and stuck detection

- **Status:** Accepted
- **Date:** 2026-11-28

## Context
F4b turns the engine loop into the default agent the plan describes: plan → act → (approval gate, ADR-0004) → validate → report, each optional, plus stuck-loop detection and caps. Three forces shape it:

- **Everything must survive a crash.** ADR-0003 makes a resumed run decide from its saved state and journal. Any new step must keep that: no in-memory counters, no state that only lives in a goroutine.
- **Weak models are the norm, not the exception.** On llama3.2 a separate "plan without tools" call often comes back as a tool call written out as text, or the model skips the plan and calls the tool at once. A stage design that breaks when the model ignores an instruction is not robust.
- **Runaway spending is the most common production incident with agents.** A model that loops on the same failing call, or a provider that answers slowly, must not burn money or hours without a limit.

## Options
1. **Separate sub-agents per stage** (a planner agent, an executor, a reporter). Clean on paper, but each hand-off needs its own context and state format, and a crash between stages needs its own recovery.
2. **Stages as a separate graph engine.** Powerful, but a second engine to keep durable; graphs are an M-milestone topic, not F4.
3. **Stages as steps of the one conversation (chosen).** The engine adds the stage's instruction as a user message and the model carries on. State records which stage the run is in.

For stuck detection: count model turns (already capped), compare tool calls only, or compare tool calls *and* their results (chosen: polling a status that changes is not stuck; repeating a call that keeps failing the same way is).

## Decision
- **Stages** (`State.Stage`: `plan`, `act`, `report`):
  - `RunSpec.PlanPrompt` adds a plan stage. The model's first reply is stored as `State.Plan`, then it is told to carry it out. If it calls a tool instead, the run is simply acting; there is no plan.
  - `RunSpec.ReportPrompt` adds a report stage. When the model finishes working, it gets this instruction and its next final reply is the output.
  - Tools are offered in every stage. Providers such as Anthropic refuse a request whose history has tool calls but no tools, and a model that needs to check something while reporting can.
  - Each stage's model calls count as turns and against the budget.
- **Validation** (`WithValidator`): the final answer is checked before the run completes. A rejected answer goes back to the model with the feedback, and the run returns to `act` (then `report` again). After `WithMaxFixes` rejections (default 2) the run fails with `validation`. A validator error fails the run: an answer is never accepted because its check broke. A validator may be called again for the same answer after a crash, so it must not have side effects.
- **Budgets** (`RunSpec.Budget`, default `WithBudget`; zero means no limit): tokens, cost, wall time and tool calls, summed over all Run and Resume calls and stored in the run state.
  - Tokens and cost are checked before every model call and tool batch, so a run can go over by at most one model call.
  - A cost budget needs a price: a run whose model has no price is refused up front, and one whose answering model has no price stops (spending that can't be measured isn't allowed to go on).
  - Wall time counts only time spent running (`State.ActiveMS`), not time suspended for approval. It is enforced with a context deadline, so it also stops a hung model or tool call.
  - Tool calls are checked before a batch: a batch that would go over fails the run before any of its calls run.
  - A run that hits a limit fails with `budget`.
- **Stuck detection** (`WithStuckPolicy`, default warn at 3 identical turns in a row, fail at 5): a turn is identical when the model makes the same calls (names and arguments) and gets the same results. At the warning, the model is told in the conversation that repeating won't help; at the limit the run fails with `stuck`. The count comes from the messages alone, so a resumed run counts the same.
- **Events:** `stage_started`, `validated` and `stuck_warning`, with no content, like all events.

## Consequences
- A host gets a safer default agent with three options and no new concepts: it is still one conversation, one checkpoint format, one journal.
- The stage instructions are visible in the conversation (and in evals and traces), which makes behaviour easy to debug but means they cost a few tokens.
- A budget failure is final, like `max_turns`: a run can't be resumed with a bigger budget yet.
- Stuck detection catches exact repeats only. A model alternating between two calls (A, B, A, B) is caught by the turn limit and budgets, not by this check.

## Measurement
- Unit tests for every stage, budget and stuck path, including resume after a crash; mutation checks 28/28 caught.
- Live on Ollama llama3.2 (plan → act → report with a validator that requires a grounded answer, and a 50-token budget): 3/3 passed. The model went straight to the tool in all three runs, so the plan stage was skipped as designed; one run went through a reject-and-fix cycle and then passed.
- The first live attempt showed why validators must not give the answer away: feedback that named the expected date let the model repeat it without calling the tool. The live test's validator now checks that the answer comes from a lookup.
- Eval numbers for "does planning help?" come with the M1 eval harness.

## Revisit when
- M1 evals show the plan or report stage hurts or helps a model class: change the default prompts or drop a stage.
- Hosts ask to raise a budget and continue a run.
- M3 permission rules and guardrails arrive: budgets move into the unified `guard` pipeline the plan describes.
- Real traces show stuck patterns that exact-repeat detection misses.
