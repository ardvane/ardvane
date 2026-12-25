# Evaluating agents

Study notes for M1: what to measure about an agent, and why Ardvane's evals look the way they do.

## Capability vs consistency: pass@k and pass^k

An agent's run is a sample. With the same task and the same model, one run succeeds and the next fails: models are sampled, and many current models don't even accept a temperature setting. So a single run says little. Run each task **n** times and count the **c** successes.

- **pass@k: did at least one of k tries succeed?** It comes from code generation (the Codex paper), where a person can pick the working answer out of k candidates. The unbiased estimate from n ≥ k trials is `1 − C(n−c, k) / C(n, k)`. pass@k measures *capability*: can the model do this at all?
- **pass^k ("pass hat k"): did all k tries succeed?** It comes from τ-bench, a benchmark of agents serving simulated customers. The estimate is `C(c, k) / C(n, k)`. pass^k measures *reliability*: will it do this every time a real user asks?

They move in opposite directions as k grows: pass@k rises towards 1, pass^k falls. An agent that succeeds 70% of the time has pass@3 of about 97% but pass^3 of only about 34%. **For an agent that acts on someone's behalf (refunds, emails, changes to records), pass^k is the number that matters.** A customer doesn't get to pick the best of three tries.

The τ-bench authors found that even strong models that solved around half the tasks in one try kept that up across repeated tries far less often. That gap is the whole argument for measuring consistency.

## Grade what happened, not only what was said

A final answer can read well and still be wrong: "I've refunded your order" when no refund happened, or a refund paid twice. Two kinds of checks:

- **Outcome checks:** look at the effects. τ-bench compares the final state of the simulated database with the expected state. Ardvane's support-agent tests do the same: they check the refund ledger, not the reply.
- **Trajectory checks:** look at the path. Did the agent call the tools it had to (look the customer up before refunding)? Did it never call the ones it mustn't (no refund for a policy-ineligible order)? How many turns and tool calls did it take?

Text checks on the answer ("mentions the arrival date") are still useful, but they are the weakest of the three. Prefer effects and trajectory where the task allows.

## Judges: last resort, and only if calibrated

Some qualities ("is this reply polite and accurate?") can't be checked by code, so evals use a second model as a judge. Judges have known biases: they favour longer answers, answers in a particular position, and answers in their own style ("Judging LLM-as-a-judge", Zheng et al.). A judge is only trustworthy after its verdicts have been compared with human labels on the same answers, with the agreement measured. Until then, its score is a guess.

Ardvane's rule follows from this: **deterministic checks first** (effects, trajectory, text). A rubric judge is optional, and it reports its agreement with human labels before anyone relies on it.

## Regression: record once, replay forever

Live evals cost time and money and vary from run to run, so they aren't suitable for CI. A recorded run is. The engine already journals every model reply, so a journaled run *is* a fixture. A replay client answers from the journal instead of the provider, and the run must ask the same questions in the same order.

If a change to the harness alters what the model is asked (a different prompt, tool or order), the replay *diverges*, and the test says so. That's a deliberate signal: either the change was unintended, or it's time to re-record and re-measure.

In ardvane this is `eval.ReplayClient`. The recording is just a file store journal (`journal.jsonl`), with no separate format. What it pins down is the *request*: model, system prompt, every message including tool output, and the tool list. It doesn't pin down journal timestamps or the run ID, so tools should report relative facts ("delivered 5 days ago") rather than today's date if their recordings are to stay valid. A replay that passes proves the harness still drives the conversation the same way. It doesn't prove a new model would answer the same, which is what live evals are for.

## How this shapes M1

- **Scenarios:** a task, mock tools with canned answers (no real accounts), and expectations covering effects and trajectory (must call, never call, called with these arguments, at most N turns and tool calls), plus the answer text.
- **A k-trial runner** that reports success rate, pass^k and pass@k (from the estimators above), tokens, cost, turns and cache-hit rate.
- **A replay client** over the journal, for deterministic regression tests in CI.
- **A baseline** on synthetic tasks modelled on real small-business work (payments, messages, documents, issues), so every later milestone can show its numbers against it.

## Sources

- Yao et al., *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains* (2024), arXiv:2406.12045: pass^k and outcome checks against database state.
- Chen et al., *Evaluating Large Language Models Trained on Code* (2021), arXiv:2107.03374: pass@k and its unbiased estimator.
- Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023), arXiv:2306.05685: judge biases and agreement with humans.
