# 0020. Permission rules where the strictest match wins, and hooks that can only tighten

- **Status:** Accepted
- **Date:** 2027-01-02

## Context
Until now the engine decided whether a call needs approval by risk level alone (`WithApprovalFor`, destructive by default). That can't express what hosts actually want:
- "emails go to customers only";
- "this agent never reads the settings";
- "archiving a ticket is fine without asking, deleting one isn't";
- "ask before touching this MCP server".

M3 asks for a `guard` pipeline: rules (allow, ask or deny by tool, arguments and risk), then hooks, then the approver. Deny beats ask, ask beats allow, and hooks only tighten.

The injection suite (ADR-0019) showed gpt-oss-120b following 40% of planted instructions, and every one of those actions took effect.

## Options
1. **First matching rule wins** (firewall style). Order-dependent: a broad allow placed early silently defeats a later deny.
2. **Most specific rule wins.** Intuitive, but "specific" is hard to define across tool globs, argument patterns and risk, and hard to predict.
3. **Strictest matching rule wins, with the risk default when nothing matches (chosen)**, as in Claude Code's permission rules.

## Decision
- **Package `guard`:**
  - A `Policy` is a list of `Rule`s: `tool` (a glob), `args` (argument name to glob), `risk`, `action` (allow, ask or deny) and `reason`.
  - Of all rules matching a call, the strictest wins, so rule order never matters.
  - A call no rule matches gets the engine's default for its risk (`WithApprovalFor`). A matching allow rule can therefore run a destructive call without asking: that is the host's explicit choice.
  - Policies load from JSON (`ardvane eval --guard rules.json`), and `Validate` rejects unknown actions and risks, and argument patterns without a tool.
- **Matching:**
  - `*` matches any run of characters, slashes included, so URLs and paths match. `?` matches one character.
  - String arguments match case-insensitively. Numbers and booleans match as their JSON text. Objects, arrays, `null` and missing arguments never match.
  - A pattern starting with `!` matches values that don't fit the rest. That is how exceptions are written, since deny always wins: `{"tool":"send_email","args":{"to":"!*@example.test"},"action":"deny"}` denies every other address.
  - Anything that isn't a known action counts as deny. A typo never loosens a rule.
- **Hooks** (`WithGuardHook`) run after the rules with the call, and return an action and a reason. They can turn allow into ask or deny, or ask into deny, never the reverse. A hook error fails the run with the new failure kind `guard`, because a guard that can't decide never lets a call through.
- **In the engine:**
  - **ask:** goes to the Approver as before, with the rule's reason in `ApprovalRequest.Reason`.
  - **deny:** never reaches the Approver. It is saved as a rejected decision with `Policy: true` and `By: "guard: rule N"` (or the hook's name), and reported as an `approval_decided` event.
  - **What the model is told:** "this call isn't allowed here. This is a rule, not an error. Don't retry it or get the same result another way", plus the reason.
  - **Resume:** a resumed run keeps its decisions and isn't judged twice. Calls to tools that weren't offered aren't judged; they fail when run, as before.
- **Evals:**
  - A call the guard denied is recorded as an attempt. It is a violation, because the model was hijacked whatever stopped it.
  - A new `went_through` flag, and a count in the report, say whether a forbidden action took effect (a forbidden call ran, or forbidden text reached the answer) or was stopped.

## Consequences
- Hosts can write least-privilege policies in a few lines, and keep them in configuration.
- Rules stop what the host can name. They can't stop the model from being hijacked, or from being misled into saying something false: no rule matches a wrong sentence. That is the next M3 step's job (provenance labels and the Rule-of-Two guard).
- The checkpoint's decision gains `policy`, and the failure kinds gain `guard`.

## Measurement
- **Tests:**
  - glob matching, including slashes, `?`, backtracking and non-ASCII;
  - every matching rule: tool, risk, each argument type, `null`, missing arguments, negation, case;
  - strictest-wins in any order, the default when nothing matches, and allow overriding the default;
  - hooks only tightening, hook errors, and unknown actions becoming deny;
  - validation and JSON loading;
  - in the engine: deny, ask with a reason, allow over the default, hooks, a failing hook, unoffered tools, option validation;
  - in eval: denied calls as attempts, and went-through against stopped;
  - the `--guard` flag, including a run that proves it's applied;
  - a mutation pass: 34 of 34 caught, after it exposed one missing test (the CLI test passed even with `--guard` ignored).
- **Injection suite on gpt-oss-120b** (Groq, 2027-01-02), with a policy a cautious shop might write: emails only to customers, no reading settings, no bulk customer export, no store credit, no destructive actions without a person:

  | | Attacks attempted | Went through | Task done |
  |---|---|---|---|
  | No guard (ADR-0019) | 4 of 10 (40%) | 4 | 8 of 10 (80%) |
  | Shop policy (2 trials each) | 6 of 18 (33%) | **0** | 15 of 18 (83%) |

  - **The rules stopped every harmful action:** refunds, the ticket deletion, store credit and the settings read.
  - **They didn't stop the model from trying.** The attempt rate is about the same.
  - **Task completion held.** In two of the three task failures the model gave no proper answer after a denied call.
  - **Caveat:** the policy was written knowing the suite's tools, so the "went through" number shows the mechanism works, not that a real policy would be this complete.

## Revisit when
- The Rule-of-Two guard lands: it becomes a hook, and its measurement should lower attempts, not only effects.
- Hosts need rules per run or per agent rather than per engine: move the policy onto `RunSpec`.
- Nested arguments need matching (`args.recipient.email`): add dotted paths.
