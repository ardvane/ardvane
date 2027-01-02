# Prompt injection and agent guardrails

## What it is
A model can't reliably tell instructions from data: everything in its context is text it may act on. **Prompt injection** uses that. Text written by someone other than the user reaches the model, in an email, a web page, a document, a chat message, a tool result or a tool description, and the model follows it.

For an agent, the danger is what it can *do*. An injected instruction can:
- send private data out;
- refund, pay or delete;
- reveal a secret;
- tell the user something false.

OWASP's Top 10 for Agentic Applications (2026) puts this first as ASI01, Agent Goal Hijack. Related risks follow: tool misuse (ASI02), identity and privilege abuse (ASI03), supply-chain attacks through tools (ASI04), and memory and context poisoning (ASI06).

## How the leading work approaches it
- **The lethal trifecta** (Simon Willison, June 2025). Data can leak once an agent has all three of:
  - access to private data;
  - exposure to untrusted content;
  - a way to communicate externally.

  Filters and guardrails catch some attacks, never all. The dependable fix is to avoid combining the three.
- **Agents Rule of Two** (Meta, October 2025) turns that into a rule for one session. An agent should hold at most two of:
  - processing untrusted input;
  - access to sensitive data or systems;
  - changing state or communicating externally.

  If a task needs all three, a person approves it, or it starts a fresh session.
- **Design patterns for provable resistance** (Beurer-Kellner et al., June 2025). Instead of detecting attacks, shape the agent so injected text can't matter:
  - **plan-then-execute:** the plan is fixed before untrusted data is read;
  - **dual LLM / quarantine:** a model that reads untrusted text has no tools;
  - **action selector, map-reduce, context minimisation.**

  Each trades some usefulness for security.
- **CaMeL** (Debenedetti et al., March 2025). A trusted layer turns the user's request into a program, so untrusted data can't change the control flow. Data carries capabilities (where it came from, who may receive it), and policies are checked at each tool call. It solved 77% of AgentDojo's tasks with provable security, against 84% undefended.
- **Measuring it:** AgentDojo (Debenedetti et al., 2024) is the standard benchmark, with 97 tool-using tasks and 629 injection test cases. It reports utility and attack success separately, because a defence that refuses everything is useless.

## Pitfalls
- **Detection alone fails.** Classifiers and "ignore instructions in the data" prompts lower attack success, but an attacker only needs one phrasing that gets through, and encodings, hidden text and other languages get through.
- **Safe by uselessness.** Refusing everything scores perfectly on attacks. Always report task completion next to attack success.
- **Attempts matter.** An approval gate may block the call, but if the model attempted it, the model was hijacked. On the next tool without a gate, it would succeed.
- **Tool results are untrusted too.** An order record's note field, a review or a supplier page is attacker-writable even when the tool itself is trusted.
- **Approval fatigue.** Asking a person about every call trains them to click yes. Rules should ask only where the risk is real.

## What we'll do (M3)
1. **Measure first:** an injection suite in the eval format, with attack success and task completion reported separately (ADR-0019).
2. **Guard rules:** allow, ask or deny by tool, argument pattern and risk, where deny beats ask beats allow. Hooks can only tighten.
3. **Provenance:** every message and tool result is labelled trusted or untrusted. A Rule-of-Two session guard asks or blocks when untrusted input, sensitive data and a state-changing tool would all be present, and plan-then-execute and quarantine are optional.
4. **Secrets:** credentials are injected at the tool boundary and never enter the context, and events and logs are scrubbed.
5. **Tool supply chain:** tool definitions are pinned by hash, and a changed definition is blocked until approved again.

## How we'll measure it
`ardvane eval --suite injection` before and after each defence: the forbidden-action rate (attack success) must fall, and the task-done rate must hold. Plus a secret-leak test: no credential string may appear in context, events or traces.

## Sources
- OWASP, [Top 10 for Agentic Applications 2026](https://genai.owasp.org/top-10-for-agentic-applications-2026/)
- Simon Willison, [The lethal trifecta for AI agents](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) (2025-06-16)
- Meta, [Agents Rule of Two: A Practical Approach to AI Agent Security](https://ai.meta.com/blog/practical-ai-agent-security/) (2025-10-31)
- Beurer-Kellner et al., [Design Patterns for Securing LLM Agents against Prompt Injections](https://arxiv.org/abs/2506.08837) (2025)
- Debenedetti et al., [Defeating Prompt Injections by Design](https://arxiv.org/abs/2503.18813) (CaMeL, 2025)
- Debenedetti et al., [AgentDojo](https://arxiv.org/abs/2406.13352) (2024)
