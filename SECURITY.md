# Security policy

harnesscore runs model-directed actions, so security reports are taken seriously.

## Reporting a vulnerability

**Please do not open a public issue.** Once the repository is public, use GitHub's private vulnerability reporting ("Report a vulnerability" on the Security tab). Until then, contact the maintainers directly.

Please include the affected version or commit, a description, and steps to reproduce. We will acknowledge reports as quickly as we can and coordinate a fix and disclosure with you.

## In scope

Examples of issues we especially want to hear about:

- sandbox escapes (filesystem, network, process limits, persistence outside the sandbox)
- secrets reaching model context, events, traces, journals or logs
- bypasses of permission rules, approvals or guardrails
- prompt-injection paths that lead to unapproved state changes or data leaving the machine
- tool-definition tampering ("rug pull") that isn't detected

## Supported versions

None yet: harnesscore is pre-alpha. Supported versions will be listed here from v0.1.0.
