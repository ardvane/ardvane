# 0009. Rename the project to Ardvane

- **Status:** Accepted
- **Date:** 2026-12-25

## Context
The project was called "harnesscore" until v0.1.0. A check before going public found two problems with that name:

- **Trademark risk.** Harness Inc. holds US registrations for HARNESS covering developer software (Classes 9 and 42). In June 2026 it filed AGENT HARNESS, which is exactly this project's category, and its trademark guidelines treat names like "HARNESS Tools" or "HARNESS Software" as too similar. "harnesscore" follows that pattern.
- **A crowded name.** Several agent projects on GitHub are already called harness-core or HarnessCore.

Renaming is cheap before the first public release and expensive after: the module path, the command, the project folder and the environment variables would all change for users.

## Options
- **Keep "harnesscore".** It risks a dispute and doesn't stand out.
- **A real word.** Most fitting words are already used by agent tools: pawl, detent, windlass, keelson, tether and others were all taken in this space.
- **An invented name that is free everywhere (chosen).** 16 invented names were checked. Ardvane and Strovell were free as a GitHub organisation, unused in software on the web, and absent from the trademark aggregators searched.

## Decision
The project is **Ardvane** ("ard", steady, plus "vane", which points the way).
- Module `github.com/ardvane/ardvane`, root package `ardvane`.
- Command `ardvane`; project folder `.ardvane/`.
- Environment variables `ARDVANE_*`.
- MCP `_meta` key `ardvane/idempotency-key`; Anthropic fallback call-ID prefix `toolu_av_`.
- Copyright "The Ardvane Authors".

ADRs 0001–0008 were written under the old name and now read "ardvane"; their decisions are unchanged.

## Consequences
- **Nothing shipped under the old name,** because the repository was private, so no user has to migrate.
- **The GitHub organisation and repository are renamed** to `ardvane/ardvane`, and GitHub redirects the old URLs.
- **The web and aggregator checks are not a legal clearance.** A USPTO search, or a trademark attorney, before investing in the brand is still worthwhile.

## Measurement
n/a (naming decision).

## Revisit when
- A trademark objection arrives, or a conflicting registration is found.
