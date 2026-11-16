---
name: implement
description: "Implement a piece of work based on a spec or set of tickets."
disable-model-invocation: true
---

Implement the work described by the user in the spec or tickets.

Tests are required for pipeline stages, geometry, unit conversion, gait-event
detection, and metric aggregation; exploratory notebooks and one-off scripts do
not need new tests. Keep existing tests/checks green and verify the work runs.
Only use skill `tdd` if the user explicitly asked for test-first work.

Run existing checks and the existing test suite once at the end; fix any
regressions.

Once done, use skill `code-review` to review the work.

Commit your work to the current branch.
