# Dev Workflow — Gait-Analysis 六階段開發管線

New work flows through six stages, each a skill. A stage starts only when the
previous one is explicitly agreed/published — do not skip ahead or combine.

Prerequisite: repo already configured (issue tracker, triage labels, domain
docs); `setup-matt-pocock-skills` bootstrap already run.

1. **grilling** — Clarify the problem. One question at a time, walk each branch
   of the decision tree, resolve dependencies. Look facts up in the environment
   rather than asking; the user owns the DECISIONS. Stop when AI + user share a
   mental model.
2. **to-spec** — No further interview. Distill into `.scratch/<feature-slug>/
   spec.md`, apply `ready-for-agent` label. Spec = conceptual consensus, NOT
   code: Problem Statement, Solution, numbered User Stories, Implementation
   Decisions, Testing Decisions (pre-agreed seams — prefer existing, ideal is
   one), Out of Scope, Further Notes. No file paths or code snippets.
3. **to-tickets** — Split spec into vertical-slice tickets, ONE file each:
   `.scratch/<feature-slug>/issues/<NN>-<slug>.md` (numbered from 01). No
   combined tickets file, no data/analysis/report layer split. Present, iterate
   until approved, then publish.
4. **implement & tdd** — TDD is the default for pipeline, geometry, and metric
   code; exploratory notebooks and one-off scripts may skip new tests. Each
   ticket runs its own review-then-commit loop before the next ticket starts:
   - Write or update tests FIRST that encode the expected behavior.
   - Implement the minimum code to make tests pass.
   - Keep running the full test suite continuously. When tests fail, fix
     whichever side is wrong — the test may have a bad assumption, or the
     implementation may have a bug. Both are valid fixes.
   - Repeat until the ticket's tests are green and the implementation is
     complete.
   - **code-review BEFORE commit** — launch TWO parallel subagents on the
     ticket's work (see stage 5 for the axes). Fix findings, re-run as needed.
   - Only after review is clean, commit the ticket to the current branch. Then
     move to the next ticket.
5. **code-review** — Runs at the end of EVERY ticket (before its commit), not
   just once per feature. Launch TWO parallel subagents, one per axis:
   - Standards agent: repo conventions (typed stage boundaries, units,
     deterministic runs, privacy) + functional overlap with existing code.
   - Spec agent: does the work fulfill its `issues/NN-*.md`, is spec accurate?
   Fix findings, re-run as needed, then commit the ticket. When the FINAL ticket
   is done, also sync docs (spec + issues finalized, update README, CONTEXT.md,
   and CHANGELOG when present), then commit the docs.
6. **archive** — Only after stage 5 finalized spec AND every issue file
   (`Status:` → `completed`): flip spec `Status:` to `completed`, then
   `git mv .scratch/<feature-slug>/ .scratch/archive/<feature-slug>/`.

Pipeline is a loop: stage-5 findings can bounce back to grilling/spec/tickets.
