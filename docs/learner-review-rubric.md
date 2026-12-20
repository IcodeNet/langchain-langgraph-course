# Learner review rubric

A course passes this review before it is listed. The reviewer is someone who has never seen the course or the Icode Workshop UI. Each review covers both the course and the workshop as a learner meets them, uses the engine commit pinned in `course/icode/engine.json`, and runs at 1366×768 and at one narrow width.

## How to score

Score each dimension from 1 to 5. Give evidence for each score (a step number or a screen, and what happened) and at least one concrete fix.

| # | Dimension | What it asks |
|---|---|---|
| 1 | Ease of understanding | Is each concept introduced before it is used? Does the theory make sense to someone new to the subject? |
| 2 | Correctness | Do instructions, code, tests and commands match and work? Are the technical facts accurate against the official documentation of the products the course teaches? |
| 3 | Groundedness | Is every claim backed by a source or a test? Are there no invented APIs, limits or prices? Do the links resolve (the link-health check passes)? |
| 4 | Ease of use | Can the learner navigate, find the next step, run tests and read the output? How many clicks and scrolls does it take, and are there dead ends? |
| 5 | Colour scheme | Do contrast (WCAG 2.1 AA), status colours and highlights stay consistent? |
| 6 | Design-system adherence | Does the course use only the workshop's existing tokens and components, with no one-off styles or mismatched patterns in lessons or lesson apps? |
| 7 | Accessibility | Is the keyboard path complete, with visible focus, sensible labels and live regions? |
| 8 | Self-explanation | Do the tour, tooltips, lessons and help tell a newcomer what each area does and what to do next? |
| 9 | Delight | Is it consistent, calm and polished? Does the workshop's personality support the learner without getting in the way? |

## Output

- A score table, one row per dimension, with the evidence for each score.
- At most 15 findings, ranked, each with severity, repository, file and line or step number, the problem and the fix.

## Constraints on fixes

- Stay within the workshop's existing design tokens and colour scheme. Add no new colours or fonts.
- Use design-critique and accessibility-review practice: name the user, the task and the barrier, then the fix.
- Fixes go through the normal path: a small PR, CI green and an independent review.

## Passing

A course is ready to list when no dimension scores below 3, every high-severity finding is fixed, and every other finding is fixed or recorded as a decision with its reason.
