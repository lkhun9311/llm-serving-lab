# Issues, labels and pull requests

This repository follows the Kubernetes SIG flow.

## Flow

1. Open an issue from a form (feature, bug or experiment) before writing code.
2. Label it with one `kind/*`, one or more `area/*` and one `priority/*`, then add `triage/accepted` when it is scoped.
3. Add `lifecycle/active` while it is being worked on.
4. Branch `feat/<issue>-<topic>` from `dev`, commit in small steps, and open a PR to `dev` with `Fixes #N` or `Part of #N`.
5. The `PR checks` workflow fails without a `kind/*` label, without an issue link, or with a `do-not-merge/*` label, and sets `size/*`.
6. `Python` runs ruff and pytest. CodeRabbit reviews the PR; answer or resolve every comment before merging. It is a reviewer, not a gate.
7. Merge to `dev` when every check is green. `Fixes #N` does not close the issue on a merge to `dev`, so close it by hand with a `Status: Done.` comment. Promotion to `main` is a separate, approved step.

## Upstream findings

A defect found in a lab is filed upstream only after:

1. a minimal reproduction pinned to an upstream commit,
2. a search for duplicates by function name and error text, not only by issue number,
3. a regression test and a minimal fix ready locally.

The upstream issue and the fix are then opened together.

## Labels

| Prefix | Values | Meaning |
|---|---|---|
| `kind/` | bug, feature, cleanup, documentation, test, experiment | What kind of change |
| `area/` | pd-lifecycle, router-cache, adaptive-pd, harness, gpu-runner, ci, upstream | Which lab or part |
| `priority/` | critical-urgent, important-soon, important-longterm, backlog | When it should be done |
| `triage/` | accepted, needs-information | Whether it is ready to work on |
| `size/` | XS, S, M, L, XL, XXL | Lines changed in a PR, set by CI |
| `lifecycle/` | active | Someone is working on it now |
| `do-not-merge/` | hold | The PR must not merge yet |

Size thresholds, on added plus deleted lines: XS under 10, S under 30, M under 100, L under 500, XL under 1000, XXL from 1000.

## GPU runs

Every paid GPU run is an `experiment` issue with its instance type, worst-case cost and hard stop, approved before it starts.
Runs use Spot capacity only; if Spot is unavailable or reclaimed, the run stops instead of switching to on-demand.
