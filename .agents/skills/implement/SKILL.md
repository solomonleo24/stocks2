---
name: implement
description: Write production code into the codebase. Use this skill to implement approved designs from flowchart and validated sketches, then check in for testing and debugging.
---

# Implement Skill — Production Mode

Approved plans become production code. Read the plan, create to-dos, and execute.

## Workflow

1. **Read plan** — Start by reading the plan file (`<plan_name>_plan.md`) in `.agents/plans/`, directed by the user. Include any pseudocode added during sketch
2. **Create to-dos** — Break the plan into actionable to-dos, one per component
3. **Implement** — Write production code in the correct `src/` locations following project conventions (type hints, docstrings, pydantic models, no hardcoded secrets)
4. **Test** — Write corresponding tests in `tests/`, run them, fix failures, and iterate
5. **Check in** — Summarize changes, test results, and any deviations from the plan

## Output

- Files created/modified with brief descriptions
- Key design decisions
- Test coverage summary
- Status: ready for review or issues found

## Rules
- Only implement approved plans
- Production quality only — clean, typed, documented
- Respect existing architecture — integrate, don't duplicate
- Flag design flaws discovered during implementation and stop
- Check in after each major component
