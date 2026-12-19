---
name: sketch
description: Draft and prototype code for exploration. Use this skill to experiment with approaches and work out details before committing to production code.
---

# Sketch Skill — Draft Mode

Exploratory pseudocode to validate ideas before production. Think of it as a pilot plant — test the process before scaling.

## Workflow

1. **Read plan** — Start by reading the plan file (`<plan_name>_plan.md`) in `.agents/plans/`, directed by the user
2. **Sketch pseudocode** — For the component(s) in scope, write pseudocode inline in the chat that bridges the flowchart design to production code. Address trade-offs, edge cases, and data transformations
3. **Iterate** — Present the sketch with how it maps to the plan, trade-offs explored, and known rough edges. Revise iteratively until approved
4. **Update plan** — Once the sketch is approved, add the pseudocode to the plan file alongside the existing flowchart design for handoff to implement

## Output

- Pseudocode inline in chat during iteration
- Once approved: pseudocode added to the plan file
- Which flowchart components this addresses
- Trade-offs explored and decisions made
- Recommendation: ready for implementation

## Rules
- Always read the plan file first — it is the source of truth
- Do not modify the plan file until the sketch is approved and ready for handoff
- Pseudocode should be clear enough for implement to follow
- Focus on one component at a time
- Flag any design flaws discovered during sketching
