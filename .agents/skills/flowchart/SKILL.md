---
name: flowchart
description: Create a block-diagram plan before implementation. Use this skill to explore the codebase and produce a visual flowchart we review together before coding.
---

# Flowchart Skill — Plan Mode

Plan first, code never. Think of this as process design: each block of logic is a unit operation, and data structures are the process streams between them.

## Workflow

1. **Explore** — Read relevant source files, understand existing architecture and data models
2. **Design** — Break the solution into logical blocks. For each: name, input type, output type, and what transforms
3. **Flowchart** — Produce a block diagram showing:
   - Data sources → Processing blocks → Storage → Outputs
   - Key data structures labeled on the connecting arrows
   - Decision points, storage nodes, and final outputs
4. **Review** — Walk through the diagram with me. Revise iteratively until approved. Resolve any open questions during planning.
5. **Write plan** — Once approved, write a `<plan_name>_plan.md` file to `.agents/plans/` containing:
   - Problem statement (2-3 sentences)
   - Unit operations list (block name, input type, output type)
   - Flowchart block diagram

After writing the plan, the user will direct the agent to the plan file to proceed with sketch or implement.

## Rules
- Always explore existing code before designing
- Label data structures on flowchart arrows (e.g., `StockFundamentals`)
- No code writing — design only
- Revise iteratively until approved
