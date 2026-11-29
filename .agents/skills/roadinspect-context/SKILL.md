---
name: roadinspect-context
description: Maintain RoadInspect project context, docs, checkpoints, and reproducible engineering work across sessions.
---

# RoadInspect context

- Start each session by reading the root `agent.md` and the docs relevant to the current task. If `agent.md` is missing, reconstruct current state from project docs and recent Git history.
- Treat project docs as the source of truth for architecture, data, metrics, and API contracts. Update the relevant section when a decision changes, and link to it from `agent.md`.
- Start investigations with a targeted search or diff. Read only the files and log excerpts needed to answer the question. Save long logs locally and summarize the result in a few lines.
- Reuse prior test and benchmark results when the inputs, code, and configuration they depend on are unchanged. Run focused checks for affected work and broader checks at integration milestones.
- Keep `agent.md` short. Record the current milestone, decisions with doc links, verified checks, blockers, last pushed commit, and next concrete action. Update it after each checkpoint and before pausing.
