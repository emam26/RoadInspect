---
name: roadinspect-orchestrator
description: Coordinate independent RoadInspect data, model, backend, and frontend work, then integrate and verify the app.
---

# RoadInspect orchestration

- The lead defines interfaces, assigns independent ownership, integrates changes, maintains `agent.md`, and owns commits and pushes.
- Delegate independent work to two or three agents when it saves time. Keep tightly coupled tasks with one owner. A focused read-only review is useful for high-impact checks such as split leakage and metric correctness.
- Give each worker a bounded task, owned files, relevant docs, and acceptance checks. Agree on shared interfaces before parallel edits.
- Ask workers to report changed paths, checks run, and unresolved issues. Verify important findings against code or command output before integration.
- If delegation is unavailable, continue in the lead session. Do not let parallel work change shared contracts without updating the docs and notifying other owners.
