# Agent instructions

## Ticket workflow

When the user says "implement next ticket with subagents", or asks to pick up or
advance a ticket, load the ticket workflow skill at
`.agent/skills/ticket-workflow/SKILL.md` (also exposed as the `ticket-workflow`
skill via `.opencode/skills/ticket-workflow/SKILL.md`) and follow it exactly.

- Use the `ticket-workflow` skill if the skill tool exposes it; otherwise read
  `.agent/skills/ticket-workflow/SKILL.md` directly before doing anything else.
- Select the next ticket as the skill specifies: read `docs/tickets/README.md`
  and pick the lowest-numbered open ticket. Tickets are executed strictly in
  ascending numeric order. If a ticket references a lower-numbered ticket file
  that no longer exists, assume it is already implemented and proceed.
- Use subagents as the skill requires: one implementation subagent for the
  implementation ticket, then a separate testing subagent for its paired `-T`
  ticket; loop failures back to the implementation subagent, then close out
  (branch, separate commits, remove completed ticket files and index rows).
- Run any checkpoint benchmark required by a `-T` ticket after its tests pass
  and before closeout; keep temporary benchmark outputs under `/tmp`, report
  lossless status/size/timing metrics, and route failures through the bug loop.
- Do not edit ticket files, skip dependencies, or expand ticket scope; stop and
  ask the user at the skill's stop conditions.
