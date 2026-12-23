---
name: refresh-primer
description: Refresh or verify CiteBeacon’s GitHub and offline primers after public product facts change. Use for documentation maintenance, not for publishing or runtime setup.
---

# Refresh the primer

Work from the public repository root. Compare changed behavior with the relevant implementation and update the corresponding public topic under `docs/`. Keep conjecture in `knowledge/hypotheses.md`. Use one title and plain paragraphs with optional inline code in the eight primer topics.

Run `python3 .claude/skills/refresh-primer/scripts/render.py`. The renderer uses a fixed topic list and `templates/primer.html`. Keep `primer.md` and `primer.html` at their existing paths. Never hand-edit the outputs.

Run the same command with `--check` to verify freshness and local links. Review the outgoing diff and untracked additions against the publication checks in AGENTS.md. Resolve discrepancies in the source topics and regenerate. Report remaining uncertainty. This procedure does not authorize pushing or releasing.
