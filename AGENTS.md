# CiteBeacon

CiteBeacon helps people who read long PDFs find a passage, ask a question and check the answer against a page. Preserve page references, table context and warnings about incomplete coverage.

## Boundaries

Local search must work without a hosted answer request. Respect local-only files, sharing choices and spending limits. Use fictional examples. Keep documents, generated indexes, personal notes, customer records, raw exports, credentials and confidential plans out of Git. This public snapshot excludes the private policy corpus. Deployment, personal advice and a shared hosted service are outside its scope.

## Find the relevant context

Start with the [reader flows](docs/flows.md) and [architecture](docs/architecture.md) for the Python reader in `insurance_rag/pdf_reader/`. Check [permissions](docs/permissions.md) and [routes](docs/api.md) before changing a request. See [integrations](docs/integrations.md) and [configuration](docs/variables.md) for runtime requirements.

Use [tests](docs/TESTS.md) for evidence and [backlog](docs/BACKLOG.md) for deferred work. Keep tentative conclusions in [knowledge](knowledge/index.md). Update the relevant facts and [refresh the primer](.claude/skills/refresh-primer/SKILL.md) when behavior changes.

## Before publishing

Review the full outgoing diff, including new files and generated pages. Scan for secrets and exclude personal names or preferences, customer data, raw analytics and private work. Verify links and primer freshness with the refresh skill. Before a release, request a read-only Claude review of all public docs against current source for stale facts. Keep execution and fixes with the maintainer.
