# Changelog

## Slack Phase 1

- Added optional Slack configuration, an app manifest, a SQLite outbox, a pluggable delivery client, and a dry-run serializer.
- Removed absolute-path metadata keys from dashboard evaluation responses and ignored local Slack credentials in Git.

## Slack Phase 2

- Queue forecast and historical completion cards after publishing results, plus failure, terminal cancellation, and live worker timeout alerts.
- Deliver top-N High Risk patrol digests with coarse-only GPX and KML, private Slack file links, and optional dashboard links.
- Added a dry-run preview command and a local lookup for run references.
