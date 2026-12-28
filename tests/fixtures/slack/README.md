# Slack dry-run snapshots

The completion snapshots use projections of the saved real 2026–2029 forecast and 2021–2026 historical screening. The patrol examples use the saved synthetic three-zones-per-cell fixture. Its exact-mode coordinates are demonstration values. No real patrol locations are included in the fixtures.

The snapshot test runs the actual notify CLI in dry-run mode. It checks the rendered text and attachments, derives allowed numbers from the source fixtures, and compares all output with the stored snapshots.
