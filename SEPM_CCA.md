# Bannerghatta Forest Monitor · SEPM CCA

The monitor compares satellite observations and ranks areas for field review.
The following demo exercises the screening pipeline and Slack hooks offline.

## Offline demo

Run these PowerShell commands from the project root with the project environment
activated. For a fresh environment, install dependencies once with
`python -m pip install -r requirements.txt -r slack_integration/requirements.txt`.

```powershell
python scripts/test_slack.py
python -m pytest -q tests/test_sepm_cca_pipeline.py tests/test_slack_setup.py tests/test_slack_notifications.py
```

The first command prints a JSON test card. It exits before loading credentials.
The new [pipeline tests](tests/test_sepm_cca_pipeline.py) exercise two cases.

- A comparison starting on 29 February 2024 with season matching uses 28 February
  2025 for the second observation. Mock ingestion fails, and the test checks
  that the start and failure events match the ingestion dates and no completion fires.
- A simulated outbox error during both start and completion leaves the analysis
  result available to the caller. The test uses a temporary directory and mocks
  the analysis and queue, so it needs no imagery, Earth Engine account or Slack workspace.

## Connect Slack for a live demonstration

1. Create and install a Slack app using the [app manifest](slack_integration/manifest.yaml).
   Invite its bot to a private test channel and copy the conversation ID.
2. Copy [.env.example](.env.example) to the ignored local `.env` if needed.
   Set `SLACK_BOT_TOKEN` and `SLACK_ALERTS_CHANNEL`, then set `SLACK_ENABLED=1`.
   Use `SLACK_ERRORS_CHANNEL` for failures. Set `SLACK_PATROL_CHANNEL` only for
   an authorized private destination. Process environment values override the file.
3. Run `python -m slack_integration.doctor --offline` to check local settings.
   Run `python scripts/test_slack.py --send` to send one generic message after
   the bot verifies private channel membership.
4. Run `python -m slack_integration worker` in a separate terminal for queued
   events. Restart the analysis process after configuration changes and start a
   new screening run. Opening an existing map only displays saved results.

[Pipeline hooks](core/pipeline.py) pass run events to [notify.py](slack_integration/notify.py).
With delivery disabled (the default), the hooks return immediately. Configured
events go into a local SQLite outbox. The worker handles Slack calls and retries.
Configuration and queue errors produce a warning while analysis continues.
For webhook-only cards, set `SLACK_ALERTS_WEBHOOK_URL` instead of the bot and
channel settings. The `--send` smoke check requires a bot. See the
[Slack guide](slack_integration/README.md) for previews of saved runs and privacy settings.

## Models and evidence

The project runs these classifiers locally using **scikit-learn**. The
[dependency range](requirements.txt) is `>=1.4,<2`. The saved forecast records
**1.9.1** in its metadata. Training runs can use different versions and settings.
The screening and forecast workflows require no hosted LLM.

| Workflow | Model and role | Key parameters |
| --- | --- | --- |
| [Historical screening](ml_model.py) | RandomForestClassifier ranks susceptibility using satellite screening labels. | Balanced class weights, default seed 42. Fallback when tuning is unavailable is 100 trees, maximum depth 10 and minimum leaf size 2. |
| [Saved 2026–2029 forecast](forecast_pipeline.py) | Paired snapshot RandomForestClassifier estimates tree-to-built conversion from the 2021 and 2026 observations. | 75 trees, maximum depth 12, minimum leaf size 4, square-root feature sampling, seed 42. |
| [Tree-to-built experiment](experiments/tree_to_built/run_experiment.py) | The saved `blend_endpoint` averages LogisticRegression and HistGradientBoostingClassifier scores for the 2022–2024 transition. | Logistic C 0.10, up to 800 iterations. Boosting uses 45 iterations, learning rate 0.08 and up to 9 leaves. |

For the saved run, inspect `model/forecast_model_metadata.json` under the forecast
output directory. Its `execution.forecast_model` is `paired_snapshot_rf`.
It converts a five-year estimate to a three-year scenario assuming a constant
annual change rate. Temporal validation was unavailable for this run.
The [experiment](experiments/tree_to_built/README.md) evaluates a geographic
holdout for a historical transition. Field crews still need to verify mapped changes.
