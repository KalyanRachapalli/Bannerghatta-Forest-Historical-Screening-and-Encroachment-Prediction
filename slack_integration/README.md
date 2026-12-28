# Slack setup

Slack is optional and starts disabled. The analysis publishes local results and queues configured notifications for a separate worker to deliver.

1. In Slack, create an app from [manifest.yaml](manifest.yaml), then install it to the workspace. `chat:write` posts cards and replies. `files:write` attaches patrol exports. `channels:read` and `groups:read` let the doctor verify membership. The outbound worker uses the Slack Web API.
2. Invite the app to each destination and copy the channel ID from its details. Use the IDs for the alerts, patrol, and errors channels in your local `.env`. For a one-way destination, you can configure its Slack incoming webhook instead. Webhooks support cards only.
3. From the project root, install the optional SDK and copy the example.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r .\slack_integration\requirements.txt
   if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
   ```

4. Set `SLACK_ENABLED=1` after filling in the bot token and channel IDs or incoming webhooks. See [.env.example](../.env.example) for the configuration. Keep credentials in your local `.env` or process environment.

With Slack disabled or no destinations configured, the analysis runs without a delivery worker or a Slack API connection.

## Check the connection

**Pipeline & runs** in the custom dashboard shows the local Slack configuration status. Run these from the project root to check it from PowerShell.

```powershell
.\.venv\Scripts\python.exe -m slack_integration.doctor --offline
.\.venv\Scripts\python.exe .\scripts\test_slack.py
```

The script previews a generic test message by default. Add `--send` to authenticate and send one message to the configured private alerts channel. Use `--purpose patrol` or `--purpose errors` to choose a different configured private channel. The test contains no run data.

## Preview and deliver notifications

From the project root, preview the installed local archive runs without contacting Slack or writing to the queue.

```powershell
.\.venv\Scripts\python.exe -m slack_integration notify .\outputs\local-archive-20261206-073936\forecast-2026-2029 --dry-run
.\.venv\Scripts\python.exe -m slack_integration notify .\outputs\archive-screening-2021-2026\screen-2021-2026 --dry-run
```

Use `--patrol-only` to preview the digest for a forecast or historical susceptibility run. Preview output contains one JSON object for each card, with PDF bytes encoded as base64. Slack can add private download links after files are uploaded.

With destinations enabled, keep a worker running in its own terminal. The analysis returns after writing to the local queue. The worker handles Slack delivery and rate limits.

```powershell
.\.venv\Scripts\python.exe -m slack_integration worker
```

To queue an existing result, run `notify` with its path and omit `--dry-run`. Use `--force` to resend a completed delivery after checking Slack for duplicates. Messages about the same run in the same bot channel use one thread. Webhook-only destinations receive text cards and need a bot channel for files and threaded updates.

New pipeline runs queue a start card with the input mode, analysis dates or forecast period, and pixel size. Historical model completion cards report the number of model samples and the spatial holdout ROC-AUC when available. That metric uses screening labels. The worker uses a 10-second network timeout and keeps retrying for about a day when Slack cannot be reached, returns a server error or rate limits the request. Offline and server-error waits grow from 30 seconds to one hour; rate limits follow the delay Slack asks for. The worker must stay running. A failure after the request may have left is marked `uncertain` and is not retried, to avoid duplicate messages.

Failed, cancelled, and timed-out jobs include the stage when recorded and an opaque local log reference. Run `python -m slack_integration locate RUN_ID` on the analysis machine to find the local output directory and available logs. Keep that terminal output local.

## Privacy and timing

- The default `coarse` setting places patrol points at the centres of 1 km grid cells in the study area's UTM projection. Message text, GPX, KML and the Slack patrol brief PDF use those same points. Set `SLACK_COORDINATE_PRIVACY=rank_only` for priorities only. Earlier `exact` settings must be changed to one of these two modes.
- Use a private Slack channel for patrol. The forecast digest defaults to 10 cells and the historical digest lists up to five. A cell combines the areas of its zones and shows the best zone's score and a distance band for the nearest road. The PDF includes up to 10 rows. The worker generates all attachments from the digest and skips files above 20 MiB.
- Leave `SLACK_DASHBOARD_BASE_URL` blank until recipients have a reachable dashboard address. The worker rejects loopback URLs. The dashboard is currently local unless you configure access separately.
- Quiet hours are off by default. To defer delivery overnight, set `SLACK_QUIET_HOURS=22:00-07:00` and `SLACK_TIMEZONE=Asia/Kolkata`. A restart preserves queued work.

See the [private-channel go-live checklist](../docs/SLACK_GO_LIVE.md) before enabling real delivery.
