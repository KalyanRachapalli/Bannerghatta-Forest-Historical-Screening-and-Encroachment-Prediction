# Slack go-live checklist

## 1. Create the Slack app

Create and install **Bannerghatta Forest Monitor** from [the Slack app manifest](../slack_integration/manifest.yaml). The doctor uses read access to verify channel membership. Keep the bot token in the ignored local `.env` file.

```powershell
Set-Location 'D:\MINI PROJECT'
.\.venv\Scripts\python.exe -m pip install -r .\slack_integration\requirements.txt
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
notepad .env
```

## 2. Start with one private channel

Create a private Slack test channel with only you as a human member. Invite the app. In `.env`, paste the bot token into `SLACK_BOT_TOKEN` and use the private channel's ID for `SLACK_ALERTS_CHANNEL`, `SLACK_PATROL_CHANNEL`, and `SLACK_ERRORS_CHANNEL`. Set these additional lines. This separate outbox keeps pilot messages from being routed to the production channels later.

```dotenv
SLACK_ENABLED=1
SLACK_COORDINATE_PRIVACY=coarse
SLACK_OUTBOX=.cache/slack/private-test.sqlite3
SLACK_DASHBOARD_BASE_URL=
```

## 3. Run both doctor checks

Run the offline check first. The online check contacts Slack to verify authentication, scopes, and membership. It sends no cards or files.

```powershell
.\.venv\Scripts\python.exe -m slack_integration.doctor --offline
.\.venv\Scripts\python.exe -m slack_integration.doctor
```

To send a generic message to the private test channel, run `.\.venv\Scripts\python.exe .\scripts\test_slack.py --send` from the project root.

## 4. Test one real completed forecast

In the first terminal, run the worker from the project directory.

```powershell
Set-Location 'D:\MINI PROJECT'
.\.venv\Scripts\python.exe -m slack_integration worker
```

In a second terminal, run one forecast against the downloaded local archive. The command writes a new output folder. It uses the saved 2021 and 2026 inputs for the 2026–2029 scenario.

```powershell
Set-Location 'D:\MINI PROJECT'
$pilotOutput = Join-Path '.\work' ('slack-private-' + (Get-Date -Format yyyyMMdd-HHmmss))
.\.venv\Scripts\python.exe -B .\forecast_pipeline.py --mode local --data-dir .\data\bannerghatta_local\real_2021_2026 --fast --output $pilotOutput
```

Wait for the completed card and patrol digest. Download GPX and KML from the private Slack thread. Open both in QGIS or Google Earth. Confirm they show the same points as the digest, with one waypoint per grid cell and no polygon geometries. In QGIS, measure in EPSG:32643. Each grid centre has easting and northing ending in 500 m within the export's rounding tolerance.

## 5. Set quiet hours

Stop the worker with Ctrl+C, then set the local delivery schedule. For an overnight window in India, use:

```dotenv
SLACK_QUIET_HOURS=22:00-07:00
SLACK_TIMEZONE=Asia/Kolkata
```

## 6. Switch to the real channels

Once the private test passes, replace the three channel IDs, invite the app to each channel, and remove the private pilot `SLACK_OUTBOX` setting to use the default queue. Keep the mode `coarse`. Leave the dashboard URL blank until recipients have a reachable URL.

Run both doctor commands again, then restart the worker. To roll back, stop the running worker with Ctrl+C and set `SLACK_ENABLED=0` in `.env`.

## Viewer version and Git safety

Restart the viewer explicitly from PowerShell. The script checks that the listener is this project's viewer and reads the commit back from the new process.

```powershell
Set-Location 'D:\MINI PROJECT'
.\scripts\restart_viewer.ps1 -Port 8766
Invoke-RestMethod 'http://127.0.0.1:8766/api/health'
git check-ignore .env .cache/slack/outbox.sqlite3 worker.log work/viewer/viewer.err.log
.\.venv\Scripts\python.exe .\scripts\scan_slack_secrets.py
```

To opt into the repository hook, use `git config core.hooksPath scripts/hooks`. If this checkout already uses a hook directory, add the scanner command to that hook instead.

[Slack authentication test](https://docs.slack.dev/reference/methods/auth.test/), [channel metadata and membership](https://docs.slack.dev/reference/methods/conversations.info/), and [OAuth scope headers](https://docs.slack.dev/authentication/installing-with-oauth/).
