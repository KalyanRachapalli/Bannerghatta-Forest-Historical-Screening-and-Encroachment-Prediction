# Initial full-project Ruff findings (before T1 fixes)

The first `ruff check . --output-format concise` reported the following 45 diagnostics. These were fixed during T1; final `ruff check .` passes.

```text
app.py:334:12 BLE001
app.py:563:5 F841
app.py:689:88 F821 (report_path)
app.py:691:50 F821 (digest_path)
app.py:693:230 F821 (report_path)
atomic_io.py:8:1 UP035
core/ingest.py:2:1 I001
core/pipeline.py:2:1 I001
core/screen.py:2:1 I001
gee_pipeline.py:6:1 I001
gee_pipeline.py:30:18 F401 (config.PAST_END)
gee_pipeline.py:31:23 F401 (config.PRESENT_END)
gee_pipeline.py:31:74 F401 (config.PRESENT_START)
gee_pipeline.py:369:9 SIM117
gee_pipeline.py:413:12 BLE001
gee_pipeline.py:493:12 BLE001
gee_pipeline.py:520:12 BLE001
ml_model.py:2:1 I001
ml_model.py:8:8 F401 (os)
ml_model.py:239:43 RUF046
ml_model.py:690:5 SIM117
ml_model.py:720:5 SIM117
ml_model.py:832:9 SIM117
ml_model.py:839:5 F841 (bivariate_path)
ml_model.py:858:5 SIM117
ml_model.py:863:5 SIM117
run_metadata.py:15:17 F401 (numpy)
run_metadata.py:309:41 RUF046
run_metadata.py:310:38 RUF046
synthetic_data.py:2:1 I001
synthetic_data.py:19:5 F401 (ANALYTICAL_BUFFER_METERS)
synthetic_data.py:226:5 SIM117
synthetic_data.py:254:5 SIM117
synthetic_data.py:294:9 SIM117
temporal_model.py:2:1 I001
temporal_model.py:4:8 F401 (json)
temporal_model.py:163:20 F841 (crs)
tests/test_screening.py:6:30 F401 (shapely.geometry.box)
validation_report.py:2:1 I001
validation_report.py:261:20 RUF046
validation_sampling.py:2:1 I001
validation_sampling.py:7:1 UP035
validation_sampling.py:170:22 RUF046
validation_sampling.py:179:31 RUF046
verify_pipeline.py:2:1 I001
```
