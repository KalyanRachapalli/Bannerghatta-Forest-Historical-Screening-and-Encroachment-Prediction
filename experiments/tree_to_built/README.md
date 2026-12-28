# Bannerghatta tree-to-built ranking experiment

Run from the project root in PowerShell.

    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    .\.venv\Scripts\python.exe -B -u .\experiments\tree_to_built\run_experiment.py --output .\work\my-tree-to-built-run --workers 5

The output directory must be new. The default data root is data/bannerghatta_local and the script reads the existing archives offline. The main viewer and saved 2026–2029 forecast use their existing entry points. Load the experimental joblib only from a trusted local run.

## Task and validation

- Predict the transition from trees in the January–April 2022 anchor to built land in the January–April 2024 outcome. The target is the modal Dynamic World classification used by the archive viewer, so manual checks of the sampled sites remain separate evidence.
- Candidate features were available by the end of the 2022 dry season. The experiment uses Sentinel-2 indices and prior trends, NASADEM elevation and slope from the SRTM mission, and the 2020 ESA WorldCover map for independent land-cover context. The ESA product has a different classification pipeline from Dynamic World, although the imagery sources overlap. The December 2026 OSM snapshot and sources without verified historical dates were excluded. See the [WorldCover 2020 release](https://eo4society.esa.int/2021/10/20/unveil-the-new-world-cover-2020-live-today/).
- Four-kilometre blocks and a 2 km buffer match the audited spatial dimensions. This cohort has a different analysis extent and labels, so its partition membership is defined by the new cohort and then frozen across all variants. The buffer applies to the entire held block. The north holdout is fixed by the archive geometry and labels are loaded only after the model is locked.
- The 15 development evaluations are five spatial folds repeated with three seeds. Training uses a fixed-seed class-capped sample from each training fold. Model tuning takes place inside three further spatial folds for every outer fit. Candidate scoring inside those folds uses a deterministic 90 m subgrid. Outer and holdout evaluation use the fixed 30 m grid without class rebalancing.
- All variants use the same endpoint evaluation target. The persistent training variant requires a built label in 2024, 2025 and 2026 for positives and a non-built label in every known annual window from 2023 to 2026 for negatives. It excludes ambiguous or incomplete examples. The files also report ROC-AUC on the clearly persistent subset of each development fold as a sensitivity check.
- ROC-AUC, average precision (reported as PR-AUC), and precision at the top 5% measure ranking. A tied score at the cutoff is credited proportionally. The eligibility filter uses the anchor tree class. The model matrix excludes Dynamic World, spatial identifiers, and post-cutoff predictor data. The final test is geographic within the same transition, so future time transfer requires a separate later cohort.

## Run artifacts

| File | Contents |
|---|---|
| design.json | Fixed split, cohort, predictor origins and candidate definitions |
| development_folds.csv | Per-fold results, class counts, positive rates and training population |
| development_summary.csv | Mean and standard deviation for each model and feature/label treatment |
| development_tuning.json | Inner-fold selection evidence and the validation blocks |
| review_points.csv | Stratified development points for manual interpretation |
| locked_model.json | Frozen model choice and development-only selection record |
| final_holdout.json | The single selected-model score in the northern reserved area |
| selected_model.joblib | Fitted research model and predictor order |

The final check applies a minimum ROC-AUC of 0.70. The development results, final area result, and future forecast are distinct evaluations.



