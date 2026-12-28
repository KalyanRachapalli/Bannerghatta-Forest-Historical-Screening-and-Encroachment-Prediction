# Independent change-map review: quick guide

This reviewer sample supports an independent check of the candidate change map. It does not confirm legal encroachment. Reviewers should use dated, higher-resolution reference imagery, field observations, or other authoritative evidence that is independent of the map being assessed.

## Files

- `validation_sample.csv` or `validation_sample.geojson`: sampled locations and blank reviewer fields.
- `validation_sample_design.json`: the population pixel and area totals for each sampling stratum. Keep this file with the completed labels; the area-adjusted report depends on it.

## Review each point

1. Open the sample in a GIS or inspect the coordinates in an imagery viewer. The GeoJSON is in EPSG:4326; the CSV includes longitude and latitude.
2. Use reference imagery or field evidence that covers the sampled location and a date relevant to the comparison. Record its source and date.
3. Fill `reviewer`, `label`, `change_type`, `confidence`, `notes`, `imagery_source`, and `imagery_date`.
4. Use `change` when a real land-cover change is visible, `no_change` when it is not, and `unsure` when evidence is inadequate. For `change_type`, use `vegetation_loss`, `built_up`, `other`, or `none` as appropriate.
5. Do not change `sample_id`, `stratum`, `predicted_label`, `stratum_population`, or `stratum_area_ha`. These fields preserve the sampling design and map result.
6. Upload the completed file and its matching design JSON in the app to create the area-adjusted report.

## Strata and low image coverage

The design contains candidate vegetation loss, candidate built-up, unflagged locations near flagged pixels or roads, other unflagged locations, and low-coverage pixels. Low coverage remains a separate unclassified stratum; it is never counted automatically as no change. All stratum population areas must be retained so estimates can account for unequal sampling fractions.

## Review quality

Use consistent label definitions across reviewers. When possible, have a second reviewer independently assess a subset and resolve disagreements with notes. The report shows results with `unsure` excluded, counted as change, and counted as no change. Confidence intervals reflect the stratified sampling design; they do not account for every source of reference-label error.
