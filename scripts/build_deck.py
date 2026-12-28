"""Build a repo-grounded overview deck for Bannerghatta Forest Monitor.

Install the optional authoring dependency with:
    python -m pip install -r scripts/requirements-deck.txt

Run from the repository root with:
    python scripts/build_deck.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "bannerghatta-forest-monitor-presentation.pptx"
W, H = 13.333, 7.5

INK = "18342B"
FOREST = "1E5943"
LEAF = "94B96B"
MINT = "DCE9DA"
PAPER = "F6F5EF"
WHITE = "FFFFFF"
STONE = "DEE1D8"
MUTED = "63736B"
GOLD = "D6A85F"
RUST = "B75A43"
BLUE = "63869A"
FONT = "Aptos"


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def add_shape(slide, kind, x, y, w, h, fill, line=None, radius=False):
    shape_kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else kind
    shape = slide.shapes.add_shape(
        shape_kind, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.fill.background() if line is None else None
    if line:
        shape.line.color.rgb = rgb(line)
        shape.line.width = Pt(1.1)
    if radius:
        shape.adjustments[0] = 0.12
    return shape


def text(slide, value: str, x, y, w, h, size=18, color=INK, bold=False,
         align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, margin=0.02,
         font=FONT, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    for n, line in enumerate(value.split("\n")):
        p = tf.paragraphs[0] if n == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(0)
        p.space_before = Pt(0)
        run = p.add_run()
        run.text = line
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = rgb(color)
    return box


def bullet_list(slide, items: Iterable[str], x, y, w, size=18,
                color=INK, gap=0.56, marker=LEAF):
    for i, item in enumerate(items):
        yy = y + i * gap
        dot = slide.shapes.add_shape(
            MSO_SHAPE.OVAL, Inches(x), Inches(yy + 0.12), Inches(0.11), Inches(0.11)
        )
        dot.fill.solid()
        dot.fill.fore_color.rgb = rgb(marker)
        dot.line.fill.background()
        text(slide, item, x + 0.25, yy, w - 0.25, gap - 0.02,
             size=size, color=color)


def connector(slide, x1, y1, x2, y2, color=LEAF, width=2.2):
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    line.line.color.rgb = rgb(color)
    line.line.width = Pt(width)
    line.line.end_arrowhead = True
    return line


def setup():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    prs.core_properties.title = "Bannerghatta Forest Monitor"
    prs.core_properties.subject = "Project overview and technical walkthrough"
    prs.core_properties.author = "Bannerghatta Forest Monitor project"
    prs.core_properties.keywords = "Bannerghatta, satellite, forest, screening, geospatial"
    return prs


def base_slide(prs, title: str, section: str, page: int, subtitle: str | None = None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(PAPER)
    text(slide, section.upper(), 0.68, 0.32, 5.2, 0.25, 10, FOREST, True)
    text(slide, title, 0.68, 0.70, 12.0, 0.58, 31, INK, True)
    if subtitle:
        text(slide, subtitle, 0.70, 1.37, 11.8, 0.40, 16, MUTED)
    add_shape(slide, MSO_SHAPE.RECTANGLE, 0.68, 7.12, 11.98, 0.015, STONE)
    text(slide, "BANNERGHATTA FOREST MONITOR", 0.70, 7.19, 7.5, 0.17, 8, MUTED, True)
    text(slide, f"{page:02d}", 12.08, 7.17, 0.56, 0.21, 9, MUTED,
         align=PP_ALIGN.RIGHT)
    return slide


def notes(slide, body: str):
    slide.notes_slide.notes_text_frame.text = body.strip()


def add_leaf(slide, x, y, scale=1.0, color=LEAF, angle=0):
    leaf = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.25 * scale), Inches(0.52 * scale)
    )
    leaf.fill.solid()
    leaf.fill.fore_color.rgb = rgb(color)
    leaf.line.fill.background()
    leaf.rotation = angle
    return leaf


def cover(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(INK)
    # Editable, abstract canopy and analysis-grid motif. This is an illustration.
    add_shape(slide, MSO_SHAPE.RECTANGLE, 7.95, 0, 5.39, 7.5, FOREST)
    add_shape(slide, MSO_SHAPE.OVAL, 8.45, 0.75, 4.3, 5.9, "285E48")
    for row in range(7):
        for col in range(6):
            cx = 8.55 + col * 0.66 + (row % 2) * 0.18
            cy = 0.9 + row * 0.78
            if cx < 12.60 and cy < 6.70:
                shade = ["78A76A", "497E57", "A6C47D", "316B50"][(row * 3 + col) % 4]
                add_leaf(slide, cx, cy, 0.82, shade, angle=((row + col) % 4) * 35 - 50)
    # Satellite-screening grid and boundary lines, schematic only.
    for i in range(1, 6):
        add_shape(slide, MSO_SHAPE.RECTANGLE, 8.35 + i * 0.68, 0.68, 0.012, 6.05, "A4C28A")
    for i in range(1, 8):
        add_shape(slide, MSO_SHAPE.RECTANGLE, 8.28, 0.55 + i * 0.72, 4.18, 0.012, "A4C28A")
    boundary = slide.shapes.add_shape(
        MSO_SHAPE.HEXAGON, Inches(9.62), Inches(1.32), Inches(1.95), Inches(4.75)
    )
    boundary.fill.background()
    boundary.line.color.rgb = rgb("E5C780")
    boundary.line.width = Pt(2.2)
    text(slide, "ILLUSTRATIVE MAP MOTIF", 9.10, 6.62, 3.2, 0.22, 9, "F0DCA9", True,
         align=PP_ALIGN.CENTER)
    text(slide, "BANNERGHATTA\nFOREST MONITOR", 0.78, 0.72, 6.75, 1.55,
         39, WHITE, True)
    add_shape(slide, MSO_SHAPE.RECTANGLE, 0.82, 2.55, 0.78, 0.06, LEAF)
    text(slide, "Satellite change screening and\nfield-priority decision support",
         0.82, 2.88, 6.35, 0.94, 23, "D9E6DA")
    text(slide, "Project overview and technical walkthrough", 0.84, 5.85,
         6.30, 0.35, 15, "B7C9BD")
    text(slide, "6 December 2026", 0.84, 6.30, 3.50, 0.28, 12, "B7C9BD", italic=True)
    notes(slide, """
    Purpose and audience assumption: this is a stakeholder introduction that also gives new project users a technical orientation. The brief did not fill in a goal, audience, or tone, so the deck uses a professional mixed-audience walkthrough.

    The right-side canopy and outlined area are editable PowerPoint shapes created as an abstract illustration. They are not satellite imagery and do not represent the official park boundary.

    Source: README.md. Date uses the workspace client date, 6 December 2026.
    """)
    return slide


def slide_problem(prs):
    s = base_slide(prs, "Satellite signals need careful field review", "Why this project", 2,
                   "The dashboard helps teams inspect change candidates around Bannerghatta National Park")
    bullet_list(s, [
        "Seasonal satellite images can show vegetation loss or new built-up patterns.",
        "Fire, drought, seasonal leaf drop and quarrying can also create change signals.",
        "Maps help narrow where to look, while field checks and official records establish what happened.",
    ], 0.95, 2.25, 7.10, 18, gap=0.88)
    add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 8.55, 2.35, 3.75, 3.10, MINT, radius=True)
    text(s, "THE DECISION", 8.92, 2.72, 3.0, 0.25, 11, FOREST, True)
    text(s, "Where should\npeople look first?", 8.92, 3.20, 3.0, 1.15,
         28, INK, True)
    text(s, "Use screening to guide review.",
         8.92, 4.78, 2.95, 0.42, 15, MUTED)
    notes(s, """
    Explain the project’s operational purpose: flag candidate areas and help prioritize human review. A detected change can have several causes, so the map does not establish encroachment or legal status.

    Sources: README.md, sections “Analytical scope” and “Disclaimer”; MODEL_CARD.md.
    """)
    return s


def slide_solution(prs):
    s = base_slide(prs, "One project supports three kinds of analysis", "What it does", 3,
                   "The local dashboard organizes saved results by workflow")
    cards = [
        (0.82, FOREST, "01", "Historical screening", "Compare two image periods and map vegetation-loss and built-up candidates."),
        (4.58, BLUE, "02", "Susceptibility rank", "Use a Random Forest to rank screening-relevant areas for review."),
        (8.34, RUST, "03", "Forecast scenario", "Estimate a 2026–2029 forest-to-built conversion scenario from saved inputs."),
    ]
    for x, accent, num, heading, body in cards:
        add_shape(s, MSO_SHAPE.RECTANGLE, x, 2.30, 0.10, 3.40, accent)
        text(s, num, x + 0.28, 2.30, 0.62, 0.33, 13, accent, True)
        text(s, heading, x + 0.28, 2.78, 3.12, 0.72, 21, INK, True)
        text(s, body, x + 0.28, 3.78, 3.08, 1.42, 17, MUTED)
    text(s, "Historical map screening and the forecast are separate workflows with separate outputs.",
         0.90, 6.25, 11.4, 0.40, 16, FOREST, True)
    notes(s, """
    Walk through the three product areas. Historical screening compares observed periods. The susceptibility layer ranks candidate change for attention. The separate forecast pipeline estimates a future forest-to-built scenario.

    The custom local dashboard presents these as Historical Analysis, Predictive Analysis and Research sections. The Streamlit app remains the analysis and model-review interface. The forecast pipeline can also run independently.

    Sources: web_ui/FEATURE_INVENTORY.md; README.md; forecast_pipeline.py; web_ui/README.md.
    """)
    return s


def slide_features(prs):
    s = base_slide(prs, "The dashboard connects maps, saved runs and field outputs", "Key features", 4,
                   "Each map remains tied to its saved run and source period")
    items = [
        ("Compare years", "The Satellite explorer compares saved annual images and indices."),
        ("Inspect evidence", "Map layers show boundaries, candidate changes, roads and context."),
        ("Review priorities", "Ranked zones support patrol planning and closer inspection."),
        ("Export for GIS", "Saved runs can provide GeoJSON, raster, CSV, KML, GPX and PDF outputs."),
        ("Optional Slack", "A separate worker can deliver queued status cards and coarse patrol digests."),
    ]
    for i, (head, body) in enumerate(items):
        col = 0 if i < 3 else 1
        row = i if i < 3 else i - 3
        x = 0.92 + col * 6.00
        y = 2.08 + row * 1.23
        add_shape(s, MSO_SHAPE.OVAL, x, y + 0.06, 0.34, 0.34, MINT)
        text(s, f"{i+1:02}", x, y + 0.095, 0.34, 0.18, 9, FOREST, True,
             align=PP_ALIGN.CENTER)
        text(s, head, x + 0.55, y, 4.85, 0.32, 18, INK, True)
        text(s, body, x + 0.55, y + 0.40, 4.85, 0.56, 15, MUTED)
    add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 6.45, 5.00, 5.35, 0.76, "E9EBDD", radius=True)
    text(s, "Slack delivery is optional and disabled unless configured.",
         6.72, 5.20, 4.90, 0.28, 14, FOREST, True)
    notes(s, """
    The screenshot and code requests show a year-based Satellite explorer with two side-by-side comparison maps. The local viewer uses Leaflet, a basemap switcher, raster/vector overlays and saved run catalog. Downloads come from supported local run artifacts. Slack notifications use a queue and a separate worker; Slack does not need to run for analysis.

    Export formats and privacy behavior depend on the artifact type and configured Slack mode. Slack patrol output uses coarse grid-cell locations by default.

    Sources: web_ui/FEATURE_INVENTORY.md; web_ui/FEATURE_MAPPING.md; web_ui/README.md; slack_integration/README.md; slack_integration/config.py.
    """)
    return s


def slide_architecture(prs):
    s = base_slide(prs, "Data moves through ingestion, analysis and saved artifacts", "Architecture", 5,
                   "The local viewer reads completed outputs; analysis runs create those outputs")
    boxes = [
        (0.72, 2.25, 2.45, 1.18, "INPUTS", "Earth Engine\nLocal imagery bundle", "E4EBDD", FOREST),
        (4.03, 2.25, 2.55, 1.18, "PIPELINE", "Ingest and align\nScreen and model", "DCE9DA", FOREST),
        (7.46, 2.25, 2.35, 1.18, "ARTIFACTS", "Maps and rasters\nMetrics and exports", "E9EBDD", BLUE),
        (10.55, 2.25, 2.08, 1.18, "USERS", "Local dashboard\nStreamlit", "F0E4D2", RUST),
    ]
    for x, y, w, h, small, large, fill, accent in boxes:
        add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill, radius=True)
        text(s, small, x + 0.18, y + 0.16, w - 0.36, 0.20, 10, accent, True)
        text(s, large, x + 0.18, y + 0.46, w - 0.36, 0.56, 16, INK, True)
    connector(s, 3.18, 2.83, 3.96, 2.83)
    connector(s, 6.62, 2.83, 7.39, 2.83)
    connector(s, 9.86, 2.83, 10.48, 2.83)
    add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 4.03, 4.48, 2.55, 0.78, "E7E5DD", radius=True)
    text(s, "Optional Slack outbox", 4.25, 4.70, 2.15, 0.24, 15, INK, True,
         align=PP_ALIGN.CENTER)
    add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 7.46, 4.48, 2.35, 0.78, "E7E5DD", radius=True)
    text(s, "Background worker", 7.66, 4.70, 1.95, 0.24, 15, INK, True,
         align=PP_ALIGN.CENTER)
    connector(s, 5.30, 3.49, 5.30, 4.40, color=BLUE, width=1.7)
    connector(s, 6.65, 4.87, 7.39, 4.87, color=BLUE, width=1.7)
    text(s, "Slack API", 10.05, 4.68, 1.28, 0.28, 14, MUTED, True)
    connector(s, 9.86, 4.87, 10.00, 4.87, color=BLUE, width=1.7)
    text(s, "Analysis may use live GEE or saved local inputs. The viewer serves saved artifacts.",
         0.86, 6.03, 11.6, 0.38, 15, MUTED)
    notes(s, """
    Trace the top row from left to right. The historical CLI/app uses core.run_pipeline, which loads inputs, screens the pair and runs the susceptibility stage, then writes run configuration and manifests beside results. The future forecast has its own forecast_pipeline.py and manifest.

    The local web viewer is read-only for saved runs. Streamlit is the analysis interface for running workflows. Optional Slack notifications enter a local outbox; a separate worker calls Slack. The API is only used when credentials and destinations are configured.

    Sources: core/pipeline.py; core/ingest.py; core/screen.py; core/model.py; forecast_pipeline.py; web_ui/serve_ui.py; slack_integration/README.md.
    """)
    return s


def slide_stack(prs):
    s = base_slide(prs, "The stack is Python analysis with a browser map", "Technology", 6,
                   "Local files keep the saved artifacts portable for inspection and export")
    rows = [
        ("SATELLITE INPUT", "Google Earth Engine Python API", "Sentinel-2, Dynamic World and supporting environmental layers", FOREST),
        ("GEOSPATIAL", "Rasterio · GeoPandas · Shapely", "Read, align, measure and export raster/vector data", BLUE),
        ("MODELS", "scikit-learn · Random Forest", "Train screening-rank and separate forecast models", RUST),
        ("INTERFACE", "Python · Streamlit · JavaScript · Leaflet", "Analysis controls plus a local browser viewer for maps and saved runs", FOREST),
        ("DELIVERY", "Optional Slack SDK · SQLite outbox", "Queue status and patrol notifications for a separate worker", BLUE),
    ]
    for i, (label, tech, desc, accent) in enumerate(rows):
        y = 1.99 + i * 0.91
        text(s, label, 0.93, y + 0.04, 1.72, 0.23, 10, accent, True)
        text(s, tech, 2.84, y, 4.20, 0.32, 17, INK, True)
        text(s, desc, 7.05, y, 5.35, 0.50, 14, MUTED)
        if i < len(rows) - 1:
            add_shape(s, MSO_SHAPE.RECTANGLE, 0.92, y + 0.68, 11.50, 0.012, STONE)
    notes(s, """
    This is the stack evidenced by requirements.txt, forecast modules and web_ui. Earth Engine is the live remote source, while the local archive supports offline/local workflows. The project also provides a synthetic mode for pipeline checks.

    Slack is optional. Its SDK is separately listed under slack_integration/requirements.txt, and notifications are queued for a background worker.

    Sources: requirements.txt; slack_integration/requirements.txt; gee_pipeline.py; core/pipeline.py; forecast_pipeline.py; web_ui/serve_ui.py; web_ui/README.md.
    """)
    return s


def slide_flow(prs):
    s = base_slide(prs, "A run turns two observations into review layers", "How it works", 7,
                   "Historical screening example: January–April composites from 2021 and 2026")
    steps = [
        ("1", "Choose", "Select saved years or dates and analysis settings."),
        ("2", "Load", "Use Earth Engine or an existing local data bundle."),
        ("3", "Compare", "Build aligned composites and measure spectral change."),
        ("4", "Rank", "Train or apply the Random Forest to sort candidate areas."),
        ("5", "Review", "Inspect maps, metrics and downloadable field layers."),
    ]
    x_positions = [0.88, 3.36, 5.84, 8.32, 10.80]
    for i, ((n, head, body), x) in enumerate(zip(steps, x_positions)):
        add_shape(s, MSO_SHAPE.OVAL, x + 0.48, 2.42, 0.64, 0.64,
                  FOREST if i < 4 else GOLD)
        text(s, n, x + 0.48, 2.59, 0.64, 0.25, 15, WHITE, True,
             align=PP_ALIGN.CENTER)
        if i < len(steps) - 1:
            connector(s, x + 1.20, 2.74, x_positions[i+1] + 0.35, 2.74)
        text(s, head, x, 3.35, 1.65, 0.34, 18, INK, True, align=PP_ALIGN.CENTER)
        text(s, body, x - 0.12, 3.86, 1.88, 1.36, 14, MUTED, align=PP_ALIGN.CENTER)
    add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 1.08, 5.66, 11.12, 0.68, "F0E4D2", radius=True)
    text(s, "Forecast branch: train on historical transitions, then score eligible forest for a future scenario.",
         1.34, 5.88, 10.65, 0.27, 15, INK, True, align=PP_ALIGN.CENTER)
    notes(s, """
    This is the historical path. Inputs are loaded in core.ingest.load_inputs, screening is performed in core.screen.run_screen_stage, then core.model.run_model_stage fits the Random Forest and writes rank and importance outputs. The dashboard reads saved artifacts for maps and exports.

    Forecast has a different sequence in forecast_pipeline.py: annual inputs, predictor assembly, transition labels, Random Forest fitting, held-out evaluation when cohorts are available, and probability/rank raster export. The current local paired-snapshot run only has one 2021–2026 training cohort and reports temporal validation as unavailable.

    Sources: core/pipeline.py; core/ingest.py; core/screen.py; core/model.py; forecast_pipeline.py; docs/PIPELINE_DEEP_DIVE.md.
    """)
    return s


def slide_status(prs):
    s = base_slide(prs, "Saved outputs are real; forecast validation is still missing", "Current status", 8,
                   "Evidence from the local archive and saved 2026–2029 forecast run")
    # Large, cited figures from current local output artifacts.
    text(s, "2021 → 2026", 0.95, 2.03, 3.20, 0.47, 25, FOREST, True)
    text(s, "1,494.72 ha", 0.95, 2.72, 3.20, 0.58, 31, INK, True)
    text(s, "satellite-derived tree-to-built transitions", 0.98, 3.40, 3.22, 0.58, 15, MUTED)
    text(s, "6,720 polygons", 0.98, 4.30, 3.30, 0.38, 19, INK, True)
    text(s, "Dynamic World modal classes", 0.98, 4.80, 3.12, 0.33, 13, MUTED)
    add_shape(s, MSO_SHAPE.RECTANGLE, 4.48, 2.05, 0.02, 3.68, STONE)
    text(s, "2026 → 2029 scenario", 4.96, 2.06, 6.60, 0.42, 22, FOREST, True)
    bullet_list(s, [
        "Saved forecast run trains on one 2021–2026 transition cohort.",
        "600 training samples: 300 transition and 300 non-transition examples.",
        "Outputs include a probability raster, relative rank and tree uncertainty.",
        "Temporal validation is unavailable for this run, so forecast accuracy is not established.",
    ], 4.98, 2.72, 7.40, 16, gap=0.69, marker=RUST)
    text(s, "Candidate map areas are not confirmed encroachment.", 0.98, 6.20,
         10.8, 0.35, 15, RUST, True)
    notes(s, """
    Numbers on this slide come directly from saved current output files. `outputs/local-archive-20261206-073936/screen-2021-2026/period_summary.json` reports 1,494.72 ha of Dynamic World modal trees-to-built transitions and 6,720 polygons. This is a satellite-derived map label summary, not field-confirmed conversion.

    `outputs/local-archive-20261206-073936/forecast-2026-2029/forecast_manifest.json` records one training cohort, anchor 2021 to endpoint 2026, 600 sampled rows, including 300 positives; inference 2026 to 2029; paired_snapshot_rf; constant annual hazard; and temporal_validation unavailable. The forecast evaluation has an empty test list. Do not claim validated forecast accuracy from this saved run.

    The probability raster estimates a satellite-derived forest-to-built proxy under the model and constant-rate scenario. It does not predict legal encroachment. The official ESZ mask was not applied in the saved manifest. The project’s default 5 km analysis area is a proxy.

    Sources: outputs/local-archive-20261206-073936/screen-2021-2026/period_summary.json; outputs/local-archive-20261206-073936/forecast-2026-2029/forecast_manifest.json; outputs/local-archive-20261206-073936/forecast-2026-2029/model/forecast_evaluation.json; README.md.
    """)
    return s


def slide_next(prs):
    s = base_slide(prs, "Build evidence before expanding claims", "Next steps", 9,
                   "These are validation priorities implied by the documented gaps")
    items = [
        ("01", "Add time-separated forecast cohorts", "The saved paired-snapshot forecast has no temporal holdout evaluation."),
        ("02", "Collect independent reviewer labels", "Use dated reference imagery or field evidence to measure screening precision and recall."),
        ("03", "Load the official ESZ geometry", "Replace the 5 km analytical proxy where an authoritative boundary is available."),
        ("04", "Keep Slack private and optional", "Verify recipient channels and coarse-coordinate handling before wider delivery."),
    ]
    for i, (num, head, body) in enumerate(items):
        y = 2.00 + i * 1.02
        text(s, num, 1.00, y, 0.65, 0.30, 15, FOREST, True)
        text(s, head, 1.82, y, 4.70, 0.36, 18, INK, True)
        text(s, body, 6.65, y, 5.65, 0.62, 15, MUTED)
        if i < len(items) - 1:
            add_shape(s, MSO_SHAPE.RECTANGLE, 1.00, y + 0.72, 11.25, 0.012, STONE)
    notes(s, """
    These are recommended next steps based on explicit gaps documented in the repository, not committed milestones or funded plans.

    Forecast evaluation requires training pairs that allow a temporal holdout. Independent screening validation requires reviewer labels and dated evidence; the app’s review guide describes the process and area-adjusted report. The manifest for the saved run says no official ESZ mask was applied. The Slack documentation recommends private channels and coarse coordinates.

    Sources: README.md, “Independent reviewer assessment” and “Remaining evidence gaps”; VALIDATION_REVIEW_GUIDE.md; slack_integration/README.md; outputs/local-archive-20261206-073936/forecast-2026-2029/forecast_manifest.json.
    """)
    return s


def slide_close(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(INK)
    text(s, "THE PROJECT IN ONE MINUTE", 0.82, 0.72, 5.4, 0.30, 11, LEAF, True)
    text(s, "Find candidate change.\nShow the evidence.\nGuide field review.",
         0.82, 1.36, 7.4, 2.35, 34, WHITE, True)
    add_shape(s, MSO_SHAPE.RECTANGLE, 0.86, 4.18, 0.72, 0.06, LEAF)
    text(s, "Start with a saved run. Review the map. Confirm on the ground.",
         0.86, 4.62, 8.50, 0.72, 19, "D9E6DA")
    text(s, "Field verification and official boundary/land records are required before action.",
         0.86, 6.42, 10.8, 0.40, 13, "B7C9BD")
    # Small editable locator motif, explicitly schematic.
    add_shape(s, MSO_SHAPE.OVAL, 10.15, 1.40, 2.20, 3.40, FOREST)
    park = s.shapes.add_shape(MSO_SHAPE.HEXAGON, Inches(10.72), Inches(1.82), Inches(1.08), Inches(2.52))
    park.fill.background()
    park.line.color.rgb = rgb(GOLD)
    park.line.width = Pt(2.0)
    for x, y, color in [(10.44, 1.92, LEAF), (11.75, 2.22, GOLD),
                        (10.42, 3.52, BLUE), (11.73, 3.84, LEAF)]:
        dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.13), Inches(0.13))
        dot.fill.solid()
        dot.fill.fore_color.rgb = rgb(color)
        dot.line.fill.background()
    notes(s, """
    Close with the intended role of the project: use satellite signals and models to organize review. Ask the audience to choose a saved comparison to inspect and identify the independent evidence needed before acting on any candidate.

    The outlined form is a schematic design motif and does not show a verified boundary.

    Sources: README.md, “Analytical scope” and “Disclaimer”; web_ui/README.md.
    """)
    return s


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs = setup()
    cover(prs)
    slide_problem(prs)
    slide_solution(prs)
    slide_features(prs)
    slide_architecture(prs)
    slide_stack(prs)
    slide_flow(prs)
    slide_status(prs)
    slide_next(prs)
    slide_close(prs)
    assert len(prs.slides) == 10
    assert all(slide.notes_slide.notes_text_frame.text.strip() for slide in prs.slides)
    prs.save(OUTPUT)
    print(f"Saved {OUTPUT}")
    print(f"Slides: {len(prs.slides)}")
    print("Speaker notes: present on all 10 slides")


if __name__ == "__main__":
    main()
