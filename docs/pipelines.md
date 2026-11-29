# Methods

What each step computes, in workflow order, with its parameters. How to run the steps is in
[webapp.md](webapp.md); the files they read and write are in [project.md](project.md). The staged (v2) detection,
which keeps every candidate with its call for the viewer and the annotation rounds and redoes only what is out of
date, is described in [pipeline_v2.md](pipeline_v2.md).

All measurements are made on native-resolution fields (default 2048 px ≈ 560 µm at
0.274 µm/px). Each field is read with a 128 px context margin so that objects at the
edge are segmented whole; an object is counted only when its centroid falls inside the field.
Colour deconvolution uses the Ruifrok–Johnston H-E-DAB matrix (`stainid.imaging.color`).

## 1. Slides to cores

| Step | Command | Notes |
|---|---|---|
| Register slides | *web app* (writes `slides.csv`) | TMA number and stain are guessed from each file name and confirmed by the user. |
| Find cores | `stainid dearray` | Fits an affine rows × columns lattice (`tma.rows` × `tma.columns`) to tissue components on a slide preview, then re-centres each core on local tissue so torn, partial and edge-clipped cores are recovered. Writes the core table and one grid picture per slide. |
| Attach TMA map | `stainid layout` | Joins donor, region, diagnostic group (and optional neuropathology) from `tma_layout.csv`. Replicate cores of a donor-region are numbered in file order. |
| Export cores | `stainid export` | Native-resolution core PNGs read directly from the scanner files. |
| Core QC | `stainid qc` | Tissue fraction and fragments, background brightness, hematoxylin / DAB OD quantiles, low-focus scanner tiles. |

QuPath alternatives for grid placement and export are in `tools/qupath/`.

## 2. Tiles — `stainid tiles`

Writes the core image table (`inputs.core_images`, one row per core and stain) and cuts every
core image into a grid of 2048 px squares (about 560 µm), keeping every square that holds tissue
(at least 0.5 %, about 1,600 µm²; edge slivers too: only their tissue counts in any area), including the narrower squares at the right and bottom image edges, so the whole core
is covered without overlap (`inputs.whole_core_manifest`). Tiles are named `…_W<row><column>`.
Every analysis runs on all tiles of every core; *Make results tables* (`stainid v2 measures`) pools them per core
and donor-region. The study aggregation (`stainid.analysis.aggregation`) keeps a `sampling_extent`
column: `whole_core`, and `whole_core_interior` (tiles at least half tissue; the rim sensitivity
analysis, since rim tiles carry about twice the AT8-positive fraction of interior tiles) and, when
tiles are classed as grey or white matter, `whole_core_grey`.

Projects analysed before whole-core analysis also have sampled-field tables
(`inputs.field_manifest`, `inputs.tile_manifest`). Nothing makes them any more; where they exist,
the squares that were sampled fields keep their names (`…_S01`) in the tile grid and the tables are
read only so that earlier labels, labelling sessions and training sets still find their fields
(`stainid.sampling.tiles`). An older `analysis.tiles: sampled_fields` setting is ignored.

**Labelling fields.** A field shown to people for labelling is one tile whose tissue (by detection's
tissue mask, else its preview's estimate) covers at least 10 % of a full tile's area
(`sampling.tiles.LABEL_TISSUE`): tiles at the rim are labelled too, and so are the cut-off tiles at a
core's right and bottom edge that hold that much, so a field need not be square; nearly empty tiles and
tiny slivers are not. In an image set a tile is measured against its own area (the images are the size
the lab chose). Sessions keep the fields they drew. New sessions draw fields only from cores that are ready (core picture exported, slide
calibrated, detection run on the core, the stain's model chosen; see `stainid.labels.readiness`);
the Labels page shows any other core with what is missing and the step that makes it.

## 3. Slide calibration — `stainid calibrate`

One DAB threshold per slide (TMA × stain), computed from tissue pixels pooled across every tile of
every core of that slide (every 64th tissue pixel of each tile's own area) and blind to diagnosis. The
excluded areas are left out — linear artifacts and folds (NeuN: linear artifacts only), the same masks
stage 2 finds on the same crops (tile plus its context margin), none of which depends on the threshold;
folds are dark and would raise it. The AT8 edge guard is not left out: it is decided from the pixels
above the threshold. `excluded_tissue_fraction` records the share left out (`--workers` reads several
core images at once):

```
threshold = max(Otsu(pooled DAB OD), median + 6 × MAD, 0.01 OD)
```

Every downstream rule is expressed relative to this threshold, so staining-intensity differences
between slides do not change what counts as positive. Slides that already have a threshold keep it
(`--redo` works it out again). The cohort's thresholds were calibrated again on 17 Oct 2026 on today's
tiles without the excluded areas (`data/analysis/v2_audit/recalibration.csv`, the table in
`slide_dab_calibration.excluded_out.csv`), installed for the clean re-run of 18 Oct 2026 (the 14 Oct table kept
as `slide_dab_calibration.before_v2b.csv`). Leaving the excluded areas out moves no threshold by more than 3.5 %, but
15 of the 39 earlier rows were stale (made from an earlier, smaller sample), among them LIP-6 6E10 (0.026 against
0.064 OD recalibrated) and LIP-1 AT8 (0.014 against 0.039). At the stale LIP-6 level the 6E10 split seeds were low
(h = the seed level), so single plaques were cut into 2–3 pieces and pale specks under 100 µm² were proposed by the
thousand (all rejected); at 0.064 the pale deposits keep their candidates (34 of 35 in the lower half of LIP-6 A-2, 50
of 55 in B-5, as before) and the plaques are whole, as on the other slides.

## 4. Exclusions

Applied before any measurement (`stainid.imaging.tissue`, `stainid.qc.exclusions`):

- non-tissue (brightness / saturation). For tissue **area** (the denominator of every density and
  area fraction) the bare glass is measured once per core image, in the slide margin around the
  core: some scanners render it light grey (about 230/255), darker than the fixed cut-off, so tissue
  is anything clearly darker than that glass, and enclosed holes up to ~10,000 µm² (vacuoles, small
  vessel lumens) count as tissue. Measuring the glass per field instead mistakes pale tissue (white
  matter, neuropil, vacuoles) for glass in fields that show none and undercounts their tissue;
- linear folds and cut lines;
- hematoxylin-dense fold bands (≥ 150 µm long, aspect ≥ 4);
- for AT8, chromogen rims along vacuoles and tissue edges;
- hematoxylin-negative Cellpose objects (vacuoles), which are dropped as nuclei.

## 5. Nuclei — `stainid nuclei`

Cellpose-SAM on the RGB field (diameter 30 px, flow 0.4, cell-probability 0,
minimum 50 px), saved as one label image per tile in `outputs.nuclei`, for every stain: NeuN
detection uses these cells as candidates, AT8 needs them, and 6E10 uses them for peri-plaque
nuclear features. This is the slow step (about 90 s per tile on an Apple GPU, about 4 s on an
NVIDIA A100-class GPU) and the only one that benefits from a GPU:

```bash
stainid nuclei --stain NeuN --stain AT8 --stain 6E10 --device cuda
```

With CUDA the arithmetic is the project setting `precision.cellpose` (CPU always runs fp32). Measured on
an A100-class card: `bf16` (the default, as in Cellpose-SAM itself) about 2.9 s per tile with about 1% of
cells different from fp32; `tf32` about 3.8 s with the fp32 masks cell for cell; `fp32` about 10 s. A
cohort should use one setting throughout (this one used `tf32`, matching its earlier fp32 masks). Use one
process per GPU with `--shard-index i --shard-count N`. The detection steps reuse the
saved outlines and run on the CPU.

## 6. Detection — `stainid v2 proposals`, `calls`, `outlines`

Detection is staged and keeps every candidate with its call ([pipeline_v2.md](pipeline_v2.md)):
*Find candidates* (stage 2) proposes every stained object of each core image generously, from several sources and DAB
levels per stain (for NeuN the DAB profiles, the Cellpose-SAM cells of Find nuclei and a DAB component tree; for 6E10
the deposit segmentation with touching plaques split, pale diffuse regions and the tree), measures it, and traces the
AT8 neuropil thread skeleton once ([Stage 2](pipeline_v2.md#stage-2-proposals)). *Decide* (stage 4) scores
every candidate with the stain's model and applies the stain's rules, and *Outline objects* (stage 3) draws Segment
Anything outlines around the likely objects. Every stage records what it was made from, so a new model, threshold or
setting redoes only the core images it changes.

## 7. Results tables — `stainid v2 measures`

Counts and areas are summed over tiles and replicate cores before densities are formed (numerator and denominator
pooled); per-object shape features are summarised by medians with minimum object counts. *Make results tables*
(stage 5) writes `results_core.csv` and `results_donor_region.csv`, with every stain, under `v2/measures/`
([pipeline_v2.md, Stage 5](pipeline_v2.md#stage-5-measures-and-the-mapping-to-the-current-tables)). The meaning of
every column is shown on the Results page and defined in `stainid.analysis.dictionary`.

## Models

| Key | Used by | Source |
|---|---|---|
| `neun` | NeuN identity | random forest trained on the project's reference labels (`stainid.stains.neun.classifier`) |
| `amyloid` | plaque identity + morphotype | bundle from `stainid.stains.amyloid.model.train_amyloid_bundle` |
| `tau` | tau+ neuron identity | random forest trained on reference labels (`stainid.stains.tau.classifier`) |
| `cellpose` | nuclei, NeuN candidates | pretrained Cellpose-SAM weights (tested with `cpsam_v2`) |
| `sam` | outlines | Segment Anything ViT-B checkpoint `sam_vit_b_01ec64.pth` |
| `plaque_cnn_dir` | Wong 2022 consensus / Plaquebox | published weights and normalisation files |
| `huggingface_home` | Phikon (`owkin/phikon`) | Hugging Face cache; run offline once populated |

Random-forest bundles depend on the stain protocol and scanner, so no weights ship with the
repository. Train them in the web app (Models page) or with `stainid training-set` and `stainid train`. Training reuses
the detection code to find candidates and compute their features, so a trained bundle drops into the pipeline unchanged
(see [webapp.md](webapp.md#training-a-model)). `stainid download-models` fetches the Cellpose-SAM, Segment Anything
and Phikon weights.
