# Four-Dataset Stratified Baseline Subset

## Goal

Generate a deterministic quick-evaluation subset for SD, SZ, PEMS08, and
UrbanEV that can finish within an approximate 30-minute inference budget while
retaining coverage of different test periods and traffic/load levels.

## Sampling design

- Select 64 prompt records per dataset, 256 records in total.
- Split each dataset's ordered test windows into 8 equal chronological strata.
- Select one window from each time stratum with NumPy RNG seed 42.
- Within each selected window, sort nodes by their latest denormalized input
  value, split them into 8 equal load strata, and select one node from each.
- Keep the selected records ordered by window index and node index so results
  remain easy to audit.

The default therefore forms an 8 time strata x 8 load strata sample for every
dataset. The sample count remains configurable and must be a perfect square so
the same two-dimensional design can be preserved (for example, 16 or 64).

## Data alignment

Only prompt JSON subsets are required. Each prompt ID encodes its original
window index and node range, and `run_transllm.load_st` uses those fields to
look up the matching record in the original test PKL. The source JSON and PKL
files remain unchanged.

## Outputs

For each dataset, generate:

- a sampled prompt JSON;
- a manifest JSON recording the source paths, seed, strategy, selected window
  indices, node indices, load-stratum assignments, and record counts.

Also generate a combined manifest summarizing all four datasets and total
records. Refuse to overwrite existing non-empty outputs unless explicitly
requested.

## Validation

The generator must verify:

- prompt IDs match the expected format;
- every candidate window contains the configured node count;
- all selected prompt IDs are unique;
- each dataset contributes exactly 64 records by default;
- every chronological and load stratum contributes exactly one selection per
  selected window as specified;
- selected IDs resolve to valid original PKL window indices and node ranges;
- repeated runs with the same seed produce byte-identical JSON outputs.

## Evaluation use

The four-dataset evaluator will accept the generated prompt paths while still
using the original PKL files. The model and graph tensors are loaded once for
all datasets. If a calibration run shows that 256 records exceed 30 minutes,
the same generator can produce 16 records per dataset without changing the
sampling method.
