# Depth-refinement comparison in MP-SfM (paper and supplementary tables)

All rows use SuperPoint+LightGlue and MoGe-2 depth and differ only in the depth refinement:

| Row   | Config                                   | Depth unknowns / image |
|-------|------------------------------------------|------------------------|
| Scale | `paper/repr-sp-lg_moge2-noint`           | 1 (log-scale)          |
| Dense | `paper/repr-sp-lg_moge2`                 | ~1.6M (normal integration) |
| Basis | `paper/repr-sp-lg_moge2-basis-ridge-freeoff` | 17 (log-scale + 16 basis coefficients) |

The basis row requires pycolmap built from the COLMAP fork branch `mpsfm_depth_basis`
(adds `pycolmap.create_depth_basis_bundle_adjuster`).

Every number is the mean of three runs: the base config and its `-rep1` / `-rep2` copies, which
only exist to give each run its own output directory.

    scripts/paper/run_repeats.sh                              # all test sets, 3 runs each (resumable)
    python scripts/paper/make_supp_table.py --ours NAME > sfm-table-supp.tex  # NAME: row label of the basis method

`make_supp_table.py` averages the runs that are complete for each test set and marks test sets with
fewer than three runs with a dagger.

Other configs in `configs/paper/`:
- `repr-sp-lg_moge2-basis*`: ablations of the basis (rank `-r0/-r4/-r8`, unwhitened PCA `-pca*`,
  prior strength `-w-t*`, offset handling `-ridge`, `-ridge-fixoff`). tau_beta was tuned on the
  ETH3D scenes bridge, exhibition_hall, living_room and terrains only.
- `time-*`: copies of the three rows used for the timing measurements.

Paths: benchmark data, caches and results default to `local/benchmarks/` and model weights to
`local/weights/`. Set `MPSFM_BENCHMARKS_DIR` and `MPSFM_WEIGHTS_DIR` to move them, or override one
directory with `MPSFM_{ETH3D,SMERF}_{DATA,CACHE,EXP}_DIR` (for example to reuse prepared data
with fresh caches).
