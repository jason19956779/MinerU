# MinerU benchmark data

Keep the evidence here, candidate code in [experiment](../experiment/README.md), and reusable [review tools](../tools/REVIEW_DESIGN.md) under tools. Only this guide and the ignore rules belong in Git. Back up the private files separately. An archive on the same drive does not protect against disk failure.

## Storage and identity

Use one local SQLite catalog for file identity, review coverage and longitudinal measurements. Transactions and unique keys protect imports. Retain the original files so reviewers can open a PDF, inspect a crop and recompute a score without extracting database blobs. Use CSV for exchanging selected results locally. Add DuckDB if repeated analytical scans become expensive.

| Location | Purpose |
| --- | --- |
| `archive/<id>/` | Frozen files. The legacy snapshot mirrors historical relative paths, including scripts and reports needed to interpret old runs. Never run scripts in place. |
| `manifests/<id>.json` | File sizes and SHA-256 digests. Preserve these together with the archives. |
| `catalog.sqlite3` | Rebuildable index of snapshots, files, documents, reviews and measurements. |
| `work/review/` | Editable copy of the review packs, PDF inputs, captures and supporting reports. Freeze corrections under a new ID. |
| `work/<run>/` | New results before acceptance. Give each run a unique directory. |

Run commands at the repository root with the project environment active.

```sh
python -m tools.benchmark_lab verify
python -m tools.benchmark_lab history
python -m tools.benchmark_lab freeze study-01 benchmark/work/study-01
```

Verify checks every file and imports missing snapshots. A fresh catalog can be rebuilt from the manifests and archives. Existing names cannot be reused. A failed or interrupted copy may leave a partial directory. Inspect it and preserve the source before recovery. A manifest mismatch is a failure. Do not regenerate hashes to mask it.

The following commands initialize a new review workspace from the local legacy snapshot. Skip them for an existing workspace. Checkout refuses to overwrite edits. Without `--review` it restores explicitly selected historical inputs into `experiment/` for old scripts that require their original paths.

```sh
python -m tools.benchmark_lab checkout --review legacy benchpdf benchpdf-hybrid hybrid_series/gold_verification
python -m tools.benchmark_lab checkout --review legacy hybrid_series/E00_corpus_and_oracles/reports hybrid_series/E02_corruption_and_routing/reports
python -m tools.review_silver_dataset --stats
python -m tools.hybrid_series.review_gold_gui --pack G09_hybrid_v2_footnote_markers --stats
```

The catalog indexes the legacy split manifest, paragraph decisions and schema-based packs in their original directory layout. Other formats are inventoried by path and digest. The original 35 locked documents have informed development. Use them for regression only. The reviews table records provenance and answer status, including automated G02. Count human verification per question after inspecting the pack and evidence. Never infer it from file names, approval status or row counts.

## Comparable measurements

Put a UTF-8 `measurements.jsonl` at the root of a run before freezing it. Each line records one measurement and points to a file in that run. For example, a synthetic result could use this schema.

```json
{"protocol":"paragraph-v1","reference_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","split":"dev","metric":"exact","unit":"matches","run":"run01","arm":"candidate","value":8,"denominator":10,"evidence":"score.json"}
```

Use a digest of the frozen reference inputs. Retain their identities and digest recipe in the study. The [Hybrid v2 driver](../experiment/hybrid_v2/review.py) hashes the ordered task, decision, schema and mapping digests. Change the protocol for different scoring, sampling, normalization or render rules. Match protocol, reference, split, metric, unit, coverage and execution conditions before comparing runs. Store counts and positive denominators for rates. Omit the denominator for direct measurements. Omit unscored measurements and record why in the evidence. Distinguish replay from live parsing. Include commands, baseline, model versions, revisions, local changes, hardware, failures, timing and per-run output hashes in new studies.

```sql
SELECT snapshot, run, arm, value, denominator, evidence
FROM measurements
WHERE protocol = 'G08-v1' AND metric = 'normalized_live' AND split = 'dev'
ORDER BY reference_sha256, run;
```

See the [Hybrid v2 review plan](../experiment/hybrid_v2/README.md) for the first comparison. Historical reports with incompatible definitions remain available as evidence without a fabricated common score.
