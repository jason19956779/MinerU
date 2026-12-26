# Silver and gold review tools

These tools determine what MinerU can claim about accuracy. Treat a change to a question, image, key binding, candidate selector or scorer as a potential change to the measurement.

## Golden Reviewer

Launch Golden Reviewer from the repository root with `python -m tools.hybrid_series.review_gold_gui --pack PACK_ID --gui`. The standard launcher selects a local port and opens the browser. Use a working pack and preserve the original answers when revising evidence. The name applies to the gold review interface. Existing pack IDs, label formats and module paths stay unchanged.

## Ownership

| Responsibility | Maintained entry points |
| --- | --- |
| Paragraph sampling, crops and scoring | [benchmark](benchmark_paragraph_linking.py), [generator](prepare_silver_crops.py), [reviewer](review_silver_dataset.py) |
| Gold task construction | [pack generator](hybrid_series/prepare_gold_tasks.py), [PDF audit](hybrid_series/pdf_layer_audit.py), [table renderer](hybrid_series/md_table_render.py) |
| Decisions and evidence display | [terminal and Tk](hybrid_series/review_gold_gui.py), [browser](hybrid_series/web_review_gui.py) |
| Development OCR and footnotes | [reviewed OCR modules](hybrid_series/reviewed_ocr/), including live capture, replay, marker probes, preparation and G07–G09 scoring |
| Frozen inputs and history | [catalog CLI](benchmark_lab.py) and [storage contract](../benchmark/README.md) |

Run Python modules from the project root. Use `python -m tools.review_silver_dataset --gui` or `python -m tools.hybrid_series.review_gold_gui --pack PACK_ID --gui` on a working copy. Select a pack explicitly. The historical all-packs shortcut covers G01 through G05. Use the task-specific scorers for transcript comparisons and markers.

## Requirements for new or revised tools

1. **Choose the sample before showing output.** Define the unit, question, valid answers and what a wrong answer costs a reader. Sample physical pages independently of detection. Include missing content and negative controls. Record family, split, inclusion reason, seed and exclusions. Separate challenge cases from prevalence estimates.
2. **Preserve evidence identity.** Bind decisions to PDF digest, physical page, region and coordinate convention, question version, candidate mapping and source capture. Display numbers may change. A decision must still identify the same evidence after sorting, resuming or moving a pack.
3. **Keep silver separate.** Save predictions, generation method and confidence independently. Use disagreements to prioritize review. Hide proposed answers, engine identity and rationales until a blind decision is recorded. Save randomized candidate order. Provide both, neither, uncertain and skip as distinct outcomes.
4. **Show what the reviewer needs.** Keep the exact question and available answers visible. Highlight outside the text. Offer a detailed crop, context and full page with zoom. Include adjacent pages for links. For a suspected footnote show both columns, preceding body, separator and page bottom. Ask separately about role, visible marker and continuation. Allow a correction or unreadable symbol. Never turn an empty Other answer into a marker guess.
5. **Protect decisions.** Save atomically, resume without repeating completed items and retain original answers, notes, disagreement and adjudication. Refuse duplicate or stale identities. Freeze the old pack before regeneration or correction. Create a new revision for changed evidence and re-review affected questions. Legacy tools may replace their working answer on correction. The archived revision is the recovery point.
6. **Score only resolved properties.** Require a human judgment against the PDF for gold. A rejected pair supplies no accepted transcription. A missing prediction against a known reference is an error. Distinguish that from an unknown reference. Report sampled, verified, unscored, missing and failed counts with per-document breakdowns. Test omissions, duplicates, ordering, numeric signs, math and ownership separately. Never credit a replay selection as a delivered Markdown match.

## Reviewing a tool change

Write down the affected decision and one counterexample. Use synthetic fixtures to check alignment, blinded order, all answer states, keyboard and GUI parity, resume, mismatched evidence and scoring. Replay a frozen pack and compare case identities, crops and decisions before comparing totals. Preserve the old protocol if historical scores would change. Document any remaining gaps before using results for promotion.

```sh
python -m pytest tests/unittest/test_review_silver_dataset.py tests/unittest/test_hybrid_gold_review.py tests/unittest/test_benchmark_lab.py
```

Follow the [experiment policy](../experiment/README.md#human-in-the-loop-verification). Keep PDFs, notes, labels and private cases out of shared tests and Git.
