# Silver and gold review tools

These tools determine what MinerU can claim about accuracy. Treat a change to a question, image, key binding, candidate selector or scorer as a potential change to the measurement.

## Golden Reviewer

Use Golden Reviewer to establish what the **visible PDF** says. Each answer verifies only the property in the question. For example, a correct table value needs the requested row and column, and a correct subscript says nothing about the adjacent measurement.

### Open or resume a review

Run from the MinerU repository root. Replace `PACK_ID` with the working folder name under `benchmark/work/review/hybrid_series/gold_verification/`. Use the project Python environment. The standard launcher chooses a local port and opens the browser.

```powershell
.venv/Scripts/python.exe -m tools.hybrid_series.review_gold_gui --pack PACK_ID --stats
.venv/Scripts/python.exe -m tools.hybrid_series.review_gold_gui --pack PACK_ID --gui
```

Check the pack name, question count and missing images before starting. For packs with system proposals, add `--blind` to the GUI command for independent review. Source-only packs such as G18 already hide predictions. Never point the GUI at a frozen archive.

### Answer one case

1. Read the question and instructions above the evidence. Follow the choices on screen. The shortcuts below describe G18-style source questions. Older packs can assign different meanings to the numbers.
2. Inspect the blue box. Use **V** for detail, **F** for the full page, **X** for adjacent pages when available, and **+** or **−** to zoom. Check table headers, column breaks, captions and footnote context before answering.
3. Press **1**, type the requested answer, then press **Enter** in the editor or click **Save & next**. Preserve signs, case, scripts, punctuation and units as requested. For a form with several fields, complete the required fields and leave inapplicable optional fields blank. **Save draft** keeps the case open. If the case stays open, check the validation message and submit the answer.
4. Select **2 — Cannot tell** when the evidence is ambiguous or **3 — Wrong region** when the target is misplaced. Both record an unresolved decision. **S** skips the case without a decision. Never guess or use a model answer to fill a gap.
5. Use **B** to go back within the session. Use **Q** outside the editor to quit. Rerun the same GUI command to resume unanswered cases. A completed queue normally opens no browser. Use `--stats` to confirm the remaining count.

### Verify and freeze the standard

1. Before review, freeze the question pack with its schema, source identities, questions and images. After review, preserve the working pack including `gold.jsonl` under a different snapshot ID. Use the [benchmark freeze procedure](../benchmark/README.md#storage-and-identity) with a fresh ID each time. Drafts and session save counts cannot establish completion.
2. Match decisions to the frozen tasks by stable ID, source hash and physical page. Verify question and image integrity, one decision per task, allowed labels and required text. Investigate missing or duplicate records. Count uncertain and wrong-region decisions separately. The [G18 checks](../experiment/hybrid_v2/RELEASE_ROADMAP.md#verify-g18-with-golden-reviewer) illustrate this distinction.
3. Compare suspicious answers with the page and ask the reviewer to resolve discrepancies. Preserve the original answer, evidence, correction and reason. If the evidence or question changes, issue a new task and review it again. Use `--re-review` only on a separate editable copy after freezing the original because saving can replace an existing answer.
4. Freeze a versioned reference file and its digest with the eligible properties, exclusions and adjudications. Check the digest before scoring. Use the task-specific scoring procedure against delivered Markdown in both modes. The GUI's reviewed count and proposal agreement do not measure transcription accuracy.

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
