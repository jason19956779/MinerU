# MinerU Project Coding Standards

## PDF-to-Markdown Priorities

**Accuracy is MinerU's primary KPI.** A reader should be able to use a journal article's Markdown without checking every claim, equation or table against the PDF. Aim for an extremely low error rate across document families. A speed gain cannot justify silently losing or changing source content. Treat PDF-to-Markdown improvement as a constrained multi-objective optimization problem governed by Pareto dominance (see [Optimize on the Pareto frontier](#6-optimize-on-the-pareto-frontier)).

Apply these principles when designing, implementing and reviewing PDF changes. State the reader-visible problem, the affected paths and the evidence that would justify the change. Use focused checks during development. Apply the full comparison below before promoting a change to a production default.

### 1. Measure accuracy against the source

- Trace errors from the visible PDF through recognition, `ModelJson`, `MiddleJson` and the delivered Markdown. Check default and full rendering against their respective inclusion rules. Count omitted, invented, duplicated and reordered content.
- Report character error rate as `(insertions + deletions + substitutions) / reference characters`. Track errors that change meaning separately. Check signs, numbers, units, math symbols, subscripts and superscripts, table values under the correct headers, reading order, caption ownership and footnote anchors. A value in the wrong cell is wrong even when every digit survives.
- Use model confidence, baseline agreement and automated checks to find cases for inspection. Verify correctness against source-backed references. Investigate critical regressions individually and keep the affected baseline when evidence is inconclusive.

### 2. Improve speed while preserving fidelity

- Profile the complete parse and render path. Measure native PDFs, scans, mixed pages, math, complex tables and multi-column layouts separately. Pair baseline and candidate on identical inputs, page ranges, options and hardware. Separate cold start from warm throughput and report median and p95 latency, failures and fallback frequency.
- Require exact output parity for speed-only changes. Treat any change to recognition, routing or content as a quality experiment. Measure both the work avoided and errors introduced by each shortcut.

### 3. Require repeatable transcription

For each representative PDF and configuration in a release comparison, run ten independent end-to-end parses with result-cache reuse disabled. Fix input bytes, code, dependencies, model weights, settings, device and execution provider. Require **10/10 byte-identical Markdown outputs** per render mode. Compare ordered `MiddleJson` content, structure, links and asset digests as well. Exclude only documented volatile run metadata. Preserve punctuation, whitespace, ordering and symbols in the comparison.

Record each run's hashes. On divergence, locate the first differing stage and retain a minimal reproducer. Test process restarts, batch or window sizes, sync and async paths, and different providers separately where relevant. Report any untested configuration explicitly.

### 4. Keep the architecture adaptable

Follow [implementation ownership](#1-implementation-ownership). Keep DocVortex independently usable. MinerU supplies OCR, VLM and the SaT ONNX resolver through explicit interfaces. Preserve source regions and reading order across stages. Make each routing decision and fallback traceable, independently testable and reversible. Prefer evidence from the document over publisher names, filenames, page numbers or memorized text. Exercise counterexamples from other journals, languages and layouts.

### 5. Use the experiment lab to make decisions

- Develop new Hybrid candidates in [experiment/](experiment/README.md). Store versioned evidence, review packs and comparable run history in [benchmark/](benchmark/README.md). Maintain reusable sampling, review and scoring tools under [tools/](tools/REVIEW_DESIGN.md). Keep production independent of the lab. Promote a validated change with its regression tests only after the release comparison passes.

- Before tuning, record the hypothesis, production baseline, acceptance criteria and failure conditions. Change one factor at a time, then check interactions. Distinguish frozen replay from live parsing and reviewed development examples from independent evaluation. A repeatable error is still an accuracy failure.
- Sample pages independently of detector output so missed regions count. Split by document family before tuning. Keep challenge cases separate from representative samples. Preserve original reviewer decisions and uncertainty. Treat a holdout used for tuning as regression data and reserve new families for evaluation.
- Follow the [experiment policy](experiment/README.md). Record both repositories' revisions and local changes, the packages actually loaded, input and model hashes, commands, environment, outputs and timings. Keep private evidence local. Report per-document and per-category results, counts and denominators, coverage, uncertainty and failures. Missing evidence is unscored. A required check that fails or lacks evidence prevents promotion.
- Conclude with a decision to adopt, revise or reject, the remaining risks and the next test. Turn confirmed failures into regression cases. Keep experimental behavior separate from the released Hybrid baseline until the evidence supports promotion.

#### Human-in-the-loop verification

**Human verification is central to MinerU's experiment lab. The Python tools that prepare evidence, collect decisions and score results are core MinerU components.** Maintain them with the same care as the transcription pipeline.

- Follow the [silver and gold review workflow](experiment/README.md#human-in-the-loop-verification). Use silver labels to explore errors and prioritize review. Count a label as human-verified gold only for the question a reviewer resolved against the source. Automated checks and model agreement cannot confer that status.
- Design the review task alongside the experiment. Show the exact question, the target region and enough surrounding PDF content to answer it. Let reviewers flag insufficient evidence. Preserve original answers, corrections and unresolved cases across regeneration and resume.
- Evaluate production accuracy against frozen, independently reviewed references that cover the affected behavior. Reuse suitable existing gold labels. Report automated results, human verification coverage and unresolved cases separately.
- Keep reusable review tools and tests under version control. Review changes to task generation, displays, label formats and scoring for their effect on past decisions and benchmark comparability. Test with synthetic examples and keep private reviewer data local.

### 6. Optimize on the Pareto frontier

PDF-to-Markdown transcription is a constrained **multi-objective optimization (MOO)** problem, not a single-scalar tuning task. Gains on one content class, document family, or runtime metric frequently risk regressions elsewhere. Do not hide regressions inside a weighted average; preserve the full objective vector and make promotion decisions using Pareto dominance. See [docs/proposals/hybrid-v3/regime-pareto-design.md](docs/proposals/hybrid-v3/regime-pareto-design.md) for the full structural design covering the `Identify → Route → Conquer` regime architecture, cross-modal native/VLM synergy, and repository ownership boundaries.

#### Constrained multi-objective formulation

- **Hard feasibility constraints (must hold before a candidate enters the frontier):** Schema 2.0 protocol validity, zero unhandled errors or silent error swallowing, architectural ownership (`DocVortex` zero-ML independence and relative internal `MinerU` imports), zero unapproved regression on frozen human-verified gold references, and the [10/10 repeatability check](#3-require-repeatable-transcription) at release promotion.
- **Primary fidelity objective vector (tracked per content class and document family):**
  1. Prose fidelity (spelling, ligatures, diacritics, Unicode mapping, hyphenation across line breaks).
  2. Math fidelity (inline and display delimiters, symbols, signs, subscripts, superscripts, font/operator styles).
  3. Table fidelity (rectangular structure, cell-to-header alignment, spans, numeric conservation).
  4. Visual ownership and reading order (figures, charts, captions, footnotes, endnotes, multi-column flow).
  5. Chrome separation across `default` and `full` render modes (headers, footers, page numbers, watermarks vs body content).
  6. Out-of-sample generalization across held-out document families.
- **Secondary operational objective vector (trade-off and tie-breaking axes once fidelity constraints hold):** warm median and p95 latency, compute/VRAM/GPU-unit cost, fallback frequency, and architectural simplicity/reversibility (fewer rules, lower maintenance surface, explicit kill-switches).

#### Pareto decision rules

- **Strictly dominating candidate → adopt.** A candidate strictly dominates the incumbent when it is feasible, no worse on every objective axis, and strictly better on at least one axis with zero confirmed regressions and zero unresolved uncertainties. Promote it with regression tests and an explicit rollback path.
- **Pareto-dominated candidate → reject.** Reject any candidate that regresses a primary fidelity objective without an accepted trade-off, or trades primary fidelity for secondary speed or simplicity. Record the negative result and counterexamples so future iterations do not repeat it.
- **Non-dominated technical trade-off → push the frontier before escalating.** When a candidate improves one objective axis while regressing another (for example, higher recall on one document family causing false triggers on another), neither merge it nor ask the human to choose a lesser evil. Diagnose the counterexamples, tighten gating or document-evidence guards, and re-evaluate to shift the frontier outward.
- **Irreducible Pareto frontier → human preference selection.** Escalate to the human only when two feasible candidates remain mutually non-dominated due to a genuine preference or policy trade-off (for example, ambiguous chrome/label visibility, formatting policy, or an accuracy-versus-compute weighting).
- **Lexicographic quality-first rule & autonomous escalation.** Always prefer the option that delivers the highest transcription quality. Only when two options achieve the same high quality should you choose the option that takes less time to transcribe. Decide autonomously whenever objective evidence or blind visual judging selects the winner; call **Golden Reviewer** (with runnable `--stats` and `--gui --blind` commands per [tools/REVIEW_DESIGN.md](tools/REVIEW_DESIGN.md)) only for genuine preference trade-offs or uncertain diffs.

#### Pareto-guided agentic self-improvement loop

1. **Diagnose and hypothesize.** Surface concrete source-versus-Markdown defects from frozen gold checks, automated invariants, and blind visual audits on held-out PDFs. Before editing, state the target objective axis, explicit non-regression axes, and expected operational impact.
2. **Batch orthogonal experiments.** Group independent candidate arms into warm accelerated GPU runs (such as remote GPU `vllm` FP16 batches) to amortize startup cost and explore multiple hypotheses at high throughput. Keep unvalidated candidates behind explicit opt-in flags; reserve target local-hardware checks for release gates.
3. **Evaluate full diffs across the objective vector.** Diff `default.md`, `full.md`, and `MiddleJson` against the incumbent frontier across both frozen benchmarks and unseen document families. Score every substantive diff with deterministic oracles plus strictly blind multimodal visual judges (neutral item IDs, randomized candidate order, hidden keys, high-resolution full-page and crop renders) returning `win`, `loss`, `tie`, or `uncertain`. Report objective axes separately and keep missing evidence unscored.
4. **Update the frontier and triage.** Auto-adopt strictly dominating changes with regression tests; auto-reject dominated arms; iterate on non-dominated technical trade-offs to eliminate regressions; compile remaining `uncertain` or irreducible policy trade-offs into a blind side-by-side Golden Reviewer pack with exact runnable `--stats` and `--gui --blind` commands per [tools/REVIEW_DESIGN.md](tools/REVIEW_DESIGN.md).
5. **Stop only at explicit exit conditions.** The autonomous loop hands control back to the human only when:
   - **Frontier convergence:** no remaining actionable diffs and no new defects found by automated checks or blind visual audits on held-out families;
   - **Human preference selection:** irreducible non-dominated trade-offs or uncertain diffs remain compiled in a blind Golden Reviewer pack awaiting human review; or
   - **Governance gate:** an action requires explicit approval (release repeatability verification, commits/tags/pushes, or pruning dormant code without a golden-verified baseline).

## Development Environment

Use **uv** to manage Python virtual environments and dependencies.

```bash
# Create a virtual environment in the project root
uv venv .venv

# Activate the virtual environment
source .venv/bin/activate

# Install dependencies
uv pip install -e ".[dev,test]"
```

Run Python code from the `MinerU` project root.

```bash
.venv/bin/python -m mineru.path.to.submodule
```

## GitHub Issue and PR Guidelines

When working on GitHub issues, avoid keywords in commit messages and PR descriptions that automatically close issues on merge.

Do not use any of the following.

- `fixes #123` / `fix #123`
- `closes #123` / `close #123`
- `resolves #123` / `resolve #123`

Reference issues using wording that leaves them open on merge.

- `Refs #123`
- `Related to #123`
- `Issue: #123`

## Reviewing Requirements, Designs, and Fixes

These guidelines apply to issue analysis, PR reviews, code reviews, and routine discussions about project behavior. The goal of a review is to determine how to solve the user's problem. Checking whether a patch fits the current implementation is only part of that work.

### Review the Requirements Before the Implementation

- Answer four questions separately. What is the user trying to accomplish? Should the feature exist? Does the current behavior fail to meet a reasonable requirement? Does the proposed change solve the problem? Passing tests alone does not justify merging a change.
- Establish who the user is, what input they provide, what action they take, what output they expect, and what happens if it fails. Then decide whether the issue is a genuine defect, a usability improvement, an expansion of capabilities, or an unresolved design trade-off. Assess urgency separately from whether the defect is real.
- Use existing code, tests, documentation, and accepted ADRs as evidence of past intent and compatibility costs. Evaluate the merits of the current design and challenge the assumptions in both the PR and the existing logic. The user's explicit, current product decisions take precedence over historical conventions.
- For proposed and existing features, ask whether they have distinct use cases, whether users can achieve the same result by combining existing interfaces, whether they duplicate existing responsibilities, and whether the maintenance cost exceeds the benefit. Consider declining a feature or narrowing, consolidating, or removing an entry point before adding more edge-case behavior.
- Evaluate the user's objections independently. Explain the rationale for a design when the evidence supports it, and verify assumptions before accepting them, even when they agree with the user's objection.

### Distinguish Symptoms, Root Causes, and Responsibilities

- Trace calls, state, outputs, and error propagation from the actual entry point. Identify the trigger, the mechanism that amplifies the problem, and the symptom the user sees. If the original exception, logs, or incident details are missing, state what is unknown. Do not infer the root cause from the final error message alone.
- For threads, asynchronous tasks, engines, and subprocesses, examine how each lifecycle relates to the host process. Determine who detects failures, stops accepting work, handles in-flight tasks, invalidates caches, and owns recovery. Verify service availability independently of whether the process is alive. A shared library must leave decisions about terminating the host process to the host.
- Distinguish a normal local fallback from a loss of capability across the service. If a core dependency fails, swallowing exceptions, retrying, or switching to a less capable backend is insufficient grounds for reporting success. Base any decision to degrade service and how to report it on explicit product semantics.
- Treat filenames, extensions, and pattern matches as clues. Check the actual path type, content signature, and container structure, and test for false positives and false negatives. Reusing an existing heuristic demonstrates consistency. Validate the policy on its own merits.
- Evaluate input recognition, parse validity, and batch failure policy separately. Explicitly supplied files and files discovered in a directory may use different error policies. Define when to skip an input, report an item-level failure, continue processing, or abort the batch. Reporting complete success after silently skipping all errors is prohibited.
- Distinguish reading incrementally, saving the current excerpt, and exporting the complete output for a specified range. Evaluate character budgets, continuation behavior, asset materialization, and overwrite rules for each operation independently, even when their options share names like `format` or `output`.
- Define whether single-file or batch behavior depends on the original input form, the number of inputs after expansion, or an explicit mode. Evaluate whether an existing file can be overwritten using those semantics and the user's chosen output target. An overwrite alone is insufficient evidence of data corruption. Expanding a batch to a single input must not implicitly change its output contract.

### Decide the Scope of a Fix After Evaluating Design Trade-offs

- A minimal fix assumes that the requirements and responsibilities already make sense. Compare keeping the current behavior, leaving the issue unfixed or removing redundant functionality, making a targeted fix, and consolidating or refactoring the existing design. Optimize for fewer overall rules, simpler state, and lower maintenance costs. Consider the number of changed lines alongside those costs.
- Prefer a targeted fix when the design is sound and the problem is local. If existing semantics conflict or responsibilities are mixed, assess the design before choosing a fix. Check which historical behaviors callers actually rely on before treating them as compatibility requirements.
- Emergency mitigation and a complete fix can happen in stages. Explain what the patch addresses, what gaps remain, and what completion requires, including dependency releases, deployment, and integration with the relevant lifecycle. Evaluate exception classification, root-cause remediation, and full recovery as separate outcomes.
- Analysis may challenge the existing design, while implementation must stay within the user's authorized scope. When the user requests analysis only or limits the fix to specific issues, respect those limits. For new product semantics, explain the evidence, trade-offs, and recommendation before proceeding. Treat assumptions raised in discussion as provisional.

### Validate Conclusions With Counterexamples

- Define the acceptance matrix using the platforms and backends the project actually supports and the user's goals. On Windows, use TurboMind as the supported LMDeploy baseline. Passing on the PyTorch backend is optional for Windows LMDeploy acceptance. For failure-handling work, verify failure propagation, rejection of new work, task cleanup, and recovery. Keep the scope focused on failure handling and avoid expanding it to fix every underlying crash cause or enable unsupported combinations. Evaluate additional diagnostic failures before treating them as release blockers.
- After reproducing the symptom, check whether the expected behavior is itself reasonable. A failing test that only encodes the PR author's assumption is insufficient evidence of a product defect.
- Alongside positive cases, prioritize counterexamples that could invalidate the proposal. Include valid inputs with unusual names, invalid inputs with ordinary names, transitions between single-item and batch behavior, partial success, dependencies that fail partway through, different orderings of mixed errors, and existing fallbacks that work as intended.
- Test doubles must preserve the actual protocol, exception inheritance, call order, and lifecycle. Verify the code snapshot and dependency versions used for testing. Distinguish static analysis, synthetic replay, actual parsing, and verification on real hardware.
- When injecting faults, verify the actual execution stage. A task in the `running` state is insufficient evidence that the underlying engine is performing inference. Distinguish engine failure with a live host, a process crash, and deliberate resource disruption by the test. A crash produced by unsafe fault injection cannot establish the root cause of the original incident. Do not relax assertions to count recovery in a different scenario as a pass.
- Check the reports, full logs, and actual artifacts during acceptance. Investigate unhandled exceptions after a success report, duplicate error logging, or verification that covered the wrong execution stage. Preserve logs for handled failures so reviewers can verify how the operation ended.
- Test counts, successful builds, and passing CI only show what those checks covered. Assess whether the requirement is necessary, whether the proposal is the best option, and whether delivery is complete on their own merits.
- State separately whether the requirement is valid, whether to retain the existing design, what the defects and priorities are, how well the proposal works, what alternatives are available, and where the evidence is limited. Recommend deferring a decision, applying only a mitigation, or redesigning when appropriate.

## Import Guidelines

Use **relative imports** between submodules of `mineru`. Absolute imports such as `import mineru.xxx` are prohibited for internal modules.

```python
# Correct relative imports
from .base import DocumentParser
from ..render import RenderMode

# Prohibited absolute imports of internal modules
from mineru.api.base import DocumentParser
from mineru.render import RenderMode
```

Use absolute imports for third-party dependencies, such as `from loguru import logger`.

## Formatting

- Use **ruff** for formatting.
- Enable automatic formatting on save.
- Enable automatic import organization on save.
- Set the line width to **128**.

## Lint Rules

Enable the following rule sets.

- **C** covers complexity and coding conventions, including mccabe and pycodestyle conventions.
- **E** covers pycodestyle errors.
- **F** covers pyflakes checks.
- **W** covers pycodestyle warnings.
- **ANN** covers type annotations via flake8-annotations.

Ignore the following rules.

- **C901** flags overly complex functions. Allow complexity where necessary.
- **ANN204** requires return type annotations for special methods. Allow methods such as `__init__` to omit them.
- **ANN401** disallows the `Any` type annotation. Allow it.

## Programming Principles

### Prefer Deterministic Code

Agents use static analysis to understand code. Avoid dynamic patterns such as runtime registration, monkey patching, and `globals()`. Use explicit mappings.

```python
# Static analysis cannot trace this registration
registry.register(MyParser)

# Explicit mapping
TIER_TO_EFFORT: dict[Tier, AnalyzeEffort] = {
    "flash": "flash",
    "basic": "medium",
    "standard": "high",
    "advanced": "xhigh",
    "hybrid": "hybrid",
}
```

### Keep Module Entry Points Consistent

Each module's `__init__.py` must explicitly define `__all__` so agents can quickly identify the module's public interface.

```python
# mineru/parser/__init__.py
from .base import DocumentParser, ParseResult

__all__ = ["DocumentParser", "ParseResult", "parse", "parse_async"]
```

### Use Explicit Types

Public functions must have complete type annotations. Avoid passing internal configuration through `**kwargs: Any`.

```python
# Agents cannot tell which arguments are valid
def parse(path, **kwargs): ...

# Explicit parameters and return type
def parse(
    path: str | Path,
    *,
    tier: Tier = "standard",
    ocr_mode: Literal["auto", "txt", "ocr"] = "auto",
    image_analysis: bool = True,
    page_range: str = "",
) -> ParseResult: ...
```

### Isolate Side Effects

Module-level code must avoid implicit side effects such as reading environment variables, creating directories, and registering handlers. An `import` should only define symbols.

```python
# Runs on import
os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)

# Runs when needed
def parse(...):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
```

### Load Heavy Dependencies Lazily

Importing the public API must avoid loading heavy dependencies such as torch and transformers. Import heavy dependencies inside functions as needed.

```python
# The public API can import lightweight dependencies such as backend.analyze
# (which defines doc_analyze) at module scope. Import heavy dependencies such
# as torch and transformers inside functions as needed.
class MinerUParser(DocumentParser):
    def parse(self, path: str | Path, *, page_range: str = "") -> ParseResult:
        from docvortex.document.pdf import PDFDocument  # Load PDF support when parsing begins

        ...
```

## DocVortex and MinerU Document Architecture

### 1. Implementation Ownership

`docvortex` exclusively owns native document parsing, basic PDF access and classification, shared document types, deterministic post-processing (including `docvortex.postprocess.hybrid` role/view projection, caption split planning, shaded-container extraction, and the pluggable `ContinuationResolver` interface, with zero ML weights), assets, seven general-purpose rendering formats, and export implementations. It must remain independent of MinerU.

MinerU retains OCR, VLM, and Hybrid inference (`hybrid_candidate.py`, `layout_rescue.py` borderline `text` block rescue, and `paragraph_continuation.py` `SaTOnnxResolver`), model lifecycle management, LLM augmentation, tier policies, CLI, API, Gradio, and Doclib. It uses DocVortex capabilities exclusively through public interfaces.

### 2. Routing

`backend/analyze.py:doc_analyze()` is MinerU's unified analysis facade. Only `parse_mode="auto"` calls the shared `PDFDocument.classify()`.

- **Flash + `txt`** uses the DocVortex native PDF model.
- **Flash + `auto`** routes the `txt` classification to DocVortex and the `ocr` classification to MinerU's existing Flash OCR.
- **Flash + `ocr`** uses the existing Flash OCR directly.
- **Hybrid (`effort="hybrid"`)** is PDF-only. It combines Hybrid page inference, borderline `text` rescue (`layout_rescue.py`) and DocVortex `project_hybrid_middle_json` with `SaTOnnxResolver`. As of 4.4.3+jason.4 (`a8c670ef`), `aio_doc_analyze` dispatches `effort="hybrid"` through `aio_process_hybrid_pdf_pages` when native async VLM dispatch is selected (`uses_native_async_vlm()`); otherwise it uses `run_sync`. Verify the actual path when comparing runs.
- **Other tiers** retain their existing inference pipelines and share DocVortex's basic PDF access, types, post-processing, and rendering capabilities.

Native parsing must avoid adding its own classification or OCR fallback. Native formats other than PDF support only whole-document parsing. PDF page ranges continue to use `1-5`, `r1`, and `all`.

### 3. Protocol and Types

`mineru.types` re-exports the document types from `docvortex.schema` and retains MinerU's five product tier types (`flash`, `basic`, `standard`, `advanced`, `hybrid`).

The shared document protocol is version 2.0 and declares its identity via `schema`. The Python attribute is `schema_id` and the serialized JSON key is `schema`. MinerU consumes shared types directly. `ParseResult` holds a `MiddleJson` instance for reads and writes, without a separate protocol wrapper; Hybrid runtime provenance belongs on `ParseResult.pipeline_metadata` (never inside `extensions["mineru"]`). Schema 2.0 also supports optional `continues_from` (`ContinuationTarget`) on standalone text, page footnote, and visual annotation blocks. MinerU records the `tier` (`flash`, `basic`, `standard`, `advanced`, or `hybrid`) and `parse_mode` actually used under `extensions["mineru"]`. `mineru.integrations.docvortex.MinerUMetadata` validates these fields strictly with `extra="forbid"`. It rejects all other fields, including `effort` and `mineru_version`. The producer version is stored in `metadata.producer.version`.

Support for legacy protocols is limited to Doclib's persistent-cache read boundary at `mineru.doclib.core.middle_json.read_cached_middle_json`. This scope excludes a general SDK or API compatibility guarantee. `mineru.backend.postprocess.legacy_schema_adapter` converts legacy 3.4.5 pages at that boundary. Use `docs/next/middle-json/` as the sole reference for protocol details and `tests/unittest/test_doclib_legacy_schema_adapter.py` for the corresponding compatibility tests. MinerU owns product field validation and compatibility with legacy results. Compatibility modules and aliases for old paths must stay out of DocVortex. Do not add dynamic aliases for legacy low-level constructor parameters.

`ModelJson` continues to store raw pages and `page_index_map`. `MiddleJson` continues to store an ordered array of `PageInfo` objects. The only fields on `PageInfo` are `page_idx` and `blocks`. Preserve the existing semantics, geometry, and parent-child constraints for `Block` and `InlineSpan`. Natural-language `InlineSpan` objects carry neither font nor geometry information.

### 4. Post-processing and Rendering

DocVortex's deterministic post-processing builds a valid `MiddleJson` independently. `mineru.backend.postprocess.document` routes `effort="hybrid"` PDFs through `docvortex.postprocess.hybrid.project_hybrid_middle_json(..., continuation_resolver=get_sat_onnx_resolver())`, and then explicitly applies MinerU's optional LLM augmentation.

`mineru.render` retains nine output formats. MinerU owns the Content List V1 and V2 implementations and their specific options. DocVortex provides the other seven renderers and their general options. Each project defines its own `RenderFormat`. Both reuse `RenderMode` and the shared document types. Content List uses the shared fragment utilities through the public `docvortex.render.fragments` interface. Pass host configuration such as math delimiters explicitly. DocVortex must avoid reading MinerU's configuration.

The nine outputs are Markdown, HTML, LaTeX, DOCX, EPUB, PDF, Structured Content, Content List V1, and Content List V2. Availability of LaTeX, EPUB, PDF, or Content List at the low level does not automatically expose those formats through every product entry point. `PdfLayout` controls the PDF output layout.

- `AUTO` is the default. It preserves the original layout when geometry is available and falls back to semantic reflow when geometry is unavailable.
- `ORIGINAL` uses only the original layout.
- `REFLOW` uses only semantic reflow.

`docvortex.export` owns writing files. Semantic types no longer provide file export methods. Result bundles store the intermediate protocol data and materialized assets. Rendering must work independently of closed PDFium objects and source files and must preserve the original semantic tree.

### 5. PDF and Dependency Direction

DocVortex maintains the types for PDF characters, fragments, lines, and rectangles. The project has removed its pdftext dependency and the runtime branches for versions 0.6 and 0.7. Use the exact DocVortex fork build pinned in [pyproject.toml](pyproject.toml) and verify it against [the compatibility manifest](downstream/compatibility.toml). MinerU requires `pypdfium2>=5.13.0,<6` and must also satisfy DocVortex's version constraints.

Use DocVortex's shared lock and resource management when accessing the same PDFium runtime. Pass bytes and materialized data across process boundaries. Keep raw handles in their owning process.

- **DocVortex** follows schema/foundation → document/content → analyzers/postprocess/render/export → api/result.
- **MinerU** follows shared DocVortex capabilities → model/backend → parser/kit/doclib/cli.
- `model/runtime` continues to manage MinerU devices, GPU memory, ONNX, and local model lifecycles. `model/registry.py` and `model/download.py` remain responsible for product model management, including pinned SHA-256-verified Hugging Face `SAT_REPOS` (`--tier hybrid`).
- The migrated Flash implementation, general post-processing, private renderer directories, and shared leaf utilities live exclusively in DocVortex.
