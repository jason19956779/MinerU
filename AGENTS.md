# MinerU Project Coding Standards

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
- **Hybrid (`effort="hybrid"`)** is PDF-only (rejected for non-PDFs in `doc_analyze`), executes `process_hybrid_pdf_pages` + Option A borderline `text` rescue (`layout_rescue.py`) + DocVortex `project_hybrid_middle_json` with `SaTOnnxResolver`, and falls back to `run_sync` in `aio_doc_analyze`.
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

DocVortex maintains the types for PDF characters, fragments, lines, and rectangles. The project has removed its pdftext dependency and the runtime branches for versions 0.6 and 0.7. MinerU pins the fork build `docvortex==0.8.6+mineru.10` (`downstream/compatibility.toml`) and requires `pypdfium2>=5.13.0,<6` in `pyproject.toml`. MinerU installations must also satisfy DocVortex's version constraints.

Use DocVortex's shared lock and resource management when accessing the same PDFium runtime. Pass bytes and materialized data across process boundaries. Keep raw handles in their owning process.

- **DocVortex** follows schema/foundation → document/content → analyzers/postprocess/render/export → api/result.
- **MinerU** follows shared DocVortex capabilities → model/backend → parser/kit/doclib/cli.
- `model/runtime` continues to manage MinerU devices, GPU memory, ONNX, and local model lifecycles. `model/registry.py` and `model/download.py` remain responsible for product model management, including pinned SHA-256-verified Hugging Face `SAT_REPOS` (`--tier hybrid`).
- The migrated Flash implementation, general post-processing, private renderer directories, and shared leaf utilities live exclusively in DocVortex.
