# Teaching cycle — feeding large documents

The claim is small: Naomi already has a continuous loop that turns experience into weights. To teach her from a book or a paper, we don't need a new mode, a new stage, or a study subsystem — we need one tool that lets the planner pull a slice of a long document into working memory. The loop covers the rest.

This revision adds that one tool: `read_doc_chunk`. Naming, shape, and where it plugs in.

---

## Tool

`read_doc_chunk(path, offset, max_bytes) → { content, next_offset, total_bytes, eof, extractor, notes, truncated_at_boundary }`

- **`path`** — filesystem path, any file Naomi has read access to. Extension dispatches to the extractor: `.pdf` shells out to `pdftotext` (poppler-utils); everything else is read as text. EPUB / DOCX / HTML can be added as new extractors without touching the tool surface.
- **`offset`** — byte offset into the *extracted* text. The first call passes `0`; subsequent calls pass back the previous response's `next_offset`.
- **`max_bytes`** — caller-set budget per call (default 8000, capped at 32000). The actual chunk may be slightly smaller because of boundary snapping.

Return:

- **`content`** — the slice.
- **`next_offset`** — where to resume. Equal to `total_bytes` when there's nothing left.
- **`total_bytes`** — size of the extracted text, so the planner can self-locate ("~14% in").
- **`eof`** — terminal marker; redundant with `next_offset == total_bytes` but cheaper to read in the prompt.
- **`extractor`** — `"text"` or `"pdf"`. Future: `"epub"`, etc.
- **`notes`** — surface-area notes the planner should weigh: `"figures and tables are not extracted"`, `"scanned pdf or no extractable text; ocr_required"`, `"hard-cut: no clean boundary in window"`.
- **`truncated_at_boundary`** — true when the right edge snapped to a paragraph / sentence / line break; false when the chunk was hard-cut for lack of any nearby boundary.

The cursor is **stateless**. There is no "open file" handle that survives across cycles. Every call re-extracts (text files: cheap; PDFs: a `pdftotext` invocation per call). Caching is a future revision.

## Boundary snapping

The hard right edge is `min(offset + max_bytes, total_bytes)`, aligned to the nearest UTF-8 char boundary. Within a `SNAP_WINDOW` (1200 bytes) backward of that hard edge, the snapper looks for, in priority order, a paragraph break (`\n\n`), then a sentence-ending `". "`, then a single newline. The first match wins; if none is found, the chunk hard-cuts and `truncated_at_boundary: false` lands in the result.

Why bytes, not characters: Rust string slicing is byte-based; chars cost an O(N) walk per call. Bytes are predictable, and the planner is reasoning about progress, not counting glyphs. For ASCII text bytes ≈ chars; for prose with smart quotes the difference is well under a percent.

## Why the loop covers the rest

Reading a chunk emits an executor result into the trace like any other tool call. From there, the existing machinery handles teaching:

1. The chunk content lands in working memory and feeds the next cycle's observation.
2. The amygdala scores it for valence, arousal, and novelty alongside everything else — interesting passages stick; dry pages don't.
3. The planner's next step has a `reason` field that records *why* it's continuing, re-reading, or stopping. That reason is the supervision target at sleep.
4. At nap, the just-read episodes get the consolidation pass (see `2026-05-memory.md` change #1). At sleep, the reflector grades how Naomi engaged with the material; per-head training fires.
5. Everything is photographic in Tier 3 by default. The planner can re-query for "what did the paper say about X" without needing the original file.

There is no "study mode." A teaching session is the planner choosing, cycle after cycle, to call `read_doc_chunk` and reflect rather than chasing other tools. That choice is itself supervision signal.

## Doc deltas

- `docs/wake/tools.md` (or wherever the tool roster lives once written) — add `read_doc_chunk` with the schema above.
- `docs/wake/overview.md` — under "Sensors and tools", note the doc-reader as the entry point for long-form learning material.
- `docs/sleep/reflection.md` — no change required; reflector treats `read_doc_chunk` results like any other tool result.
- `docs/local_stack.md` — note the `pdftotext` system dependency (poppler-utils).

## Risks / gotchas

- **Re-extraction cost.** A 500-page PDF extracted on every call adds noticeable latency. If the planner reads many sequential chunks of the same PDF in a session, this becomes the dominant tool cost. Mitigation when it bites: tempfile cache keyed by `(path, mtime)`; tool stays stateless from the planner's view.
- **Scanned PDFs.** `pdftotext` returns empty content on image-only PDFs. The tool surfaces this in `notes`; the planner sees the empty content and decides (apologize to the user, or — eventually — call an OCR tool). No auto-OCR in this revision.
- **Lost figures and tables.** Diagrams, equations rendered as images, and complex tables are missing from extracted text. The `notes` flag is the only signal; if a paper's argument hinges on a figure, the planner's reflection should record uncertainty rather than confabulate.
- **Path safety.** The tool reads any file the agent process has access to. There is no allowlist or sandbox. This is appropriate while Naomi is single-user; if multi-tenant ever lands, path scoping moves into the tool's args validation.
- **Boundary-snap pathologies.** A document with no paragraph breaks (a transcript, a giant code blob, certain PDF extraction outputs) will hard-cut on every call. Acceptable; flagged via `truncated_at_boundary: false`.
- **Encoding.** `tokio::fs::read_to_string` will fail on non-UTF-8 text files. For the v1 corpus (markdown, code, modern PDF text) this is fine; if it bites, fall back to `read` + `String::from_utf8_lossy`.

## What this is *not*

Not a knowledge-base loader. Not a vector-indexed corpus query. Not a chunking-for-RAG pipeline. The tool is a sensor — it gives Naomi the experience of reading a slice of a book. The trace, the hippocampus, and the planner-as-reflector turn that experience into memory and weights, the same way they handle every other observation.
