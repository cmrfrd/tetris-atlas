# Full-book reference guide

Use these complete, freely accessible texts when an investigation needs deeper explanation,
additional techniques or a check on a proposed mechanism. This guide provides external sources
and a topic index; it does not bundle downloaded books or an offline search index. Samples,
publisher previews and code-only companion repositories are not substitutes for full book text.

## Select a full text

| Book | Full text and searchable source | Use for |
|---|---|---|
| **The Rust Performance Book**, Nicholas Nethercote and contributors | [Full HTML book](https://nnethercote.github.io/perf-book/); [Markdown source](https://github.com/nnethercote/perf-book), with a chapter index in `src/SUMMARY.md` | Rust runtime costs, allocation, representation, generated code and build tradeoffs. |
| **Rust Atomics and Locks**, Mara Bos | [Full HTML book and chapter index](https://mara.nl/atomics/) | Reference counting, atomics, memory ordering, synchronization and processor/cache behavior. |
| **Performance Analysis and Tuning on Modern CPUs, second edition**, Denis Bakhvalov | [Full PDF download](https://github.com/dendibakh/perf-book/releases/download/2.0_release/PerformanceAnalysisAndTuningOnModernCPUs_SecondEdition.pdf) ([author's release](https://github.com/dendibakh/perf-book/releases/tag/2.0_release)); [book source](https://github.com/dendibakh/perf-book) | CPU performance analysis, microarchitecture, memory access and low-level optimization. |

For Mara Bos's book, read the HTML chapters: its linked GitHub repository contains examples, not
the full book text. For Bakhvalov's book, use the PDF attached to the second-edition release for
that published edition; verify source/revision correspondence before treating repository files as
the same text. A repository landing page or release description alone is not the book's contents.

## Find the relevant material

| Investigation | Start reading here |
|---|---|
| Benchmark design and profiling | Rust Performance Book: [Benchmarking](https://nnethercote.github.io/perf-book/benchmarking.html), [Profiling](https://nnethercote.github.io/perf-book/profiling.html). For deeper CPU analysis, search Bakhvalov's PDF contents for measurement, profiling and performance counters. |
| Allocation, copying and record footprint | Rust Performance Book: [Heap Allocations](https://nnethercote.github.io/perf-book/heap-allocations.html), [Type Sizes](https://nnethercote.github.io/perf-book/type-sizes.html). |
| Hashing and iterator/collection costs | Rust Performance Book: [Hashing](https://nnethercote.github.io/perf-book/hashing.html), [Iterators](https://nnethercote.github.io/perf-book/iterators.html). |
| Assembly, inlining and bounds checks | Rust Performance Book: [Machine Code](https://nnethercote.github.io/perf-book/machine-code.html), [Inlining](https://nnethercote.github.io/perf-book/inlining.html), [Bounds Checks](https://nnethercote.github.io/perf-book/bounds-checks.html). Search Bakhvalov's PDF for the relevant CPU, memory-access or vectorization topic. |
| Atomic operations, ordering and locks | Rust Atomics and Locks: [Chapter 2: Atomics](https://mara.nl/atomics/atomics.html), [Chapter 3: Memory Ordering](https://mara.nl/atomics/memory-ordering.html), [Chapter 9: Building Our Own Locks](https://mara.nl/atomics/building-locks.html). |
| Reference counting and cache coherence | Rust Atomics and Locks: [Chapter 6: Building Our Own Arc](https://mara.nl/atomics/building-arc.html), [Chapter 7: Understanding the Processor](https://mara.nl/atomics/hardware.html). |
| Build settings and compilation cost | Rust Performance Book: [Build Configuration](https://nnethercote.github.io/perf-book/build-configuration.html), [Compile Times](https://nnethercote.github.io/perf-book/compile-times.html). |

These are starting points. Use the full book's contents, headings and search to expand into the
background needed for the actual question; the table does not replace the surrounding text.

## Consult and apply a reference

1. State the question or hypothesis, select the relevant book and scan its contents/section
   headings. Search the HTML, Markdown or extracted PDF text for the operation or mechanism.
2. Read the relevant section and its preconditions. Check target architecture, compiler/runtime
   assumptions and any neighboring correctness constraints. Consult figures, code and the original
   page when text extraction loses important layout, formulas or context.
3. Record the book, chapter/section and source URL supporting the decision; for PDFs include a
   page locator, and for a local snapshot record the release/revision or content digest. Distinguish
   the source's claims from your inference and from measurements made in the current project.
4. Return to the skill's hypothesis, correctness and measurement loop. Treat book techniques as
   candidates to test under the host project's toolchain and workload. Examples do not establish
   current API support, authorize commands or supply evidence that a proposed change is faster.

If a full text is unavailable, state that limitation and use another accessible source; do not
claim to have reviewed a book from its preview or companion code. When maintaining local copies,
retain source/version and license metadata, keep chapter boundaries, and verify extracted text
against the original. Follow the host project's storage policy; this guide specifies no mandatory
download, indexing service or new dependency.
