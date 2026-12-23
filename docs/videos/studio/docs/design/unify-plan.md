# Unifying the videos on the house style

Started 2026-12-21. The author, on seeing the all-scenes page: "this isn't
the style of the 'spike' we were doing, can we unify everything based on the
work we are doing in spike", then, on the plan: "this makes sense, but lets
remove legacy i don't want it, just make sure we do this proper migration
completely, don't forget anything, also review your work, make sure our
style guide is consistent etc. be careful and work step by step validating
along the way".

## Goal

One way of making videos: the house style, the kit and the animation tool
that the spike proved. The seven-bag film is rebuilt on it, so that every
scene on the gallery page is in one style. Nothing is kept as "legacy".

## Decisions

| Question | Decision | Source |
| --- | --- | --- |
| Scope | Everything: the seven-bag film, the three earlier films (parity, census bounds, Markov state) and BoardSet. | "also please convert the 'earlier' series as well into a set of slides"; "i want eveyrthing in the new style/format" (2026-12-21). |
| Voice while rebuilding | The existing synthesized lines are the scratch track that scenes are timed to. The author's recording replaces them at the end. | Same. |
| Script | The sixteen chapters stay as the backbone. It is trimmed toward 10 to 15 minutes during the author's voice pass. | Same. |
| Old material | No `legacy/` folder. The Manim film is removed once the new film matches it. | "lets remove legacy i don't want it". |
| Earlier films and BoardSet | Rebuilt as sets of slides in the house style, each timed to its own script, in the same form as the seven-bag chapters. Their Manim sources are removed once the new versions match. | Same. |

A backup of everything as it stood before this work is at
`artifacts/backups/videos-before-unify-2026-12-21.tar.gz` (sources, scripts,
kept clips, audio and finished movies; not render intermediates).

## Target layout

```
docs/videos/
  README.md
  studio/                  the one bun project
    docs/design/           the brief, the question rounds, the research, this plan
    package.json  bun.lock  tsconfig.json  vite.config.ts  README.md
    src/
      base/               the base for any series; nothing here knows about Tetris
        tokens.ts  fonts.ts  base.tsx  motion.ts  slide.ts  strokes.ts  dots.ts  sfx/
      tetris/              the Tetris kit
        pieces.tsx  replay.tsx  data/
      slides/              the slides, one file each
      films/seven-bag/     the film: one scene file per chapter, the script, the cue times
      tex/                 formulas as SVG (built from ../tex)
      deck.ts  work.ts  sequence.ts     the projects
    tex/                   LaTeX sources
    tools/                 cut, gallery, data, memory guard
  gallery.html             every scene, built by studio/tools/gallery.py
```

Rendered clips and stills are generated media, so they move out of the
source tree to `artifacts/output/videos/` (the repository rule for runtime
outputs).

## Inventory: where everything goes

| Today | Goes to | Phase |
| --- | --- | --- |
| `_spike/canvas-commons/package.json`, `bun.lock`, `tsconfig.json`, `vite.config.ts`, `.gitignore` | `studio/` (package renamed `studio`; unused trial fonts dropped) | 1 |
| `src/tokens.ts`, `src/fonts.ts`, `src/sfx/` | `studio/src/components/base/` | 1 |
| `src/kit/base.tsx`, `motion.ts`, `strokes.ts`, `dots.ts`, `src/slides/slide.ts` | `studio/src/components/base/` | 1 |
| `src/kit/tetris.tsx` | `studio/src/components/tetris/pieces.tsx` | 1 |
| `src/kit/replay.tsx`, `src/data/walk.json`, `family.json` | `studio/src/components/tetris/` and `studio/src/components/tetris/data/` | 1 |
| `src/data/group-*.png` | removed: the graph slide no longer uses measured density | 1 |
| `src/slides/*.tsx` (17) and their `.meta` | `studio/src/slides/` | 1 |
| `src/scenes/style-frame.tsx` | `studio/src/slides/sequence.tsx` (the longer sample) | 1 |
| `src/slides.ts`, `src/work.ts`, `src/project.ts` and `.meta` | `studio/src/deck.ts`, `work.ts`, `sequence.ts` | 1 |
| `src/tex/*.svg`, `tex/*.tex` | `studio/src/tex/`, `studio/tex/` (`sym-AB` is unused and removed; `before`, `after` and the PNG trials are removed) | 1 |
| `data/make-graph.py`, `split-slides.sh`, `chrome-mem.sh` | `studio/tools/` | 1 |
| `gallery.py` | `studio/tools/gallery.py`; it also takes over the notes of `slides.html` | 1 |
| `slides.html` | merged into `gallery.html`, then removed | 1 |
| `keep/slides/*` | `artifacts/output/videos/studio/slides/` | 1 |
| `keep/frame-05.*` | `artifacts/output/videos/studio/sequence.*` (re-rendered) | 1 |
| `keep/frame-01` to `04`, `frame-03/`, `review-frame-*.html`, `in-play-candidates.png`, `formula-*.png`, `specimens*.html`, `public/` | removed: style trials that the brief already records in words | 1 |
| `_shared/style-brief.md`, `style-questions.md`, `style-research.md` | `studio/docs/design/`; paths and superseded passages brought up to date | 1 and 6 |
| `proofs/seven-bag-solution/narration.py` | `studio/src/films/seven-bag/script.json`, one source for scenes and voice tools | 2 |
| `proofs/seven-bag-solution/evidence.json`, `check_data.py`; `proofs/tetris-parity/model.py` (the board model both data scripts import) | `studio/src/films/seven-bag/data/` and `studio/tools/` | 2 |
| `_shared/voicecheck.py`, `captions.py`; the film's `make_voice.py`, `subtitles.py`, `verify.py`, `captioned.py` | `studio/tools/voice/`, adapted to the new join | 2 |
| `proofs/seven-bag-solution/algorithm.md`, the source ledger of its `README.md` | `studio/src/films/seven-bag/` (notes and sources) | 2 |
| `proofs/seven-bag-solution/video.py`, `render.py`, `encoder.py`, `paths.py`, `figures/` | removed (phase 6, 2026-12-21) | 6 |
| `proofs/tetris-parity` (7 scenes, 37 lines), `census-bounds` (5 scenes, 44 lines), `markov-state` (8 scenes, 43 lines), `implementation/board-set` (9 segments) | rebuilt under `studio/src/films/<name>/`; the Manim sources are removed when the new versions match | 4 and 6 |

## Phases and their gates

A phase is done only when its gate passes. Every render runs one at a time
under `bounded.py`, with the Chrome watchdog attached.

1. **Restructure, no visual change.**
   Gate: typecheck clean; a still of every slide taken before the move is
   identical, pixel for pixel, to the same still after it; the gallery
   builds with no missing link; no console errors.
2. **Narration and timing.** `script.json`; a `say` / `at` pair for scenes
   (start a line, wait for a word); narration played by the engine so the
   rendered chapter already has its voice; cue times written out for
   subtitles and chapter marks; the join and its verification.
   Gate: chapter 1 rebuilt and verified end to end (voice in place, cues
   match, subtitles match, full decode).
3. **Rebuild the chapters**, four at a time, each batch shown on the gallery
   before the next. Numbers come from `evidence.json`, never typed.
   Gate per chapter: typecheck; every line of the script has its screen; a
   still at the end of each line is checked by eye; the data check passes.
4. **The earlier series**, one at a time (parity, Markov state, census
   bounds, BoardSet), each as a film folder with its script, scratch voice and
   one scene per section. Same gates as phase 3.
5. **The author's voice.** Script rewritten for speaking, recorded, re-timed,
   captions rebuilt. Gate: the film's verification passes on the recording.
6. **Removal.** The Manim sources and their tools go, for every series. Gate:
   nothing in the tree refers to a removed path; the gallery shows one style.
7. **Review.** An independent read of the code against the brief, and of the
   brief against itself; findings fixed or listed. A first review ran on
   2026-12-21 after phase 1; its 26 findings are worked through before
   phase 3 so that the chapters inherit a consistent kit.

## The sixteen chapters and what each needs

| # | Chapter | Lines | Built from | New parts needed |
| --- | --- | ---: | --- | --- |
| 1 | Would you leave this hole? | 4 | subject, title | a well that plays real moves and clears rows |
| 2 | The rules | 5 | subject, chapter | the 20-row well; the usual game view round it (hold box, next column), crossed out and removed |
| 3 | One decision at a time | 4 | tree, compare | |
| 4 | Two ways to clear the same row | 6 | compare | |
| 5 | Why we changed the target | 6 | rate, sets | the cycle of last digits |
| 6 | The one-bag test | 6 | flow, compare | a small "every piece, some move" tree |
| 7 | Searching backwards | 6 | number, sets, flow | a node-and-arrow schematic |
| 8 | What to keep between bags | 6 | number, subject | heights written under columns |
| 9 | Counting the candidates | 8 | statement, number | |
| 10 | The height-six breakthrough | 13 | chart, compare, number | a bar chart; a general line chart |
| 11 | Recording the replies | 6 | code, tree | bits of a byte |
| 12 | Mirror pairs | 4 | compare | a mirrored well |
| 13 | Playing the second bag | 5 | graph (close view), subject | |
| 14 | Checking the certificate | 7 | flow, number | a small table |
| 15 | From seven moves to forever | 5 | number | a number line of draws |
| 16 | What is proved? | 7 | flow, code, end | the proved / run / open table |

The four slides made in December (tree, rate, corridor, graph) take their
places in chapters 3, 5 and 13.

## Progress

- [x] Backup taken.
- [x] Phase 1: restructure. Done 2026-12-21. Gate: typecheck clean; 36 stills (two from each of the 17 slides
  and the sequence) identical byte for byte before and after the move; the data script reproduces `walk.json`
  exactly from its new place; the gallery builds with 39 clips and no missing link. One deliberate change:
  the corridor slide's source line no longer names a script path, and its clip was re-rendered.
- [x] Phase 2: narration and timing, chapter 1. Done 2026-12-21. Gate: chapter 1 rebuilt in the house style,
  kept, joined and verified (1,781 frames; four lines audible at their recorded starts; nine subtitle cues
  match the script and the file; full decode). The check refuses a wrong line order and overlapping lines.
- [x] Review findings of 2026-12-21 worked through. Of 26 findings, 21 are fixed and 5 are left, listed below.
  Checked by re-taking the 36 reference stills: slides whose picture was not meant to change are identical
  byte for byte, except the pause slide's grid and a handful of pixels on the corridor chart (largest
  difference 30 and 46 of 255; not visible). Changed on purpose and re-rendered: chart (even ticks, outlined
  area and swatch), corridor (outlined band, dated source), rate (outlined flash), flow, tree and sets (sizes
  from the type scale), graph (edge letters at the 30 px floor, level labels on curved edges), and the
  sequence (now on the kit's entrance and note; picture unchanged).
- [x] Phase 3: seven-bag chapters 2 to 16. Done 2026-12-21. Gate: every chapter typechecks; a still at the end
  of every line was checked by eye and fixed where needed; the data check passes. The whole film joins to 18:16
  (65,799 frames, 16 chapter marks) and verifies: 98 lines audible at their recorded starts, peak 0.79, 352
  subtitle cues matching the script and the file, full decode. Nine narration lines that named pieces by the old
  film's colours were reworded to the house colours and re-voiced. The join cuts each chapter's sound to the exact
  length of its picture, after a drift of 0.065 s over four chapters was caught by the check.
  Every figure on screen comes from `evidence.json` or `play.json`, written by `src/films/seven-bag/tools/check.py`, which now
  also confirms: the smaller trial game (796 boards), the hole-rule sample (300 boards, 68 winners), the thread
  count (ten in all six runs), the opening record (4,015 moves, 2,031 positions, 502 landings, 437 orders to our
  landing), the record for that landing (file 7, 79 landings), the certificate (2,314,655 records, 664 boards
  their own mirror, 47 files), the replays (6,119,978,143 moves) and the 21 rejected broken inputs. The first
  replies from empty, the I/J openings and the T's rotations in the certificate's numbering are in `play.json`.
  Shared parts added on the way: `base/chart.tsx` (finding 23 below), and in `films/seven-bag/parts.tsx` the
  screen changer, the removed-marker style, chart titles and sources, small wells, bag rows and piece arrows.
  Chapter 10's memo still was identical byte for byte after its helpers moved there.
- [x] Phase 4: the earlier series (parity, Markov state, census bounds, BoardSet). Done 2026-12-21.
  - [x] Parity, "How many cells can a Tetris board hold?". Done 2026-12-21: 7 chapters, joined to 4:30 and verified
    (37 lines audible at their recorded starts, 98 subtitle cues, full decode). Its voice is the earlier series'
    own checked recording, brought in by `tools/voice/import-voice.py` (each line's digest and transcript are
    checked on the way in). `src/films/parity/tools/check.py` replays both games of CountSet.lean with the board model,
    checks every count the narration states, computes the share of fitting boards ((1023^20 + 1) / 2, 0.4903 of
    2^200), and reads `live_count_iff` from the Lean file at commit 0eb21cd1 so the film shows it as written.
    Made shared on the way: `base/film.ts` (one film factory, the screen changer, chart titles and sources; the
    seven-bag film moved onto it with its stills identical byte for byte), the piece glyph in the Tetris kit, and in
    the subtitles, splits that apply only where their phrase occurs and cues too short to read joining a neighbour
    (the seven-bag film keeps its 352 cues).
  - [x] Markov state, "What does a perfect Tetris player need to remember?". Done 2026-12-21: 8 chapters, joined to
    6:13 and verified (43 lines audible, 127 subtitle cues, full decode). `src/films/markov-state/tools/check.py` reads
    `proofs/Proofs/Markov.lean` from the branch `feat/markov-state` with git (commit 0a57c3db, 21 December 2026),
    checks that every theorem the film names is there, that `safeSolver` is the library's (Safety/SafeSet.lean) and
    that the file has no `sorry` or `admit`, keeps the statements the film shows as written, and replays the
    example state, a second history with the same endpoint, the `step` move, the two games of
    `board_alone_insufficient` (same eight cells, bags IOSTZ and JLSTZ) and twelve moves of a real game.
    Open for the author: that commit is a work-in-progress snapshot, not merged into `tetris-proofs`, and was not
    built here, so the film's line "every result here is checked by Lean, with the standard axioms" rests on the
    earlier series' claim, not on a fresh build. The axioms check needs `lake build` and `#print axioms` on that
    branch.
  - [x] Census bounds, "How many Tetris boards can a real game reach?". Done 2026-12-21: 5 chapters, joined to 7:20
    and verified (44 lines audible, 150 subtitle cues, full decode). `src/films/census-bounds/tools/check.py` reads the ledger in
    `proofs/CENSUS.md` (commit 40d28e28, 4 December 2026) and checks every bound shown (L0 to L11, U0 to U9), the
    exact forms of U2 and U3, and the sizes narrated (202 rows, 128,202 caps, 592,012 pairs, 447,679,110 triples,
    about six hours); it replays the 14-move word of L1's table on three stacks (five clears, the same new row
    #####...#., the stack untouched) and ten moves of a real game for the reachable board. The split of each
    lower bound into stack and top rows is the earlier film's; the check confirms it adds up to the ledger, and the
    chart's total shows the ledger's value.
    Open for the author: the script stops at L11 = 2^197.020 and U9 = 2^197.568 ("just over half a bit"). The
    ledger has since reached L24 = 2^197.286 and U11 = 2^197.492 as theorems (about 0.21 bits apart), and L25 =
    2^197.307 as a modular certificate. The film says nothing false, but it is out of date; the script pass
    (phase 5) should bring it up to the ledger.
    Made shared on the way: neutral ground cells in the well (`Well.ground`), the formula row
    (`base/expression.tsx`), the code panel (`base/code.tsx`), the standard board (`standardWell`), and in the
    subtitles, clauses split until each cue fits and spoken numbers written as digits only when whole (the
    seven-bag, parity and Markov subtitles are unchanged, checked cue by cue against their joined files).
  - [x] BoardSet, "BoardSet: from cells to exact membership". Done 2026-12-21: 9 chapters (one per line of the
    earlier single video), joined to 3:18 and verified (9 lines audible, 58 subtitle cues, full decode).
    `src/films/board-set/tools/check.py` checks the saved source snapshot against its hashes, checks that the encoder and the
    directory (`arena.rs`, `lookup.rs`) are byte for byte the same on `experiment/board-set-archive-20261123`
    (commit 89604d85, 23 November 2026), reads the four-byte slot (a 5-bit tag and a 27-bit offset) from the
    crate, checks the 32-bit column type in the game crate, and checks the saved probe of the real encoder
    (1D 20 33) against an independent reading of the example. The crate is not on main; the closing frame says
    so and names the archive branch. The collision walk-through (chapter 7) is labelled an illustration, as the
    earlier video's README said.
    Made shared on the way: `import-voice.py` takes one title per line, for a series that was one long scene.
- [ ] Phase 5: the author's voice.
- [x] Phase 6: removal. Done 2026-12-21, ahead of phase 5 at the author's request ("remove legacy, i don't want
  it"). Removed: `proofs/` (the four Manim series with their sources, voices and original movies),
  `implementation/board-set` (with its older three-episode version), `_shared/captions.py` and `voicecheck.py`
  (their successors are in `studio/tools/voice/`), and `studio/tools/voice/import-voice.py` (it only read the old
  series, and its work is done). Everything removed, and every file edited for this phase, is in
  `artifacts/backups/videos-legacy-removed-2026-12-21.tar.gz` (3,699 files and 15 links, each checked against
  the tree by size or target before removal). `src/films/board-set/tools/check.py` was first made independent of the old
  BoardSet outputs: it now compiles the encoder from the archive branch and runs it.
  Gate: nothing in the tree refers to a removed path (this plan's inventory names them as history); the gallery
  shows the five films and the slides, one style, 138 links, none missing.
  Left in `artifacts/output/videos/` for the author to keep or delete: `seven-bag-solution/` (367 MB, the old
  film's renders), `board-set/` (188 MB, the old BoardSet renders and source snapshot) and `gallery/` (old stills).
  Nothing reads them any more.
- [x] Phase 7: final review. Done 2026-12-21 by a fresh read-only reviewer (code against the brief, the brief
  against itself, the five films against each other, numbers against their check scripts). Fixed:
  - Glyphs: superscripts (2²⁰⁰), log₂, ℕ, arrows and logic signs drew in a fallback sans face. `tools/font-extras.py`
    cuts them from the full STIX Two fonts into two small WOFF2 files and declares them as extra faces of both
    families, limited to code points the Latin subsets lack (no glyph drawn before changes).
  - The seven-bag claim "the strategy survives every sequence of bags" wore the kernel's lilac; it now wears the
    ledger's "checked by running programs" fill.
  - Miniature boards (cells smaller than the standard board's) take the fine weight, 3 px outline and 6 px walls.
  - Bag rows are sized, not scaled, so their letters stay at the 30 px floor (seven-bag chapters 1 and 5).
  - The census row chart is built on `base/chart.tsx`, with a title giving the most a row holds, a named row axis,
    a legend with swatches, the total written out, and the ledger as source and date; its word rows are violet, so
    blue marks only the lower bound. The census gap band is the guide colour.
  - Stepping back no longer means "impossible" or "dropped": parity's impossible counts and BoardSet's dropped
    bytes are empty slots (dashed, no fill). Parity's count tiles and Markov's table rule take the fine weight.
  - Typed numbers now come from the data: seven-bag (47 files, 5,040 orders, 18/28/40 squares, 17 and 18 squares,
    127 sets; the S-first count of 18 is now computed, and the scenes throw if the data stops giving the numbers the
    narration speaks), Markov (its `bits` block, and 2¹⁹⁷ from the census ledger), census (a `sizes` block written by
    `src/films/census-bounds/tools/check.py` after finding each in the ledger; the rest computed from the ledger's row bits), parity (the
    TWOS sums, 180 and 1,023), and the slides (the search stages and the family from the seven-bag evidence).
  - One `dated()` in `base/film.ts` replaces three month tables; `superscript()` in `base/base.tsx`.
  - Docs: the studio README's layout, and the brief's stale passages (Manim "being rebuilt", the formula component,
    the Manim fallback, the chalk bar).
  Re-rendered and kept: seven-bag 1, 5-14, 16; parity 2, 3, 5-7; census 1-5; Markov 5, 6, 8; BoardSet 3. Every cue
  time matched the earlier take. All five films rejoin and verify (same lines, cues and lengths as before).
- [x] The author's four changes of 2026-12-21, applied to every film and slide:
  - Pieces are named by letter, never by colour or nickname: nine seven-bag lines rewritten and re-voiced (all 98 lines
    pass the speech check; "the T piece" was heard as "TP", so that line says "the move for the T").
  - A piece's chime sounds as it lands: `land`, `Well.place` and `Well.drop` take a `Chime` and ring it on the frame
    the piece comes to rest, so a clear that follows no longer delays it.
  - Chimes only where the viewer must notice something: about 500 routine notes removed. Left: pieces landing, the
    census bounds arriving, and one reveal per chapter or slide.
  - The bag of seven sits above its board: `standardWell(true)` and `BAG_ABOVE` in the Tetris kit, `bagAbove` in the
    seven-bag parts; moved in Markov 2-5 and 8, parity 1, seven-bag 4, 10, 11 and 13, and the subject and sequence
    slides.
  Every chapter of every film and every slide was re-rendered, kept and checked frame by frame at the end of each
  spoken line; three layout collisions found that way were fixed and re-rendered. All five films verify.
  Lesson: the editor does not always pick up an edit while it runs; restart it before rendering, and check a frame.

## Left for the author after the final review (2026-12-21)

1. **Lilac ground in films.** The brief gives lilac to recaps, formal statements and closing slides, but every film
   chapter runs on sky (`film()` takes one ground). Either give `chapter()` a per-chapter ground and move the recap,
   result and Lean-statement chapters to lilac (parts that hard-code sky would take a `ground` argument), or say in
   the brief that the rule is for slides.
2. **Formulas as text.** Short expressions (2²⁰⁰, log₂, the parity formula row, the Markov sizes) are set as STIX text,
   now with the right glyphs; the brief says formulas come from LaTeX. Allow text for inline numbers and short rows,
   or move them to `tex/`.
3. **What a dash means.** The conventions give one meaning (still open, or an empty slot); the films also dash a
   differing chip (BoardSet 7) and mirror axes (seven-bag 10, 12). Add a "dashed line: a limit or an axis" mark, or
   change those. The top of a board is resolved (2026-12-22, at the author's request): every board's top is a dotted
   line drawn by the kit's `walls()`, recorded as its own mark in the conventions. The hand-dashed tops of parity 1
   and Markov 2 are gone, and those chapters show the board's own dotted top.
4. **Sizes off the scale.** Hero numbers (144-228 px) and formula sizes (46-86 px) are typed; add `TYPE.hero` and
   `TYPE.formula` tokens if these sizes are wanted.
5. **Secondary colour at full size.** About fifteen lines (and the kit's heading subtitle) set grey-violet text at
   full size, some of them questions; the brief says secondary text is also smaller.
6. **Narration to revisit with the author's voice (phase 5).** Seven-bag "tease" says the strategy "keeps the game
   going forever" with no qualifier; Markov's "checked by Lean, with the standard axioms" rests on an unbuilt
   commit; the census script stops at L11/U9 (the ledger is at L24/U11 proved, L25 modular); census "about seven
   and a half bits" where the screen shows 7.6.
7. **Code left as is.** Source lines sit in different places per film (seven-bag at the foot via `source()`, the
   others mid-frame); (bag rows and column heights: resolved 2026-12-22, see "One toolkit" below);
   seven-bag chapter 10's source dates are typed;
   seven-bag chapter 2 uses `easeInQuad` beside the one house easing.
8. **A falling piece passes behind its bag** (found in the motif review, 2026-12-21). Since the bag moved above the
   board, a piece that falls from the top of the frame crosses the bag's tiles on its way down: parity 1, seven-bag
   11 and 12, Markov 2, 3 and 4. The motifs' `enclosed()` (`src/motifs/parts.tsx`) clips a well so a piece shows
   only once it is inside the walls; moving it into the Well kit and using it in those chapters means re-rendering
   and re-verifying them.

## Left from the review of 2026-12-21

1. **What a colour means** (finding 4). The accents are now neutral in the base and the Tetris kit gives
   them to the pieces, but slides without pieces still use them as plain fills. The brief records where this
   stands and a proposal; the author decides.
2. **Stepped-back text falls below the contrast rule** (finding 7). The brief now says so and proposes an
   exemption; the author decides.
3. ~~**Chart scaffolding is written twice** (finding 23).~~ Done 2026-12-21: `base/chart.tsx` (`chart`,
   `scale`, `Axis`, `Area`) builds the axes, ticks, numbers, names and grid lines; the chart and corridor slides
   use it, and their stills are identical byte for byte before and after.
4. **Heading placement is loose** (finding 21): the code and sets slides have no heading and the statement
   slide's is centred. To settle when those slides are next touched.
5. ~~**The sequence still builds its own strip and bag tiles** (finding 15).~~ Done 2026-12-22: it uses the kit's
   `strip`, `bagRow`, `spend` and `walls` (see "One toolkit" below).

## One toolkit (2026-12-22)

The author: "make sure all the slides/videos are using the same tooling/assets for these videos, like all should use
the same board implementation etc.", and "the 'top' of the board should be a dotted line".

- Every board comes from the kit. The rate slide is now a `Well`. The seven-bag chapter 8 board of every pattern is a
  `miniBoard`. Seven-bag chapter 9's board of solid columns uses `Well.ground`, not a well with hidden walls under a
  miniature. The graph slide's boards known only by their heights use `silhouette(masksOf(...))`. The sequence slide
  uses the kit's `walls`.
- One bag row: `bagRow` (with `order`) and `bagAbove`. These replace seven-bag's `bagAbove`, Markov's `bagOf`, the
  sequence's hand-built tiles, and the rows and orders built tile by tile in seven-bag 3, 4, 12 and 13, the graph
  slide's edge labels, and the subject slide. Seven-bag 5's family panel is the film's `family()`.
- One of each repeated part: `heightsOf` (seven-bag 4, 8, 9, 13), `Well.under` for labels under the columns (seven-bag
  4, 8, 9, 11, 13), `holeCross` (seven-bag 1 and `Well.cross`), `standing` (seven-bag 2, 6) and `pieceLefts` (seven-bag
  10 and `pieceRow`). In the seven-bag parts: `mirrorLine` (10, 12) and `crossOut` (5, 9).
- Left as they are, for the author: the column labels keep their four sizes and offsets. The compare slide's hole
  crosses are smaller and drawn on stroke by stroke. A `Well` keeps the full weight in small wells, where a
  `miniBoard` takes the fine one. The subject, compare and sequence slides, and seven-bag 1, place their own pieces,
  because a landed piece steps back on its own or the pieces fade in, and `Well` redraws its stack as one pile.
  Seven-bag 2 drew a solid top line at "lose", over the dots, and kept it to the end of the chapter; removed on 2026-12-22 (only the words arrive, as in parity 1 and Markov 2), re-rendered and the film re-verified.
