# Studio

The studio uses Canvas Commons and Bun to make Tetris Atlas videos. The
[design documents](docs/design/) include the [style brief](docs/design/style-brief.md),
[style research](docs/design/style-research.md), [design questions](docs/design/style-questions.md),
and [migration plan](docs/design/unify-plan.md).

```
src/components/base/           the base for any series; nothing here knows about Tetris
  tokens.ts          colours, accents, type scale, stroke weights, timings
  fonts.ts           the two typefaces, and the STIX glyphs their web subsets lack
  fonts-extra.css    those glyphs' faces (written by tools/font-extras.py, files in assets/fonts/)
  base.tsx           text, heading, strip, box, formula, arrows, tints, numbers (commas, superscript)
  motion.ts          enter, draw, change strength, the note (assets/sfx/note.wav)
  narration.ts       a scene timed to its spoken lines
  slide.ts           a slide: a ground, a build, a hold
  strokes.ts dots.ts many strokes, or many dots, as one node
  chart.tsx          the frame every chart shares: axes, ticks, numbers, names, grid lines
  film.ts            a film: its chapters timed to the script, the screen changer, titles, sources, dates
  expression.tsx     a short formula set as a row of text
  code.tsx           a code panel, indents placed by column
src/components/tetris/          the Tetris kit
  pieces.tsx         the pieces and their colours, blocks, walls with the board's dotted top, the bag row, the entrance from above
  order-tree.tsx     every order of one bag, as a tree
  replay.tsx         real play, replayed from the certificate
  well.tsx           a well that sets, places, drops and clears real moves; the standard board; miniatures; heights
  game-view.tsx      the hold box and next column most games put round a board, and the crosses that remove them
  data/              what tools/make-graph.py writes
src/films/tetris-slides/          one short animation per kind of slide, and the sample sequence
src/films/<film>/    a film: script.json, cues.json, one scene per chapter, one project per chapter
                     parts.tsx holds what several of its chapters share; data.ts what its check script wrote
  assets/            media shared by this film’s scenes, including its narration link
  tools/check.py     reproduces this film’s data and checks it against the research sources
src/films/tetris-slides/deck.ts          project: the finished slides
src/films/tetris-slides/sequence.ts      project: the longer sample
src/films/tetris-slides/work.ts          project: only the slides under development
src/films/tetris-slides/motifs.ts        project: example slides of the proposed motifs (src/films/tetris-slides/motifs/), not used by any film
src/films/uniform/uniform.ts       project: Why random pieces always lose, all six narrated chapters
gallery/             browser gallery, catalog, and reusable UI components
  assets/            static files for the gallery, including the slide conventions
tools/               shared tools for rendering, narration, the gallery, the board model, and font glyphs
  voice/             subtitles and the speech check
output/              render scratch (not kept)
```

Put film-specific images and audio in `src/films/<film>/assets/`. The gallery reads rendered films and posters directly from the output below. Shared fonts and sound effects live in `src/components/base/assets/`.

Rendered clips are generated media and live outside the source tree, in
`artifacts/output/videos/studio/`. `../gallery.html` shows every scene.

## Gallery components

The gallery uses React and locally owned shadcn/ui components in
`gallery/components/ui/`. Run `bunx shadcn add <component>` from this studio
directory. `components.json` points the CLI at the gallery, and `gallery/style.css`
maps Tailwind colors to the video palette from `src/components/base/tokens.ts`.
The gallery keeps native browser element styles, including video and audio controls.
Canvas Commons scenes use their own JSX runtime.

## Narrated films

| Film | Chapters | Length | Folder |
|---|---|---|---|
| How we built a strategy that plays forever | 16 | 18:16 | [src/films/seven-bag](src/films/seven-bag) |
| How many cells can a Tetris board hold? | 7 | 4:30 | [src/films/parity](src/films/parity) |
| What does a perfect Tetris player need to remember? | 8 | 6:13 | [src/films/markov-state](src/films/markov-state) |
| How many Tetris boards can a real game reach? | 5 | 7:20 | [src/films/census-bounds](src/films/census-bounds) |
| BoardSet: from cells to exact membership | 9 | 3:18 | [src/films/board-set](src/films/board-set) |
| Why random pieces always lose | 6 | 3:50 | [src/films/uniform](src/films/uniform) |

Each film in this table is timed to a synthesized scratch voice, checked line by line with speech-to-text; the
author's own voice replaces it next. Each film's numbers come from its own `src/films/<film>/tools/check.py`.

## Running

From this directory, run `bun start` and open [the gallery](http://localhost:9000/).
Watch a whole film, inspect a chapter on its own, or choose **Edit chapter** to work on it.
[Open studio editor](http://localhost:9000/editor) lists all live projects.

bun only:

```sh
bun install
bun run start   # http://localhost:9000/src/films/tetris-slides/deck      the finished slides
                # http://localhost:9000/src/films/tetris-slides/work      slides under development
                # http://localhost:9000/src/films/tetris-slides/sequence  the longer sample
bun run build   # typecheck
```

## Making a clip

1. Put the slide in `src/films/tetris-slides/work.ts`, alone, and build it there.
2. Render the `work` project in the editor. It writes `output/work.mp4`.
3. Cut it: `SOURCE=output/work.mp4 tools/split-slides.sh name:first:last`,
   with the frames the editor shows for the scene (60 a second). The clip
   and its last frame go to `artifacts/output/videos/studio/slides/`.
4. Refresh the hosted gallery to pick up saved renders. `python3 tools/gallery.py` rebuilds the offline snapshot. What a slide is for is
   in [the slide catalog](src/films/tetris-slides/slides.json). The [motif catalog](src/films/tetris-slides/motifs/catalog.json) holds the motif titles and descriptions.
5. When a slide is settled, list it in `src/films/tetris-slides/deck.ts`.

Write equations as TeX strings in the scene and pass them to `formula()` from
`src/components/base/base.tsx`. Canvas Commons renders them with its `Latex` component.

## Making a chapter of a film

A film is a folder in `src/films/`. Its `script.json` holds the chapters and
their spoken lines; `cues.json` holds how long each line lasts and when each
word starts; `assets/audio` is a link to the recorded lines in `artifacts/`. Its
`film.ts` passes these to `film()` from `base/film.ts`.

The voice comes from `tools/voice/make-voice.py <film>`, which speaks the
script with the scratch voice, checks every line back with speech-to-text,
writes `cues.json`, and re-voices nothing whose words are unchanged. (The four
earlier series came in with their own checked recordings, through a one-time
import tool removed with them; see `docs/design/unify-plan.md`.)

Each film keeps its research check in `src/films/<film>/tools/check.py`. Run it from the studio directory when updating a film’s evidence or recreating its data. For example:

```sh
python3 src/films/parity/tools/check.py /path/to/tetris-atlas-proofs
```

The scripts write to the owning film’s `data/` directory. Checks that replay placements share `tools/model.py`. The uniform check also needs the original preprint and regenerates the images in its film’s `assets/paper/` directory.

| Film | Check | Reads |
| --- | --- | --- |
| seven-bag | `src/films/seven-bag/tools/check.py` | the run logs, the certificate and the replays |
| parity | `src/films/parity/tools/check.py` | `CountSet.lean` and the board model |
| markov-state | `src/films/markov-state/tools/check.py` | `Markov.lean` on `feat/markov-state` |
| census-bounds | `src/films/census-bounds/tools/check.py` | the ledger in `proofs/CENSUS.md` |
| board-set | `src/films/board-set/tools/check.py` | the archive branch and its encoder, compiled with the pinned Rust toolchain |
| uniform | `src/films/uniform/tools/check.py` | the Burgiel preprint, the board model and the Lean statement |

For *Why random pieces always lose*, `python3
src/films/uniform/tools/check.py <tetris.ps>` cuts the pages of the author's preprint of Burgiel's "How to Lose at Tetris"
(the script says where the file comes from and checks its hash), plays the S and Z lane play on the board model,
and reads the Lean statement from `Proofs/Bridges/BurgielFull.lean` on `tetris-proofs`. The chapter sources are in [the film’s source notes](src/films/uniform/sources.md). The recorded narration follows
[src/films/uniform/script.json](src/films/uniform/script.json).

1. Write the chapter as a scene with `chapter(number, build)` from the
   film's `film.ts`. The build says each line with `voice.say(key)` and
   waits for a word with `voice.at('word')`; the engine plays the line, so
   the rendered chapter already has its voice. A scene that skips a line or
   says one out of order fails.
2. Give it a project of its own, `<film>-NN.ts`, so a still never replays
   the rest of the film. The config picks these up by name.
3. Render the project. In the editor page, `window.__cues` then holds when
   each line started.
4. `python3 tools/film.py take <film> <number> '<those starts as JSON>'`
   keeps the chapter; `join` joins the kept chapters with chapter marks and
   subtitles; `verify` checks the result against the script and itself.

## Music

No film has music yet; the author chooses it. Candidates are kept in
`artifacts/output/videos/studio/music/<name>/<name>.mp3`, one folder each, and
listed with their licences and credit lines in [the music candidate list](docs/design/music-candidates.json).

- `uv run --script tools/music-measure.py <tracks>` measures a track's length,
  loudness, how busy and bright it is, and its key. The chimes play C, D, E, G
  and A, so a key that holds those notes will not clash with them.
- `uv run --script tools/music-demo.py` plays each candidate under one kept
  chapter, lowered while the voice speaks, and writes `under-narration.m4a`
  beside it. The lowering is written from the script's timing, not detected.

The rate, corridor and graph slides draw real data. `python3
tools/make-graph.py` counts the 4,628,646 boards of the family by the last
digit of the cell count, replays fifteen bags from the stored strategy, and
writes `src/components/tetris/data/`. It takes about twenty seconds.

## Memory

The machine reset on 2026-12-20 during a render. The likely cause, seen
again in testing: every still taken from a long project leaves memory behind
in the page until it is reloaded, and a page that has been open for a day
has a great deal of it. Since then:

- One heavy job at a time: no render while an encode or another agent's
  heavy step runs.
- The editor, ffmpeg and the data scripts run under
  `tetris-atlas-proofs/proofs/scripts/census/bounded.py --mem-gb N -- ...`.
- Before rendering, the same script is attached to the rendering Chrome
  (`bounded.py --mem-gb 5 --attach <pid>`); `tools/chrome-mem.sh <pid>`
  reads its memory between steps.
- A slide is developed in the work project, alone first. A few stills per
  script call, never a long loop. The page is reloaded between batches and
  closed when the work is done.
