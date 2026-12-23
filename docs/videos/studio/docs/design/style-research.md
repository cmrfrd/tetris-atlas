# Style research: 2swap, Polylog, Morphocular, Logan Smith, No Boilerplate

Notes taken on 2026-12-18 while developing a house style for Tetris Atlas
videos. Each claim says how it was checked: **stills** (YouTube's public
thumbnails and preview frames), **code** (the channel's public source),
**description** (the video's own description), or **inferred**. Nothing here
was checked by watching or listening: narration, music, pacing and motion
are not covered.

Stills studied: 14 videos sampled at four frames each, and whole-video
timelines (one frame every 5 or 10 seconds) for 14 videos, about 1,940
frames. Copies are in `/tmp/tetris-infinite-proof/style-research/`.

## Tooling

| Channel | Tool | Source |
| --- | --- | --- |
| 2swap | SwapTube, his own C++/CUDA renderer on FFmpeg | description; `github.com/2swap/swaptube` |
| Polylog | Manim through 2024; Motion Canvas (their fork, Canvas Commons) from 2025 | description; `github.com/polylog-cs` |
| Morphocular | Morpho, his own Python library | description; `github.com/morpho-matters/morpholib`, `video-code` |
| Logan Smith | Manim for animation; Blender to edit; Audacity for sound | description |
| No Boilerplate | Markdown slides written in Obsidian, shown with presenterm, screenshotted and cut to audio in Reaper | `github.com/0atman/noboilerplate` README |

Of the five, only Logan Smith uses Manim today. Polylog's Manim-era repos
(`rubiks-cube-video`, `np-completeness`, `Astar`) are public; Logan Smith's
source was not found. The two engineering channels show that a technical
video can hold attention with very little motion.

## 2swap

- **Ground:** navy `#000044`, the renderer's default background (code).
- **Ink:** white by default for text, graph nodes and edges (code).
- **Accents:** graph palette `#0079ff`, `#00dfa2`, `#f6fa70`, `#ff0060`;
  plot curves `#0088ff` and `#ff0088` (code).
- **Type:** LaTeX through MicroTeX, so Computer Modern; equations morph
  glyph to glyph (code).
- **Timing:** narration is the clock. A "macroblock" is one spoken sentence
  and "microblocks" are the visual steps inside it. No frame counts are
  written; a low-resolution pass counts steps, then the full render fits
  them to the recorded audio (code).
- **Easing:** one function, a quadratic ease-in-out, used everywhere (code).
- **Graphs:** a live force simulation that never stops, with a gentle camera
  wobble. No bloom: the "glow" is a larger, fainter ring around each node.
  New edges fade toward white with age (code).
- **Sound:** code-synthesised "boink" and "clap"; music by 6884 (code,
  description).
- **Structure of "I Solved Connect 4" and "I Solved Klotski"** (stills):
  - Opens cold on the object. No title card.
  - Two actors for nearly the whole runtime: a small game board and the
    graph of its states, side by side.
  - Klotski climbs from a toy case to the real one: one block (the graph is
    a grid), then more blocks, then the full puzzle.
  - A few found images as punctuation: classical sculpture, a scanned 1988
    paper, a photo of the physical puzzle, one hand-drawn stick figure.
  - Almost no on-screen text.
  - Connect 4 ends by showing the explorable web page for the solution.
- **Connect 4 story order**, from his explanation page: weak versus strong
  solution; why weak is better; memorise versus compute; a puzzle for the
  viewer; one simple trick first; then the full language; results.

## Polylog

- **Palette:** Solarized only, stated as a rule in their project
  instructions. Ground base2 `#eee8d5`; body text base00 `#657b83`; accents
  red `#dc322f`, magenta `#d33682`, violet `#6c71c4`, blue `#268bd2`, cyan
  `#2aa198`, green `#859900`, yellow `#d0b700`, orange `#c1670c` (code).
- **Colour carries meaning:** a helper recolours formula fragments by role
  (NOT red, OR blue, AND orange); IEEE-754 fields have fixed colours (code).
- **Dark ground:** in the Rubik's Cube video the second topic (ciphers) runs
  on teal `#073642`, and the two topics are finally shown split-screen,
  cream beside teal (stills, code).
- **Type:** Computer Modern for everything; gray set as the class default
  (code).
- **Timing table:** 0.5, 1, 2, 3, 5 seconds, with 1 second the commonest
  move and the commonest pause (code).
- **Entrances:** objects arrive from off-screen (code).
- **Sound:** every motion has one. Clicks, pops, whooshes and ticks are
  chosen at random from small sets and slightly detuned, fired per element
  with a stagger; gains around -6 to -14 (code).
- **Authoring:** one scene class per beat, narration kept as a comment above
  the animation code, each scene rendered separately and assembled in an
  editor (code, inferred). No code syncs animation to a recorded voice.
- **Script:** prose with bracketed visual cues such as `[head]` for the
  presenter on camera (code).
- **On camera:** recent videos return to the presenter's face roughly every
  30 to 60 seconds and use interviews and real-world footage; about a third
  of frames are faces. The 2021 Rubik's video is animation throughout
  (stills).
- **Reusable ideas:** a spotlight that dims everything but one box; a lens
  that shows a second reading of the same data; a character with seven
  expressions.

## Morphocular

- **Ground as mode:** pink for the main exploration, pale yellow for recaps,
  lists and formal derivations, other pastels for special sections (stills).
  In the public code the default ground is tan `#f4f1c1`, with violet
  `#cd9be0` and green `#c1f4c2` for visualisation sections (code).
- **Type:** CMU Serif, set at the top of every scene; body text black, red
  for callouts (code).
- **Motion:** quadratic ease by default; 20 frames is the commonest move and
  30 the next, at 30 fps; entrances fade in with a small slide; a staggered
  "rollback" clears the screen (code).
- **Lines:** widths 4 to 7; arrows 6 to 7 with a fixed head; fills flat and
  often half transparent (code).
- **Timing:** each beat is keyed by hand to a timestamp in the narration
  (code).
- **Authoring:** one Python file per section, exported separately at
  1920×1080 and 60 fps, cut together afterwards (code, inferred).
- **Characters:** drawn poses stored as images, brought in at moments of
  commentary; a pause prompt invites the viewer to think (code, stills).
- **Composition:** one subject, centred, at a stable scale for long
  stretches; the object changes, the camera mostly does not (stills).
- **Caveat:** the public video code is two 2022 calculus videos. The pink
  and black-outline look of later videos is seen in stills only.

## Logan Smith (@_noisecode)

Engineering videos about Rust and C++, 15 to 50 minutes, animation only.
Channel description: "Videos about software engineering. No AI".

- **Ground:** pure black, for the whole video (stills).
- **Ink:** white text; three colours only, used as a fixed vocabulary for
  memory diagrams: green and purple segments for the fields of a value, red
  for heap data (stills).
- **Type:** code in a monospace face, headings in a LaTeX serif; text is
  small and sits top-left with a lot of empty frame (stills).
- **One vocabulary, reused:** a value is a horizontal bar cut into labelled
  fields, and a pointer is a white arrow to another bar. The same picture
  explains every type in the video (stills).
- **Persistence:** a line of code stays where it is while the diagram
  beneath it builds, so the eye never has to find it again (stills).
- **Lists build one line at a time** as each point is spoken (stills).
- **Editing:** Manim clips cut in Blender's video editor (description).
- Source code: not found.

## No Boilerplate (Tris Oaten)

"Fast, technical videos", about 10 minutes, mostly on Rust and tools.

- **The video is a slide deck.** Each frame is a still slide; nothing
  animates. Pace comes from the narration and from quick slide changes and
  small builds (stills; README).
- **Ground:** dark charcoal. **Type:** one monospace face for everything
  (stills; template sets Fira Code).
- **Slide anatomy:** a small title line at the top, one thing in the middle
  (an image, a quotation, a code block, a chart, a logo), and a highlighted
  caption bar near the bottom (stills).
- **The script is the source.** One markdown file per video holds the
  slides, with the narration as speaker notes under each (code).
- **Code on screen is checked.** A build step extracts every Rust and TOML
  block from the script and compiles it, so nothing shown is untested
  (code: `scripts/justfile`, `scripts/Templates/Template.md`).
- **Sources are footnoted** in the description, and corrections go in a
  pinned errata comment (description).
- Scripts through video 43 are public under CC0; later ones moved to his
  site's repository.

## Shared by the first three

- Computer Modern for all text.
- A small, fixed ground system that the video never leaves.
- One large subject per frame and very little text.
- One easing function and a short table of durations.
- Narration decides timing; animation is fitted to speech, not the reverse.
- Video is authored as many short clips and assembled in an editor.
- A recurring cast: graphs, presenter heads, or drawn characters.

## What the two engineering channels add

- **Restraint works.** Both hold a technical audience with a dark ground,
  one typeface and almost no motion. Motion is spent only where structure
  changes.
- **A fixed diagram vocabulary** (Logan Smith's bars and arrows) lets one
  picture carry a whole video.
- **Persistence of code:** keep the listing still and change what is around
  it.
- **Everything shown is checked:** code compiled from the script, sources
  footnoted, errata published.

## Second pass, 2026-12-21: recent Polylog and Morphocular

Storyboard frames (one every 10 s) of six recent Polylog videos (BB(5), the unit-distance/Erdős video, the
double-padlock postman, "the most powerful tool", radix sort, zero-knowledge Sudoku) and five Morphocular ones
(open and closed sets, rounding a random fraction, gears, Taylor series, the 100k Q&A). Motifs not in the first
pass, all **stills** unless marked:

- **Status tags on claims:** a small coloured tag on a statement, such as OPEN or SOLVED, "Will never halt",
  "Closed Form!", "NOT closed" or "closed!".
- **The section title becomes the running header:** a centred title card shrinks into the heading and stays. One
  header lists a chapter's sub-parts with the current one in colour and the rest grey.
- **Tables built row by row:** a baseline row set apart, and key rows lifted into a small card. A summary table
  closes the video.
- **A trade-off scorecard:** two column heads, each gaining one short line per beat, green for good and red for bad.
- **Named equations with quoted nicknames:** "Wheel-Coupling Equations", a red box stepping down the lines, and
  "Rolling" and "No-slip" in quotation marks under them, reused later. Quotation marks are kept for informal words.
- **Picture equations and strike-outs for "wrong":** shape ≠ shape, "Gears???" struck through, crossed-out shapes,
  "Wheels are NOT gears!", and "89 ≠ 104" with "Failure" beneath.
- **Span arrows and braces:** double-headed arrows labelled with a width, a bracket between two chart curves
  ("7x faster"), and a curly brace with a size label.
- **A persistent counter with a status icon:** a step counter beside the machine, and "Holdouts 0" in a corner.
- **A ghost overlay for repetition:** a shifted copy in a second colour laid over a curve, labelled "almost
  periodic".
- **Fine print and parenthetical asides:** "Slides! (unavoidably)", "(we're okay with this)".
- Less common: callback cards of earlier videos, small icons as list bullets, a highlighter band behind a key
  sentence, an inventory of what each party holds shown under it, and a dense derivation shown small with only the
  last line boxed.
- **Not found:** sticky notes, hand-drawn circles, paper textures (except a faint graph-paper grid behind plots),
  labelled Definition or Theorem boxes, and progress bars.
- **Layout:** Polylog centres short headings with a thin underline and leaves wide margins. Morphocular is denser,
  with left-aligned full-sentence definitions and bullets.
- **Ground as mode, confirmed:** the gear video explores on lilac and states its agenda ("This video", coloured
  bullets) on pale yellow.

## Music, 2026-12-22

Read from the video descriptions (not by listening):

- **Morphocular** lists four or five tracks per video "in order of first appearance": Icelandic Arpeggios,
  Checkmate, Ascending, Rubix Cube (credited to Audionautix.com), Orient, Falling Snow. The same handful recur
  from video to video (topology part 1, the gear video, Taylor series, compactness).
- **Polylog** credits Blue Dot Sessions: "From the Bodytonics album" (sorting, the 99%/100% video) and four named
  tracks in the zero-knowledge Sudoku video. One album per video, the same library each time. The BB(5) video's
  description names no music.

Neither description says how the music sits under the voice. Common practice (editing guides, not the channels):
instrumental only; a bed roughly 18 to 25 dB under the narration while it speaks, rising in pauses and section
breaks; the finished mix near -14 LUFS, the loudness YouTube turns louder uploads down to.

Measured in our own material the same day:

- The chime is one recorded note, a C (522 Hz), moved up the scale C, D, E, G, A. Music in C major, G major, F major
  or their relative minors holds all five notes. Because the chime is one sample detuned, its root could also be
  moved to suit a track.
- A kept chapter (seven-bag 13) measures -18.9 LUFS with peaks already near the limiter, about 5 dB under the
  level YouTube plays at. Reaching -14 needs a limiter on the finished mix, not a plain gain.
- Six candidate tracks, all CC BY and so usable with a credit in a video that earns money, are in the gallery
  under "Background music candidates" (`studio/docs/design/music-candidates.json`). They were chosen by licence and by
  measurement (`studio/tools/music-measure.py`), not by ear. The first six (ambient and soft piano, chosen for
  calm alone) were rejected by the author on 2026-12-22: "i want the music to be happy and calm". The second six
  are Kevin MacLeod tracks he tags both calm and bright, in C or G major.

## Showing a paper, 2026-12-22

How Polylog puts a paper on screen, from three videos and their repositories. **Stills** are a few 360p frames
of the moment; **code** is the public source.

- **The real first page, small, beside a credit (2022).** "The Simplest Sorting Algorithm" opens on the title
  card with the paper's first page standing upright at the right: a white page on the cream ground, not tilted,
  no drawn border or shadow, about three quarters of the frame high. It fades in while the title is written, and the
  line beside it reads "Based on this nice paper by Stanley Fung". It leaves with the card (stills).
- **The real first page, full frame (2024).** "And this year's Turing Award goes to…" cuts to the first page of
  Goldreich, Micali and Wigderson's paper filling the frame: title, authors and abstract. It drifts slowly
  upward for about five seconds and cuts away. Nothing is marked on it. The scan is in the repository
  (`derandomization/manim/img/paper-first-page.png`) but no scene uses it, so it was placed in the edit, not
  animated (stills, code).
- **The source re-set as a scrolling column (2026).** In "What OpenAI's breakthrough means for mathematics" the
  list of Erdős's problems is set again as cards (number, an OPEN or SOLVED tag, the statement in LaTeX) in a
  clipped column on the house ground. The column scrolls at reading speed, then runs fast to the one problem
  the video is about and stops; the other cards fade out and that one stays
  (`erdos-problem/src/scenes/ergr80ProblemScroll.tsx`: scroll 220 px a second, the run to the focus 820, the
  fade half a second) (code, stills).
- **Marking the key sentence.** On the two real pages nothing is marked: the narration carries it. In the
  scroll the mark is that everything else fades. The second pass (2026-12-21, above) also saw, less often, a
  highlighter band behind a key sentence.
- **Never seen:** a tilted or shadowed page, a hand-drawn circle or underline on a page, a zoom into a
  sentence, or a mock page.

What the "why random pieces always lose" slides take from this (`studio/src/films/uniform/parts.tsx`):

- The real first page stands upright beside its citation (the 2022 card), outlined in ink like every filled
  shape here, and enters with the house fade and small slide.
- A reading window shows the real pages at three pixels to the point, so the paper's 10 pt type is 30 px. It
  scrolls from the title through the pages and stops on the theorem (the 2024 drift and the 2026 scroll and
  stop).
- The key sentence is marked the house way: the rest of the page steps back to 40 percent, and a band of the
  "one we follow" yellow is drawn behind the statement, multiplied with the page so the type stays black.
- Their cream ground, Solarized colours and Computer Modern are not taken. The page keeps its own type; all
  the text around it is ours.
- The pages are cut from the author's preprint and nothing on them is redrawn. A caption says which copy is
  shown and that it is shown for citation.

## Not checked

Narration style, the sound mix as heard (whether either channel ducks its music, and by how much), pacing and
editing rhythm; Safari or other playback issues; any channel's stated reasons for its choices.
