# House style brief

A working record of what has been decided about the look, sound and
workflow of these videos, and what is still open. It is filled in from
questions answered on 2026-12-18. Research on the channels that inspired
it is in [style-research.md](style-research.md).

## What we are making

Two layers.

- **The base.** A house style that does not depend on the subject:
  grounds, ink, accents, type, frame, motion, sound, generic parts and the
  workflow. It is `studio/src/components/base/`, and nothing in it knows about Tetris.
- **A kit per subject.** The subject's cast and its meanings for the
  accents, built only from base parts. The first kit is `studio/src/components/tetris/`.

The slides on the gallery page were made for the Tetris videos: they are
built from base parts, and half of them carry wells or pieces. The plan was
to judge the base on neutral material first; in practice it was drawn up
alongside the first kit. Whether it holds for a second subject is still to
be tested, on the first video that is not about Tetris.

## Decisions

Answers in quotation marks are the author's own words.

| Topic | Answer | What follows from it |
| --- | --- | --- |
| On camera | Voice over animation throughout | No presenter footage. The animation carries every second, so rhythm comes from ground changes, a fixed cast and sound. |
| Scope | Broad from the start: "both a math + engineering channel" | The base serves two kinds of video equally: mathematics (proofs, structures, arguments) and engineering (how something is built, measured and made fast). Generic parts must cover formulas and proof steps as well as code, system diagrams, data layouts and benchmark charts. Tetris gets no special treatment in the base: no wells or pieces in the base kit or in the logo. |
| Feel | Exact with flashes of play | Calm and precise by default. Humour or spectacle is reserved for key moments and is the exception. |
| Audience | "curious viewers, but mostly focusing math/cs enthusiasts + researchers and engineers" | Assume comfort with proofs, graphs and code. Still show ideas before notation so a curious viewer can follow the picture. |
| Relation to the site | One identity | The video uses the site's colours, typeface and rules. A change made for video goes back into the site. |
| Cast | Abstract presences | No faces. Roles may be embodied simply: a hand that deals, a marker that moves, an opponent as a shape. |
| Sound | A sound only where the viewer must notice an action (revised 2026-12-21: "i don't want a chime for every action ever, only when we want the viewer to pay attention to a specific action, like playing a piece, emphasizing something") | A piece being played rings as it lands, on the frame it comes to rest; besides that, at most one note per chapter or slide, for the reveal it is about. Entrances of headings, captions, lines, arrows and steps are silent. Sounds sit on their own track. |
| On-screen text | "key terms and numbers + full statements when necessary and appropriate, full textual statements when it's critical" | Default to terms, numbers and short labels shown as they are spoken. A claim or theorem is written out in full when the argument depends on its exact wording. |
| Hand-off | Clips timed to a scratch voice | One clip per beat, timed to a synthetic read of the script, plus an assembled draft. The author re-records each line. |
| Editing | "i would prefer you edit as much as you can but with the assistance of an open source video editor ... so i can see and play with things as necessary but the open source video editor should also have an mcp or skill you can hook into so you can edit it directly as well" | The assembled draft is a real project in an open-source editor. The assistant edits the project file through a tool connection; the author opens the same project to adjust. See "Editor" below. |
| Picture format | 1080p at 60 fps | 1920 × 1080, 60 frames per second, matching the existing film. |
| Music | Chosen by the author in the edit | Clips ship without music. Sound effects sit on a separate track so music can go underneath. |
| Name | "The Art of Abstraction" | The channel name, given on 2026-12-18. It goes on the title and end slides. Whether the name is free on YouTube has not been checked. |
| Animation tool | Canvas Commons ("i think your opinion makes sense and to use canvas commons") | New series are authored in TypeScript with Canvas Commons, the Motion Canvas fork Polylog uses. The site's tokens, game engine and map renderer can be imported directly. The earlier Manim series were rebuilt in the house style ("i want eveyrthing in the new style/format", 2026-12-21) and then removed; see [unify-plan.md](unify-plan.md). See "Animation tool" below. |

## Look, third draft: soft and outlined

Decided on 2026-12-18 in a fourth round of questions, after the author
said: "i am slightly leaning more towards polylog/morphocular style". The
questions and the answers as given are in
[style-questions.md](style-questions.md). The page that showed the options
side by side was a trial and has been removed; the choices made from it are
the ones recorded here.

What the author takes from the two channels: soft coloured grounds, colour
that carries meaning, a calm centred subject, and a friendly drawn feel.
What is left out: a presenter on camera, and drawn characters.

| Topic | Decision |
| --- | --- |
| Ground | A tinted pastel that changes with the mode. Sky `#D8ECF7` is for looking at the subject. Lilac `#E7DEF6` is for stepping back from it: recaps, formal statements, and the slides that divide or close a video (chapter, end). A title opens on sky. The author chose "one ground for exploring, another for recaps and formal derivations"; the dividing slides are the assistant's addition. |
| Colour strength | Pastel fills with dark outlines. The vivid overprint inks are dropped. |
| Outlines | A dark outline on every filled shape, about 5 px on a 1080p frame. |
| Ink | Dark but slightly softened: "somewhere in between but leaning more morphocular". `#2B2B48`. Secondary text is `#55557A` (see "Secondary text"); an earlier grey, `#8A8AA6`, was too faint and is gone. |
| Overlaps | Fills mix where they overlap, so an overlap is itself a colour. |
| Colour meaning | A few meanings fixed for the whole channel; the rest assigned per video and held for that video. |
| Type | STIX Two Text stays; Inconsolata for code. |
| Usual frame | One centred subject; a fixed strip holds a statement or a line of code when it must stay on screen. Either or both, as needed. |
| Camera | Mostly still. |
| Pace | An ordinary move takes about two thirds of a second. |
| Motion | Smooth, no bounce. |
| Arrival | Fade in with a small slide. In the Tetris kit, pieces arrive from above: "because it's tetris i feel 16b is appropriate for this specific circumstance". |
| Presences | Shapes with roles; no faces. |
| Structure | Pause prompts and recap sections are both used. |
| Play | In the big reveals only, located and embellished case by case. |
| Sound | Soft pitched notes, only for a piece landing or the one reveal to notice. |
| Length | "10-15min ideally, but as long as it takes if necessary". |
| Titles | Impersonal. |

Review on 2026-12-19, after style frame 03: the author likes the seven
pastel piece colours (I `#FF9CCB`, O `#7DBDE8`, T `#FFE873`, S `#B5A4F0`,
Z `#8FD6A0`, L `#7FD3CF`, J `#FF9E7D`), and does not like the white halo
that marked "in play" ("i don't like the white background outline for 'in
play'"). The halo is dropped. The author also asked for more sample frames
to refine how the style is used.

### Focus: everything else steps back

Decided on 2026-12-19. The white halo and the shadow were both rejected
("i dont like the shadow affect"). Of four candidates shown side by side, the author chose B, in which
everything else steps back: "it highlights visually where the viewer
should look, i think this is a good design principle we should move
towards".

- Whatever the narration is about stays at full strength. Everything else
  on screen steps back to 40 percent opacity (`STEP_BACK`).
- Focus moves with the narration. A piece is at full strength while it
  falls and steps back once it has landed. When the subject becomes the
  whole board, the whole board returns to full strength.
- A frame shared by the subject and its context (the well a piece falls
  into, the axes of a chart, the strip) does not step back; it is what the
  eye measures against. A whole diagram that has become context steps back
  with its own frame, as one side of a comparison does.
- Stepping back is never used for anything else. A bag tile that has been
  played loses its fill instead; text that is secondary uses its own colour.
- Two other uses of transparency exist and are named so that they are not
  mistaken for stepping back. A guide behind the content (a grid line) is
  drawn in a solid colour thinned into its ground (`faint`). Where thousands
  of strokes overlap (the tree's 13,699 branches), each is part transparent
  so that density stays readable.
- Text that has stepped back falls below the contrast of principle 8. It
  was read while it was the subject, and it is meant to recede. This
  exemption is the assistant's proposal, not yet reviewed.

The sample sequence (`studio/src/films/tetris-slides/sequence-scene.tsx`, on the gallery page) shows this in motion. The completed
row still flashes white before it goes; whether that stays is open.

### Secondary text

The author found the grey secondary text "a little too faint and hard to
read". It was `#8A8AA6`, which measures 2.7 to 1 against the sky ground.
It is replaced by `#55557A` (`COLOR.second`), which measures 5.8 to 1
against sky and 5.4 to 1 against lilac. Secondary text is also set
smaller, so size carries the rank and colour only assists. Grey is no
longer used to mean "less important".

### Charts

The author asked for charts that are "a little more 'formal'", following
"proper rules whenever showing a chart, like labeling axes, having an
appropriate legend, units where appropriate". The rules:

1. The title says what is shown, in words a viewer could repeat.
2. Both axes are named, with the unit in the name.
3. An axis that measures an amount starts at zero. Ticks sit at even steps.
4. Every kind of mark has a row in the legend. One series alone is
   labelled directly, with no legend.
5. The values the narration depends on are written beside their points.
6. A mark is drawn only where a value was recorded. Anything drawn between
   records is named as such.
7. The source and its date are on the frame.
8. Numbers are written the same way everywhere, with thousands separators.

### Sets, after Morphocular

The author asked for the sets frame to look "more like morphocular and how
they do it". Frames of two Morphocular videos ("What is Topology", part 1,
and "Compactness") show: ovals and blobs with flat, part transparent
fills, so overlaps and nestings take a mixed colour; each set's outline and
label in the set's own colour; the label above the set and not boxed;
members as small dots; and a lot of empty ground. The sets slide
follows all of these but one: the author tried the coloured outline and
label and did not like them ("i actually don't like the same color
outline ... the text color i would prefer be black as well"), so outlines
and text stay in ink everywhere, with no exception for regions.

### Arrows and the board outline

Also from the review of 2026-12-19. The arrowhead should be "thinner and
less obtuse": the kit draws its own. A first slim version (0.6 units long, 0.26 wide) was then replaced at the author's request by one that is "size uniform but small": 0.32 units long and as wide,
used by every arrow (`arrow` and `curvedArrow` in `studio/src/components/base/base.tsx`). The
outline of a Tetris board should be thicker: it is twice the weight of the
pieces (`WALL`), and sits outside the well so it covers nothing.

### Slides

The author's word for these, from 2026-12-19: "instead of 'cards' can we
refer to these as 'slides'". A slide is one kind of frame with its own
build. [`../../../gallery.html`](../../../gallery.html) shows seventeen, each a scene in
`studio/src/films/tetris-slides/` built from the kit: `studio/src/components/base/` for every
video, `studio/src/components/tetris/` for this one.

| Group | Slides |
| --- | --- |
| Opening, dividing and closing | title, chapter, number, end |
| The subject | subject with strip, compare, pause prompt, recap |
| Explaining | tree, statement, code, chart, sets, flow |
| The argument and the whole picture (added 2026-12-20, awaiting review) | rate, corridor, graph |

Each slide is a short animation ("make each slide a 'mini video' of the
resulting animated slide"), rendered to
`artifacts/output/videos/studio/slides/<name>.mp4` with its last frame as a
PNG beside it. A project is rendered once and `studio/tools/split-slides.sh`
cuts it at the scene boundaries the editor reports.

How a slide builds, in every case: parts arrive when the narration would
reach them (principle 4); the part being introduced is at full strength
and what came before steps back (principle 1); at the end everything that
matters stands in full. The moves are the base entrance (fade with a small
slide), a line drawn on from one end, a Tetris piece coming down from
above, and a count that runs; each arrival has a soft pitched note.

The tree slide shows every order of one bag: seven choices for the first
piece, six for the second, down to one, 5,040 paths in all. All 13,699
branches are drawn. From the fifth piece on they are closer than a pixel
and read as a band, which is left as it is. The tree then steps back and
one order is followed from top to bottom.

Conventions the slides share. This list is the authority; the gallery page
shows a copy (`studio/gallery/assets/slide-conventions.html`).

| Mark | Meaning | Decided by |
| --- | --- | --- |
| Fade in with a small slide upward | The ordinary way anything arrives. | author |
| Coming down from above | A Tetris piece arriving. | author |
| Drawn on from one end | A line, an axis, a wall or an arrow. | assistant |
| A soft pitched note | A piece has landed (it sounds as the piece stops), or the one thing on screen to notice has arrived. Nothing else makes a sound. | author |
| A row of seven lettered tiles above a board | That board's bag: the pieces still to come. The bag always sits above its board. | author |
| Full strength | What the narration is about right now. | author |
| Stepped back to 40 percent | On screen for context, but not the subject right now. | author |
| A tile or square with no fill | Spent, or not yet reached. | assistant |
| Dashed outline, no fill | Still open, or an empty slot. | assistant |
| A cross drawn over a part, which then leaves | Not in our game: something other games have, shown only to be taken away (the hold box, the next column). | author |
| Smaller text in a dark grey-violet | Secondary text that must still be read: a source, a subtitle, a file name. | author asked; colour by the assistant |
| A heavy outline, twice the usual weight | The board. Pieces inside it keep the usual weight. | author |
| A dotted line across a board's top, wall to wall | The top edge of the board: its open top, where pieces come in. Every board has one, whatever its height. | author asked; dots by the assistant |
| A small arrowhead, as wide as it is long | Every arrow, straight or curved. | author |
| Sky ground | Looking at the subject. | author |
| Lilac ground | Stepping back from the subject: recaps, formal statements, and the slides that divide or close the video. | author; dividing slides by the assistant |
| A heading at the top left | A chart or a diagram. Title, chapter, number and statement slides are centred instead. | assistant |
| A coloured band behind a line of code | That line has the meaning the slide names beside the band. The code itself stays in ink. | assistant |

Three slides were added on 2026-12-20 at the author's request ("a slide/maybe
2 slides explaining the theory as to why an optimal solver must hit 0.4
lines / piece" and "a much more interactive visual of the whole 'graph' of
our solution where we zoom out ... then zoom in on a node showing it and
walking several nodes"). They live in the `work` project until reviewed.

- **Rate.** Each piece adds 4 cells, each line removes 10, and the board
  holds at most 200, so cells = 4n − 10L stays between 0 and 200 and
  0.4n − 20 ≤ L ≤ 0.4n. Two real bags are played beside running counters.
  The slide says "any player that never loses", not "optimal solver",
  because the law holds for every surviving player. Source:
  `Proofs/Survival/ClearRate.lean`, `bags_sandwich`, on the proofs branch.
- **Corridor.** The same law as a formal chart: lines cleared against
  pieces placed, the band between the two bounds, and one real game of
  fifteen bags (105 pieces, 39 lines, 30 cells left) climbing inside it.
- **Graph.** The whole strategy at three depths. Wide: the 4,628,646
  boards in five clusters by the last digit of the cell count (923,985
  ending in 0; 930,250 in 8; 932,515 in 6; 923,746 in 4; 918,150 in 2), set
  in a ring because a bag adds 28 cells and a line removes 10, so every bag
  moves a board to the next cluster. The dive: one unbroken move, sixty-four
  times closer, into one dot, the empty board. That dot stays on a straight
  path across the screen, the dots around it thin out as they pass, and the
  dot itself grows into the board's tile (the author, 2026-12-21: "the zoom
  in isn't that clean, it should be seamless"). The pull-back at the end is
  the same move in reverse. Close: that board as a node with five edges. Each edge is labelled with
  the word "bag" and seven tiles, the order of the bag that leads along it
  (the author, 2026-12-21: "showing each edge as 'bag ...' to show that its'
  bags and have one edge be ellipses showing there are more"). One edge
  goes to the board this bag ends on, in piece colours; three go to other
  boards, each by a real order that ends there, in slate; the fifth ends in
  an ellipsis and the count of the rest (498 of 502 for the first bag). The view walks five real bags
  from node to node, once round the ring, then pulls back and draws the
  path. This is the one slide where the camera moves; "mostly still"
  remains the rule elsewhere.

  The author on 2026-12-21: "yes a deeper zoom ... keep beauty of
  presentation and exposition priority for this scene over complete 100%
  accuracy for the sake of visual clarity for the viewer". So the layout is
  drawn, not measured: one dot stands for about a thousand boards, the dots
  of a cluster are set out as a seed head, and where a board sits in its
  cluster means nothing. The slide says this on screen. Counts, boards,
  pieces and moves stay real. An earlier version drew each group as a
  square of measured density; it read as noise and was dropped.

The data for all three comes from `studio/tools/make-graph.py`, which counts the
frozen family list and replays stored moves; nothing is searched.

The slides hold real content: counts from
`proofs-bend/solution/README.md` in the rule-player worktree, and lines 266
to 271 of `Proofs/FamilyVerifier.bend` quoted verbatim.

Still provisional: which colour meanings are fixed for the whole channel,
and the note, which is a synthesised placeholder. After a row clears, each
remnant of a piece keeps its colour and gets its own outline.

## The values

Every value below is a name in `studio/src/components/base/tokens.ts`; a slide that
needs one uses the name. Where the author decided the value, the passage
above says so; the rest are the assistant's and open to review.

| What | Value | Name |
| --- | --- | --- |
| Frame | 32 by 18 units of 60 px: 1920 by 1080, at 60 frames a second | `U`, `FRAME`, `px` |
| Grounds | sky `#D8ECF7`, lilac `#E7DEF6` | `COLOR.sky`, `COLOR.lilac` |
| Ink | `#2B2B48` | `COLOR.ink` |
| Secondary text | `#55557A` | `COLOR.second` |
| A flash as something completes | white, for an instant, outlined like any fill | `COLOR.flash` |
| Accents | seven pastels, named by hue: rose `#FF9CCB`, blue `#7DBDE8`, yellow `#FFE873`, violet `#B5A4F0`, green `#8FD6A0`, teal `#7FD3CF`, coral `#FF9E7D` | `ACCENT` |
| Naming pieces | In narration and on screen, a piece is named by its letter (I, O, T, S, Z, J, L), never by its colour or a nickname such as "the square" or "the long bar" (the author, 2026-12-21). | script |
| A panel or strip on a ground | the ground mixed 55 percent toward white | `tint` |
| A guide behind the content | the secondary colour mixed 35 percent into the ground | `faint` |
| A shape whose parts are not told apart | ink mixed 30 percent into the ground ("slate") | `slate` |
| Type | fine 30 px, small 34, text 37, large 55, title 74, display 102; code 40 | `TYPE` |
| Faces | STIX Two Text; Inconsolata for code | `FONT` |
| Stroke weights | 5 px for outlines, arrows and axes; 3 px for one line among many or a miniature; 2 px for a guide. A coloured line lies on an ink line 11 px wide. Where thousands of strokes are drawn as one (the tree), they taper from 4 px to 1. | `LINE`, `FINE`, `HAIR`, `CASING` |
| Corners | 7.5 px for boxes, tiles and markers; Tetris cells stay square | `RADIUS` |
| An open outline | dashes of 14 px with gaps of 14 | `DASH` |
| Stepping back | to 40 percent | `STEP_BACK` |
| The slide of an entrance | 24 px upward | `SLIDE` |
| The move of one element | a third of a second (quick), two thirds (the ordinary move), one second (slow), with one easing in and out | `TIME`, `ease` |
| A process shown as it happens | as long as it needs: a curve drawn over its data, a count running, a run of pieces, the camera | timed in the slide |
| The note | one recorded note, moved up a pentatonic scale | `SCALE`, `note` |

The Tetris kit (`studio/src/components/tetris/pieces.tsx`) adds what only Tetris needs:
the meaning of the accents (`PIECE_COLOR`: I rose, O blue, T yellow, S
violet, Z green, L teal, J coral), the board's outline at twice the usual
weight (`WALL`), the board's top as a row of round dots, and the pieces'
entrance from above (`raised`, `land`).

The top was asked for on 2026-12-22 ("the 'top' of the board should be a
dotted line"). `walls()` draws it, so every board has it: the standard board,
wells of any height, miniatures and silhouettes. The dots run from the inner
face of one wall to the other, on the top row's upper edge. They have the
weight of the board's cell outlines (`LINE`, or `FINE` in a miniature), which
reads as clearly lighter than the walls. Their centres are spread evenly about
four dot widths apart (`DOT_PITCH`), with the same space left at each wall.
They are dots, not dashes, because a dash already means "still open, or an
empty slot". They belong to the walls: they fade in with a board that enters,
and they draw on from the left with walls that are drawn on.

Every board, bag row and mark in the films, slides and motifs comes from this
kit. The pieces are `block`, `piece`, `pieceRow` (with `pieceLefts`),
`standing` and `glyph`. The bag is `bagRow` (an `order` for a row dealt in
order), `bagAbove` with `BAG_ABOVE`, `playedFrom`, `spend` and `refill`. The
board is `walls`, `Well` (`under` for labels under the columns, `cross` and
`holeCross` for a hole, `clear` with a hook for the instant the rows go),
`standardWell`, `miniBoard`, `silhouette`, `cellsOf`, `heightsOf` and
`masksOf`.

### What a colour means

Principle 6 asks for one meaning for each mark. For colour this is only
partly met, and it is an open question for the author. As the slides stand:

- In a Tetris video the seven accents are first the seven pieces.
- A slide with no pieces on it also uses accents as plain fills, and names
  what each means on the slide (a legend, a label or a band's note): the
  areas of the two charts are blue, the three boxes of the flow slide are
  blue, yellow and green, the two bands of the code slide are yellow and
  green, the sets are teal and yellow, a chapter's progress is violet.
- Yellow is also the marker for "the one we follow": a recorded point on a
  chart, a lit dot on the graph.

The assistant's proposal: keep the pieces' colours for pieces, fix yellow
for "the one we follow" across the channel, and let other fills be named
slide by slide. Not yet reviewed.

## Design principles

The author asked on 2026-12-19 that design choices rest on "proper" design
principles from now on. These are the ones the style is held to. Each
names where it comes from, so it can be checked. A new frame or component
is reviewed against this list before it is shown.

1. **One focus at a time.** At any moment the viewer should know where to
   look without being told. The subject is at full strength and the rest
   steps back. (The signalling principle in Mayer's research on multimedia
   learning; contrast as the first tool of visual hierarchy.)
2. **Nothing on screen that is not being used.** If the narration does not
   need it now or soon, it is not there. (Mayer's coherence principle;
   Tufte's "data-ink".)
3. **Words sit beside what they name.** A label goes on or next to its
   object; a legend is the fallback. Labels stay in ink even when they name
   a coloured region (the author, of the sets slide: "the text color i
   would prefer be black as well"). (Mayer's spatial contiguity principle.)
4. **Picture and voice arrive together.** A thing appears when it is
   spoken of, not before. Lists and recaps build one line at a time.
   (Mayer's temporal contiguity and segmenting principles.)
5. **The voice explains; the screen does not repeat it.** On-screen text
   is for names, numbers, statements and code, not for sentences the
   narrator is reading aloud. (Mayer's redundancy principle.)
6. **One meaning for each mark.** A colour, a dash, a fade or a ground
   means one thing, everywhere. If two meanings want the same mark, one of
   them gets a different mark. (Consistency; this is why stepping back and
   "spent" are drawn differently.)
7. **Rank by size and position first, colour last.** Importance is shown
   by scale, weight and place. Colour is kept for meaning. Nothing depends
   on colour alone to be understood. (Typographic hierarchy; accessible
   design practice.)
8. **Text must be readable.** Text and its ground differ by at least 4.5
   to 1 in contrast, 3 to 1 for text of 24 px or more at 1080p. The
   smallest text on a 1080p frame is 30 px, `TYPE.fine`. Text that has
   stepped back is exempt (see "Focus"). (WCAG 2 contrast criteria; the
   size floor and the exemption are the assistant's.)
9. **Things that belong together look and sit together.** Related items
   share a colour, an alignment or an enclosure, and are closer to each
   other than to anything else. (The Gestalt laws of proximity and
   similarity.)
10. **Things stay where they are.** What persists keeps its place, so the
    eye never has to find it again. The object changes; the camera mostly
    does not. (Object constancy; taken from Logan Smith's and
    Morphocular's practice.)
11. **Motion means something.** A thing moves because it changes, arrives
    or leaves, never for decoration; one easing, and a short table of
    durations for the move of one element (see "The values"). (Disney's
    and later interface-motion practice: motion as explanation.)
12. **Show the real thing.** Numbers are the recorded ones, code is quoted,
    formulas come from LaTeX, and a chart follows the chart rules above.
    What is not known is not drawn. (Tufte's graphical integrity.)

## Look, second draft, superseded: overprint

Decided on 2026-12-18 after two rounds of specimens. The first draft (the
site's grey paper, graphite and chalk) was rejected: "we need more color in
this setup this looks too brutalist, i would rather go for an 'optimist'
feel".

| Topic | Decision |
| --- | --- |
| Feel | Optimistic and colourful, still exact. |
| Palette | "Overprint": three printing inks on off-white paper. Where inks overlap they multiply, so three inks give seven colours. |
| Ground | Paper `#F7F5EF`. |
| Ink | `#1B1B3A` for text, lines and outlines; `#77779A` for what has passed. |
| The three inks | Blue `#0078BF`, pink `#FF48B0`, yellow `#FFE800`. |
| The four mixtures | Blue + yellow `#006D00`, pink + yellow `#FF4200`, blue + pink `#002284`, all three `#001F00`. These come out dark and may be lightened. |
| Text face | STIX Two Text. |
| Code face | Inconsolata, the usual companion to Times-like text. IBM Plex Mono, JetBrains Mono and Courier Prime were rejected. |
| Shapes | Slightly softened: small corner radius on boxes, tiles and markers, round chart points, round line ends. Tetris cells stay square. |
| Settled Tetris cells | Each piece in its own colour. |
| "In play" | Provisional: a yellow highlighter for text and regions; an ink outline for objects. |

**Seven pieces, seven colours.** Three inks have exactly seven non-empty
combinations. The three pieces that are their own mirror image (I, O, T)
take the pure inks; the four that come in mirror pairs (S and Z, L and J)
take the mixtures. Current assignment: I pink, O blue, T yellow, S navy,
Z green, L three-ink, J red. None matches the arcade game's colouring.

**Consequence for the site.** "One identity" still holds, so the site is to
be restyled to this palette later.

Superseded by the third draft above. Kept from it: STIX Two Text,
Inconsolata, softened shapes, and each piece in its own colour.

## Rendering maths cleanly

Use the Canvas Commons `Latex` component through `formula()` in
`base/base.tsx`. Keep one-off TeX expressions with their scenes. For an
upright name with a descender, use `\smash[b]{\mathrm{play}}_{\sigma}`
to keep the subscript from sitting too low. Check new formulas at render
size, including their spacing against nearby labels.

## First draft, superseded: inherited from the site

"One identity" makes the site's design system the first draft of the base.
It is recorded in the `tetris-atlas-site` worktree at `site/docs/design.md`.

- **Ground:** paper `#7E8B90`, a mid tone.
- **Ink:** graphite `#161C1F` for anything settled and for text; graphite
  soft `#4A5458` for what has passed.
- **Now:** chalk `#F6F4EE` for whatever is happening at this instant, and
  nothing else.
- **Type:** STIX Two Text, regular and italic. Italic for variables.
- **Unit:** one cell. Sizes and gaps are whole cells or fixed fractions.
- **Line:** one stroke weight.
- **Shape:** squares, one disc, one ring. No shadows or gradients.

Still to be settled for video, because the site did not need them:

- More than one ground. A voice-only video needs a visible change of mode,
  as Morphocular and early Polylog do with ground colour. A maths and
  engineering channel has natural modes to mark: exploring, proving,
  building and measuring.
- Accent colours with fixed roles. The site has none; a general channel
  needs a few for distinguishing things in diagrams and charts.
- Whether a mid-tone ground holds up on phones and in thumbnails.
- The timing table, the easing curve, and how things enter and leave.
- The sound palette.

## Animation tool

Canvas Commons was chosen on 2026-12-18 over staying with Manim.

Reasons:

- The site is TypeScript drawing on a canvas, so video and site can share
  one tokens module, the game engine (which matches the native player move
  for move) and the map renderer.
- It has a live preview with a timeline that can be scrubbed against audio.
- Animated code listings are built in, which suits the engineering half of
  the channel.
- Large data scenes run comfortably in a browser canvas.
- Polylog has published five videos made this way, with their instructions.

Risks accepted, to be checked in the first spike before anything else is
built on it:

1. **Maths typesetting.** Manim uses real LaTeX; Canvas Commons typesets in
   the browser. Check that full statements and STIX Two both work.
2. **Unattended rendering.** Check that a scene can be rendered from the
   command line without a person clicking in the editor.
3. **Audio.** Check sound effects and timing to a voice track.
4. **Dependency.** Canvas Commons is a small fork (315 stars) of Motion
   Canvas, which has had no release since early 2025.

If the first two fail, the fallback is Manim with the same style sheet. (Both passed, and the Manim pipeline was removed on 2026-12-21, so there is no fallback now.)

### First spike, 2026-12-18

A 16-second style frame was built as a throwaway spike, using bun only. The
spike grew into `../studio/` (see [unify-plan.md](unify-plan.md)). Results:

| Check | Result |
| --- | --- |
| Runs under bun | Yes. Install, typecheck and the editor all run with bun; node was not used. |
| Maths | The built-in formula component uses MathJax 3 and its own Computer Modern-style glyphs, which do not match STIX Two. Real LaTeX with the `stix2` package, converted to SVG with `dvisvgm` and placed as an image, does match and works. A proper component for this is still to be written. |
| Unattended rendering | Works by scripting the editor page: `window.commons.renderer.render(...)` produced a 1920 × 1080, 60 fps H.264 file with AAC audio in about 6 seconds for 16 seconds of video. It needs a browser page open; a standalone command would drive a headless browser the same way. |
| Audio | Sounds placed in the scene with `sound(...).gain().detune().play()` are in the exported file at the right times. Timing to a voice track was not tested. |
| Fonts | Canvas text falls back silently if a face is not loaded, so the project waits for every face before the first frame. |
| Code listings | The built-in component works. Its "selection" dims the other lines very strongly, so the spike marked the lines in play with a bar instead (now a coloured band; see the conventions). Animated edits were not tested. |

Tested since: timing to a voice track and long scenes (five films, the longest
18 minutes, each chapter timed to its narration and verified). Not yet tested:
animated code edits, and a headless render outside the assistant's browser
connection.


The Manim pipeline's voice, caption and verification scripts have their
equivalents in `studio/tools/` (`film.py` and `voice/`), and the Manim series
were removed on 2026-12-21 once their rebuilt films matched.

## Editor

The request is an open-source editor that the author can open and that the
assistant can edit directly. Candidates were checked on 2026-12-18 from
their public repositories; none has been installed or run here.

| Option | How the assistant edits | Fit for this Mac |
| --- | --- | --- |
| **Shotcut** with `matrodrigs/shotcut-mcp` (MIT) | Edits saved `.mlt` project files in validated, backed-up transactions; can preview frames and render | The server's tests run on macOS; its real-render tests run on Windows only. Shotcut itself has a macOS build. |
| **Kdenlive** with `mhbxyz/kdenlive-mcp` (MIT) | Writes native Kdenlive projects, 37 tools | Linux only for now, by its own README. |
| **Kdenlive** with `D-Ogi/mcp-kdenlive` | Controls a running, patched Kdenlive over D-Bus | Needs a patched build; D-Bus points to Linux. |
| **DaVinci Resolve** with `samuelgursky/davinci-resolve-mcp` | Most mature connection by far | Resolve is not open source, so it does not meet the request. |

**What Polylog uses.** The author asked to start from "the same software
polylog uses". Their public repositories hold Kdenlive project files
(`alpha-code/postproduction/`, `universal-search/postproduction/`, 2022 to
2023) and Audacity projects for sound (`rubiks-cube-video`, `Astar`,
`universal-search`). Their Motion Canvas repositories from 2025 on hold no
editor files, so what they cut with today is not confirmed. The choice of
editor is open again and is to be discussed before anything is installed.

Shotcut was the leading candidate before that. Both Shotcut and Kdenlive store a
project as a plain XML file over the same engine (MLT), so the assistant
can also write the project file with its own scripts if a third-party
server proves unreliable.

Blender is a second open-source route: Logan Smith cuts his Manim videos
in Blender's video editor, Blender is scriptable in Python, and
`ahujasid/mcp-for-blender` (GPL-3.0) is a widely used connector. It was built for 3D
work, so its fit for timeline editing is unchecked.

Caveats: these servers are small, recent, third-party projects that would
run on the author's machine, so the chosen one should be read before it is
installed. Shotcut is capable for assembling clips, voice, music and
effects, but it is less polished than Resolve or Final Cut.

## Open questions

1. Which editor: Kdenlive, as Polylog used, or Shotcut. To be discussed.
2. Whether "The Art of Abstraction" is free as a channel name.
3. What a colour means across a video and across the channel: see "What a
   colour means" for where the slides stand and what is proposed.
4. Whether a completed row should still flash white.
5. Whether stepped-back text may fall below the contrast rule, as it does
   now (about 2.2 to 1 on sky).
6. Whether the seven accents can be told apart by viewers with the common
   forms of colour blindness. Not yet checked; principle 7 asks for it.
7. Whether the base holds for a subject other than Tetris.

## Next steps

The base and the kit exist (`studio/`), the seven-bag film and the four
earlier series are rebuilt on them, and the Manim sources are removed. What is
left in [unify-plan.md](unify-plan.md) is the author's voice and the final
review.
