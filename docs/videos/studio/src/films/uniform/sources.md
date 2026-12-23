# Sources for Why random pieces always lose

The [recorded narration](script.json) follows six chapters. The [film check](tools/check.py) reproduces the examples and paper scans.

## References

- Heidi Burgiel, "How to Lose at Tetris", The Mathematical Gazette 81 (491), July 1997, pages 194 to 200, doi 10.2307/3619195 (Crossref and the publisher's page, read 2026-12-22).
- The author's preprint, 7 pages, TeX output dated 1996-01-24: http://www.geom.uiuc.edu/java/tetris/tetris.ps, linked from http://www.geom.uiuc.edu/java/tetris/ (The Geometry Center). Page numbers on the slides and below are the preprint's. The publisher shows only the opening paragraphs of the printed version; they match the preprint's. The rest of the printed text was not seen.
- The author's own short account of the proof: http://www.geom.uiuc.edu/java/tetris/explanation.html.
- proofs/Proofs/Bridges/BurgielFull.lean on the branch tetris-proofs, read with git at commit 0f1afe81 (2026-12-04). Not built for these slides.
- src/films/uniform/tools/check.py writes src/films/uniform/data/uniform.json and the page images in src/films/uniform/assets/paper/.

## 1. A fresh draw

- **Seven pieces, each new one drawn at random from all seven**  
  the paper's definition of the game, preprint page 1: "another tetromino (randomly selected from the set of seven possible tetrominoes) appears at the top of the board". Equal chances and independence are the model these slides state; the paper's probability step needs only independent draws in which every piece has a positive chance.
- **1/7 under each piece**  
  the uniform model: seven pieces, equal chances
- **The draw Z J I J J T J O Z L O T J J Z I O Z**  
  src/films/uniform/tools/check.py: Python random.Random(1997), eighteen randrange(7) draws into I J L O S T Z; the first immediate repeat is J J at places 4 and 5

## 2. A sequence nobody survives

- **How to Lose at Tetris; Heidi Burgiel; The Mathematical Gazette 81 (July 1997), pages 194 to 200**  
  Crossref record for doi 10.2307/3619195 and the publisher's page (Cambridge Core), both read 2026-12-22
- **"the author's preprint, 1996: first page, shown for citation"**  
  the PostScript file's own header (TeX output 1996.01.24) and The Geometry Center page that links it as "a PostScript preprint of the author's research paper"
- **Theorem 1, shown as printed: "The Tetris game consisting of only Z-tetrominoes alternating orientation will always end before 70,000 tetrominoes have been played."**  
  preprint page 3 (the image is the page itself)
- **The two "Z-tetrominoes" are our pieces S and Z**  
  preprint page 2, Definition and Figure 2: a left handed Z-tetromino and its mirror image, the right handed one
- **on the 10 by 20 board**  
  preprint page 1: "a grid or 'board' ten units wide and twenty units tall"
- **every way of playing loses**  
  preprint page 2: "a sequence of tetrominoes that will fill up the board no matter how the player places them"
- **within 70,000 pieces**  
  Theorem 1 as stated. Its proof counts 69,600 (preprint page 4), which is not on screen

## 3. The five lanes

- **Upright, each piece fills one of five lanes**  
  preprint page 4: "they must place all the tetrominoes vertically in five 'lanes', each lane two columns wide"; the Lemma on page 3 bounds every other placement (at most 120)
- **S stacks neatly on S, and Z on Z**  
  the author's explanation page: "unless S's are stacked on other S's and Z's are stacked with Z's, holes form"; checked on the board model: in the 105 pieces shown no empty cell is left under a piece except the five on the floor
- **Five lanes cannot be shared evenly, so one kind of stack grows faster**  
  preprint page 4: "Since there are an odd number of lanes, there must be a majority of either right handed or left handed Z's on top"; explanation page: "this inequality will make some of the stacks grow faster than others"
- **The lanes marked Z Z S S S**  
  the example's choice (two lanes for Z on the left, three for S, as in the paper's Figure 3); any split of five is uneven
- **The counter: 105 pieces played, then 106**  
  src/films/uniform/tools/check.py on tools/model.py: each piece upright on the lowest lane of its own kind; 105 fit, 33 rows clear; the paper's bound for this moment is "after at most 240" (page 4)
- **Piece 106 is a Z with no room on a Z stack**  
  the same play: placed on either Z lane it would end above the top after the rows clear
- **On an S stack it leaves a hole two cells deep**  
  preprint page 4: "a hole two cells deep and one cell wide forms"; the board model leaves cells (9,1) and (9,2) empty, marked with crosses
- **"the paper's argument (its Figure 3), played on our board model"**  
  Figure 3 is on preprint page 5; the board model is tools/model.py

## 4. The claim in Lean

- **The four lines of Lean**  
  theorem bfu_sz_lost_alternating, copied by src/films/uniform/tools/check.py from proofs/Proofs/Bridges/BurgielFull.lean, branch tetris-proofs, commit 0f1afe81
- **every way of placing the pieces is lost within 12,564,711 pieces**  
  the same statement: ∃ n ≤ 12564711, isLost GameConfig.standard (boardSeq GameConfig.standard pls ∅ n), for every sequence of valid placements whose pieces are S at even steps and Z at odd steps
- **A looser count than the paper's 70,000, whose own bounds it calls "very loose"**  
  Theorem 1 (preprint page 3); "The bounds found in this paper are very loose" (preprint page 6)
- **Not in this theorem: the probability step, and whether the Lean game matches the engine**  
  the statement has no probability in it; the films' standing wording is that the engine correspondence is open
- **Not checked here**  
  the Lean files were read, not built. The check script found no sorry, admit, native_decide or axiom in the seven Burgiel files; their imports were not searched.

## 5. Why the run arrives

- **Theorem 2 and the first lines of its proof, shown as printed**  
  preprint page 6 (the image is the page itself): "Almost all Tetris games must eventually end." and "A randomly generated infinite string of tetrominoes will, with probability one, contain any given finite sequence of tetrominoes."
- **the paper's run: 127,200 pieces, S and Z in turn: lost from any board**  
  preprint page 6: "whenever a string of (240 · 2 + 50) · 240 = 127,200 Z-tetrominoes of alternating orientations occurs in a Tetris game, the game must end"
- **Pr[the run is missing from the first mk pieces] ≤ (1 − 7^−k)^m → 0**  
  the standard block argument, not in the paper (which states the fact without proof): the first mk draws hold m blocks of k draws; each block equals the run with chance 7^−k; the blocks are independent; if the run is missing, no block equals it
- **With probability 1 the losing run arrives, and the game ends**  
  Theorem 2 with its proof (preprint page 6)
- **Not every game: dealt only O pieces, play can go on for ever**  
  preprint pages 4 to 6: "A game in which only square tetrominoes (four cells arranged in a square) are dropped can go on forever."

## 6. What the bag changes

- **A bag deals each of the seven pieces once; then a fresh bag, in any order**  
  the project's rules (AGENTS.md, "7-bag randomness"; the seven-bag film, chapter 2)
- **The two bags: I O T J L S Z, then S Z …**  
  an example chosen so that the S and Z of two bags meet; nine hand-picked placements replayed on tools/model.py by src/films/uniform/tools/check.py (no holes, no cleared rows)
- **S and Z can come in turn for 4 pieces at most; after that, the bag holds neither**  
  src/films/uniform/tools/check.py counts every way three bags in a row can hold their S and Z: the longest stretch of pieces that are all S or Z is 4
- **The paper's argument needs a long run of S and Z; a bag never deals one, so it does not apply**  
  preprint pages 3 to 6 (the argument); the count above. This says only that this argument fails for the bag, not that no other losing deal exists.
- **Can the seven-bag game be played for ever?**  
  left as a question on purpose. The films' wording for what is known: the kernel proves that if the checker accepts, play never ends; acceptance is run natively; the engine correspondence is open.

<details>
<summary>Original slide narration drafts</summary>

**1  The usual game**

In the usual mathematical version of Tetris, every new piece is drawn at random. It is one of the seven, each equally likely, and the draw does not depend on anything that came before. Nothing is ever used up, so the same piece can come twice in a row, or ten times.

**2  The paper**

In 1997 Heidi Burgiel published a short paper with a blunt title: How to Lose at Tetris. Here is its first theorem. Deal only two pieces, which the paper calls Z-tetrominoes of two orientations and we call S and Z, one after the other. On the standard board, ten wide and twenty tall, no way of placing them survives: the game ends before seventy thousand pieces have been played.

**3  S, Z, S, Z, …**

Why can nobody survive it? Stood upright, an S or a Z is two columns wide, so it falls into one of five lanes. The paper shows that anything else, a piece laid flat or straddling two lanes, can be done at most a hundred and twenty times before the game is lost. Inside a lane, S stacks neatly on S, and Z on Z. But there are five lanes, and five is odd: they cannot be shared evenly. Here two lanes take Z and three take S, while the pieces keep coming one of each. So the Z stacks grow faster, and rows only clear as fast as the slowest lane. After a hundred and five pieces the next Z has no room left on a Z stack. It has to go on an S stack, and there it leaves a hole two cells deep, which play inside the lanes can never fill. The paper shows that a new hole must come at least every two hundred and forty pieces, and that the board can hold only so many.

**4  The same step, in Lean**

This step is also in our own Lean library. The theorem says: deal S, Z, S, Z from the empty standard board, and every sequence of valid placements reaches a lost board. Our count is looser than the paper's, about twelve and a half million pieces against seventy thousand, and the paper calls its own bounds very loose. Two things are not in this theorem: the probability step that comes next, and the question of whether the Lean game matches the engine move for move.

**5  Sooner or later**

One losing run is not yet a theorem about the game. The second theorem is. Draw pieces at random for ever, and any fixed finite run of pieces turns up sooner or later, with probability one. The reason is short. Cut the draws into blocks as long as the run. Each block is the run with some tiny chance, and the blocks are independent, so the chance that every one of them misses shrinks to zero. The paper's run is a hundred and twenty-seven thousand two hundred pieces of S and Z in turn, enough to end the game from any board. So with probability one the losing run arrives and the game ends. Not every game: deal only O pieces and you can play for ever. But those games together have probability zero.

**6  The bag changes the question**

The game these films study does not draw its pieces that way. It deals them from a bag: each of the seven pieces once, then a fresh bag. Watch S and Z. One bag can end with them and the next can begin with them, and that is the longest they can keep coming: four pieces. After that the bag holds neither. The paper's argument needs a long run of S and Z, and a bag never deals one, so the argument does not apply. That leaves a different question: can the seven-bag game be played for ever? That is the question these films are about.

</details>
