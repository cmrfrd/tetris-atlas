import FirstLossBurial

/-!
# Closing the opening's five-bag column ledger

The second-bag choice and the corresponding third layout give four possible
cumulative column profiles. Each has explicit fourth- and fifth-bag layouts.
They balance bag four and finish bag five with fourteen deliveries per column. Every cleared row subtracts
one from every column, so the result holds for the physical column counts
for every ordering. Clearing, height and hole bounds still matter for life.
-/

namespace Tetris.FirstLossOpeningCycle

open FirstLossBurial (standard placement secondPlan thirdPhase)

abbrev Plan := Piece → Placement
private abbrev Slots := Fin 7 → Rotation × ℕ

private def slot : Piece → Fin 7
  | .O => 0 | .I => 1 | .S => 2 | .Z => 3 | .T => 4 | .L => 5 | .J => 6

private def layout (slots : Slots) (p : Piece) : Placement :=
  let a := slots (slot p)
  ⟨p,a.1,a.2⟩

/-- A continuation is selected from the already chosen second-bag plan.
Its placements depend only on the piece subsequently revealed. -/
def fourth (q : Fin 5) : Plan :=
  if q = 4 then layout ![(0,8),(0,6),(1,4),(0,0),(1,2),(0,5),(0,0)]
  else if q = 1 ∨ q = 3 then layout ![(0,8),(0,4),(1,6),(0,0),(0,2),(0,3),(0,0)]
  else layout ![(0,8),(0,4),(0,6),(0,0),(0,2),(0,3),(0,0)]

def fifth (q : Fin 5) : Plan :=
  if q = 4 then layout ![(0,8),(0,6),(1,6),(0,1),(1,4),(0,2),(1,0)]
  else if q = 2 then layout ![(0,6),(0,0),(1,3),(0,0),(1,4),(0,6),(3,8)]
  else if q = 0 then layout ![(0,8),(0,6),(1,6),(0,0),(1,4),(1,3),(0,0)]
  else layout ![(0,3),(0,5),(0,6),(0,0),(1,8),(0,3),(0,0)]

theorem fits : ∀ q p, (fourth q p).piece = p ∧ (fourth q p).Valid standard ∧
    (fifth q p).piece = p ∧ (fifth q p).Valid standard := by decide

def delivered (plan : Plan) (j : Fin 10) := (BagBurst.bag.map fun p => (plan p).colProfile j).sum

def throughFour (q : Fin 5) (j : Fin 10) :=
  delivered placement j + delivered (secondPlan q) j +
    delivered (secondPlan (thirdPhase q)) j + delivered (fourth q) j

/-- Coordinate certificates indexed by the prior plan and physical column. -/
theorem quotas : ∀ q j, 11 ≤ throughFour q j ∧ throughFour q j ≤ 12 ∧
    throughFour q j + delivered (fifth q) j = 14 := by decide

abbrev Deal := {w : List Piece // w.Perm BagBurst.bag}

def play (plan : Plan) (b : Board) (w : Deal) : Board :=
  w.val.foldl (fun board p => (plan p).applyStep standard board) b

private theorem ledger (plan : Plan) (b : Board) (w : Deal) :
    ∃ c : ℕ, ∀ j : Fin 10, (play plan b w).colCount j + c = b.colCount j + delivered plan j := by
  obtain ⟨c,h⟩ := FirstLossBurial.after_count (w.val.map plan) b
  refine ⟨c,fun j => ?_⟩
  have hj := h j
  simp only [List.map_map,Function.comp_def,List.foldl_map] at hj
  rw [(w.property.map _).sum_eq] at hj
  exact hj

def afterFour (q : Fin 5) (b : Board) (w : Fin 5 → Deal) : Board :=
  play (fourth q)
    (play (secondPlan (thirdPhase q))
      (play (secondPlan q) (play placement b (w 0)) (w 1)) (w 2)) (w 3)

def afterFive (q : Fin 5) (b : Board) (w : Fin 5 → Deal) :=
  play (fifth q) (afterFour q b w) (w 4)

/-- Physical counts at both new checkpoints, starting on any board.
The same clear deduction works across all ten columns at each checkpoint. -/
theorem cycle_ledger (q : Fin 5) (b : Board) (w : Fin 5 → Deal) :
    ∃ c₄ c₅ : ℕ, ∀ j : Fin 10,
      (afterFour q b w).colCount j + c₄ = b.colCount j + throughFour q j ∧
      (afterFive q b w).colCount j + c₅ = b.colCount j + 14 := by
  let b₁ := play placement b (w 0)
  let b₂ := play (secondPlan q) b₁ (w 1)
  let b₃ := play (secondPlan (thirdPhase q)) b₂ (w 2)
  obtain ⟨c₁,h₁⟩ := ledger placement b (w 0)
  obtain ⟨c₂,h₂⟩ := ledger (secondPlan q) b₁ (w 1)
  obtain ⟨c₃,h₃⟩ := ledger (secondPlan (thirdPhase q)) b₂ (w 2)
  obtain ⟨c₄,h₄⟩ := ledger (fourth q) b₃ (w 3)
  obtain ⟨c₅,h₅⟩ := ledger (fifth q) (afterFour q b w) (w 4)
  refine ⟨c₁+c₂+c₃+c₄,c₁+c₂+c₃+c₄+c₅,?_⟩
  intro j
  have one : b₁.colCount j + c₁ = _ := h₁ j
  have two : b₂.colCount j + c₂ = _ := h₂ j
  have three : b₃.colCount j + c₃ = _ := h₃ j
  have four : (afterFour q b w).colCount j + c₄ = _ := h₄ j
  have five : (afterFive q b w).colCount j + c₅ = _ := h₅ j
  have quota := (quotas q j).2.2
  unfold throughFour at quota ⊢
  omega

/-- All legal deals leave a spread at most one at bag four and a flat
column-count profile at bag five whenever the initial counts agree. -/
theorem balanced_checkpoints (q : Fin 5) (b : Board) (w : Fin 5 → Deal)
    (level : ∀ i j : Fin 10, b.colCount i = b.colCount j) (i j : Fin 10) :
    (afterFour q b w).colCount i ≤ (afterFour q b w).colCount j + 1 ∧
    (afterFive q b w).colCount i = (afterFive q b w).colCount j := by
  obtain ⟨_,_,h⟩ := cycle_ledger q b w
  have := h i
  have := h j
  have := (quotas q i).2.1
  have := (quotas q j).1
  have := level i j
  omega

/-- Repeating the five-bag construction preserves every difference of
column populations, even when the chosen continuation and all deals vary
between cycles. This statement concerns the physical board after clears. -/
def cycles (choose : ℕ → Fin 5) (deals : ℕ → Fin 5 → Deal) (b : Board) : ℕ → Board
  | 0 => b
  | n+1 => afterFive (choose n) (cycles choose deals b n) (deals n)

theorem cycles_ledger (choose : ℕ → Fin 5) (deals : ℕ → Fin 5 → Deal) (b : Board) (n : ℕ) :
    ∃ c, ∀ j : Fin 10, (cycles choose deals b n).colCount j + c = b.colCount j + 14*n := by
  induction n with
  | zero => exact ⟨0,fun _ => rfl⟩
  | succ n ih =>
    obtain ⟨c,h⟩ := ih
    obtain ⟨_,d,now⟩ := cycle_ledger (choose n) (cycles choose deals b n) (deals n)
    refine ⟨c+d,fun j => ?_⟩
    have a := h j
    have z := (now j).2
    change (afterFive _ _ _).colCount j + _ = _
    omega

/-- Starting from the empty board, the occupied counts agree after
every whole cycle. The heights can still differ by the buried holes. -/
theorem cycles_flat (choose : ℕ → Fin 5) (deals : ℕ → Fin 5 → Deal) (n : ℕ) (i j : Fin 10) :
    (cycles choose deals Board.empty n).colCount i = (cycles choose deals Board.empty n).colCount j := by
  obtain ⟨_,h⟩ := cycles_ledger choose deals Board.empty n
  have hi := h i
  have hj := h j
  have zero (k : Fin 10) : Board.empty.colCount k = 0 := rfl
  rw [zero] at hi hj
  omega

def canonicalDeal : Deal := ⟨BagBurst.bag,.refl _⟩

private def canonicalChoice : Fin 5 :=
  FirstLossBurial.selectPlan (play placement Board.empty canonicalDeal) .O

/-- Board after a prefix of the fifth bag under the selected opening continuation. -/
def lastPrefix (n : ℕ) : Board :=
  (BagBurst.bag.take n).foldl (fun b p => (fifth canonicalChoice p).applyStep standard b)
    (afterFour canonicalChoice Board.empty (fun _ => canonicalDeal))

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
private theorem canonical_choice : canonicalChoice = 3 := by decide

private def schedule (n : ℕ) : Plan :=
  if n < 7 then placement else if n < 14 then secondPlan 3 else
    if n < 21 then secondPlan (thirdPhase 3) else if n < 28 then fourth 3 else fifth 3

private def orderAt : ℕ → Piece
  | 0 => .O | 1 => .I | 2 => .S | 3 => .Z | 4 => .T | 5 => .L | _ => .J

def canonicalPiece (n : ℕ) : Piece := orderAt (n%7)

theorem canonical_legal : LegalSequence canonicalPiece := BagCadence.periodic_stream_legal _ (by decide)

/-- A proposed landing offset for each of the 33 witnessed draws.
The induction below checks both the offset and the absence of a clear. -/
private def offsets : Array ℕ := #[
  0,2,3,0,2,0,1, 3,6,7,3,5,4,5, 7,9,10,9,11,8,9,
  14,12,13,13,13,15,15, 16,17,18,16,19]

def replay : ℕ → Board
  | 0 => Board.empty
  | n+1 => replay n ∪ (schedule n (canonicalPiece n)).cellsAt (offsets[n]?.getD 0)

/-- The real post-clear boards for this chosen layout schedule and piece order. -/
def actual : ℕ → Board
  | 0 => Board.empty
  | n+1 => (schedule n (canonicalPiece n)).applyStep standard (actual n)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
private theorem landings : ∀ i : Fin 33,
    (schedule i (canonicalPiece i)).dropOffset (replay i) = offsets[i.val]?.getD 0 ∧
    Board.fullRows standard (replay (i.val+1)) = ∅ := by decide

theorem replay_exact (n : ℕ) (hn : n ≤ 33) : actual n = replay n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨off,empty⟩ := landings ⟨n,by omega⟩
    have place : (schedule n (canonicalPiece n)).place (replay n) = replay (n+1) := by
      change replay n ∪ (schedule n (canonicalPiece n)).cellsAt _ = _
      rw [off]
      rfl
    rw [actual,ih (by omega),Placement.applyStep_eq_clearLines_place,place,
      Board.clearLines_eq_self_of_no_fullRows standard empty]

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- Repeating O,I,S,Z,T,L,J makes the selected plan lose on draw 33.
Every earlier post-clear board on that same deal is live. -/
theorem canonical_loss : (lastPrefix 5).isLost standard ∧ ∀ n < 33, ¬ (actual n).isLost standard := by
  constructor
  · unfold lastPrefix
    rw [canonical_choice]
    change (actual 33).isLost standard
    rw [replay_exact 33 le_rfl]
    decide
  · intro n hn
    rw [replay_exact n hn.le]
    exact (by decide : ∀ j : Fin 33, ¬ (replay j).isLost standard) ⟨n,hn⟩

theorem canonical_loss_at_33 : (actual 33).isLost standard := by
  have h := canonical_loss.1
  unfold lastPrefix at h
  rw [canonical_choice] at h
  exact h

end Tetris.FirstLossOpeningCycle
