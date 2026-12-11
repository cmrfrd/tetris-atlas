import Proofs.Invariants.ColumnCount
import Proofs.Safety.AdversarialRate

/-!
# Online realization of one bag's column quotas

A quota specifies only the number of cells to deposit in each physical column.
A fitting placement supplies a board-independent footprint. Thus one
decomposition into the remaining pieces' footprints realizes a quota under
every ordering of this bag. A player may change this decomposition after
each reveal, for example to select a less holey landing. The proof concerns
deposits. Survival additionally depends on the actual board.
-/

namespace Tetris.FirstLossQuota

abbrev standard := GameConfig.standard
abbrev Load := Fin 10 → ℕ

def footprint (a : Placement) : Load := fun j => a.colProfile j

/-- One independently legal placement for each remaining piece with the
specified aggregate. A decomposition carries no hidden draw order. -/
def Realizable (bag : Bag) (quota : Load) : Prop :=
  ∃ plan : Piece → Placement,
    (∀ p ∈ bag, (plan p).piece = p ∧ (plan p).Valid standard) ∧
    ∀ j, (∑ p ∈ bag, footprint (plan p) j) = quota j

theorem empty_iff (q : Load) : Realizable ∅ q ↔ q = 0 := by
  constructor
  · rintro ⟨plan,_,total⟩
    ext j
    simpa using (total j).symm
  · rintro rfl
    exact ⟨fun p => ⟨p,0,0⟩,by simp,by simp⟩

/-- For any reveal, an admissible first footprint and a residual decomposition
are necessary and sufficient. The exact additive equation excludes unsigned
subtraction underflow. In particular one can replan after observing the piece. -/
theorem draw_iff (bag : Bag) (q : Load) (p : Piece) (draw : p ∈ bag) :
    Realizable bag q ↔ ∃ a ∈ Placement.allValidFor standard p, ∃ r : Load,
      Realizable (bag.erase p) r ∧ ∀ j, footprint a j + r j = q j := by
  constructor
  · rintro ⟨plan,legal,total⟩
    refine ⟨plan p,(Placement.mem_allValidFor _ _ _).2 (legal p draw),
      fun j => ∑ v ∈ bag.erase p, footprint (plan v) j, ⟨plan,?_,fun _ => rfl⟩,?_⟩
    · intro v hv
      exact legal v (Finset.mem_of_mem_erase hv)
    · intro j
      rw [add_comm, Finset.sum_erase_add _ _ draw, total]
  · rintro ⟨a,ha,r,⟨plan,legal,total⟩,step⟩
    let next (v : Piece) := if v = p then a else plan v
    refine ⟨next,?_,?_⟩
    · intro v hv
      by_cases same : v = p
      · subst v
        simpa [next] using (Placement.mem_allValidFor _ _ _).1 ha
      · simpa [next,same] using legal v (Finset.mem_erase.mpr ⟨same,hv⟩)
    · intro j
      have keep : (∑ v ∈ bag.erase p, footprint (next v) j) = r j := by
        rw [← total]
        exact Finset.sum_congr rfl fun v hv => by simp [next,(Finset.mem_erase.mp hv).1]
      rw [← Finset.sum_erase_add _ _ draw,keep]
      simpa [next, add_comm] using step j

/-- Every suffix of a valid quota has the exact remaining mass. -/
theorem mass {bag : Bag} {q : Load} (h : Realizable bag q) : ∑ j, q j = 4*bag.card := by
  obtain ⟨plan,legal,total⟩ := h
  simp_rw [← total]
  rw [Finset.sum_comm]
  calc
    _ = ∑ _p ∈ bag, 4 := by
      apply Finset.sum_congr rfl
      intro p hp
      unfold footprint
      rw [Fin.sum_univ_eq_sum_range]
      exact Placement.sum_colProfile (legal p hp).2
    _ = _ := by simp [Nat.mul_comm]

/-- Projected occupied counts when all remaining pieces have played,
up to the common deduction for future line clears. -/
def completion (b : Board) (q : Load) : Load := fun j => b.colCount j + q j

/-- Every raw hard drop that consumes the stated footprint preserves the
difference between every pair of projected final counts. This uses the
actual engine line clear, including multi-line clears. -/
theorem completion_step (b : Board) (q r : Load) (a : Placement)
    (consumes : ∀ j, footprint a j + r j = q j) (i j : Fin 10) :
    completion (a.applyStep standard b) r i + completion b q j =
      completion (a.applyStep standard b) r j + completion b q i := by
  have left := applyStep_colCount standard b a i.isLt
  have right := applyStep_colCount standard b a j.isLt
  have hi := consumes i
  have hj := consumes j
  unfold footprint at hi hj
  unfold completion
  omega

/-- In particular a range of one at the projected boundary is invariant
on the real board, including when the current move clears rows. At an
empty remaining bag the projection is the observed column population. -/
theorem completion_balance_iff (b : Board) (q r : Load) (a : Placement)
    (consumes : ∀ j, footprint a j + r j = q j) :
    (∀ i j, completion (a.applyStep standard b) r i ≤ completion (a.applyStep standard b) r j + 1) ↔
      ∀ i j, completion b q i ≤ completion b q j + 1 := by
  constructor <;> intro h i j <;> have := completion_step b q r a consumes i j <;> have := h i j <;> omega

/-- Observable formulation for a bag under way. Existence here quantifies
over mathematical witnesses. A player need only see the board, remaining
pieces and current reveal to choose a response. -/
def CanBalance (b : Board) (bag : Bag) : Prop :=
  ∃ q, Realizable bag q ∧ ∀ i j, completion b q i ≤ completion b q j + 1

theorem finished (b : Board) : CanBalance b ∅ ↔ ∀ i j : Fin 10, b.colCount i ≤ b.colCount j + 1 := by
  constructor
  · rintro ⟨q,hq,balance⟩
    simpa [(empty_iff q).mp hq,completion] using balance
  · intro balance
    exact ⟨0,(empty_iff 0).mpr rfl,by simpa [completion] using balance⟩

/-- Exact one-reveal predecessor for closing the bag with balanced physical
columns. An achievable projection gives a reply for *any* legal reveal.
Even a reply for one specified reveal suffices in the reverse direction:
its footprint can be assigned to that piece before the bag starts. -/
theorem canBalance_draw_iff (b : Board) (bag : Bag) (p : Piece) (draw : p ∈ bag) :
    CanBalance b bag ↔ ∃ a ∈ Placement.allValidFor standard p,
      CanBalance (a.applyStep standard b) (bag.erase p) := by
  constructor
  · rintro ⟨q,hq,bal⟩
    obtain ⟨a,ha,r,rest,used⟩ := (draw_iff bag q p draw).mp hq
    exact ⟨a,ha,r,rest,(completion_balance_iff b q r a used).mpr bal⟩
  · rintro ⟨a,ha,r,rest,bal⟩
    let q : Load := fun j => footprint a j + r j
    refine ⟨q,(draw_iff bag q p draw).mpr ⟨a,ha,r,rest,fun _ => rfl⟩,?_⟩
    exact (completion_balance_iff b q r a (fun _ => rfl)).mp bal

/-- The finite-horizon online game for the remaining pieces. An exhausted
bag stops at its boundary, before the next refill. -/
def WinsAt : ℕ → Board → Bag → Prop
  | 0, b, _ => ∀ i j : Fin 10, b.colCount i ≤ b.colCount j + 1
  | n+1, b, bag => ∀ p ∈ bag, ∃ a ∈ Placement.allValidFor standard p,
      WinsAt n (a.applyStep standard b) (bag.erase p)

/-- The exact seven-bag minimax collapses to one additive feasibility problem
for the boundary column-count objective. Holds with any subset still to draw.
This projected game imposes no intermediate top-out or hole guard. -/
theorem quota_iff_online (b : Board) (bag : Bag) : CanBalance b bag ↔ WinsAt bag.card b bag := by
  generalize size : bag.card = n
  induction n generalizing b bag with
  | zero =>
    have := Finset.card_eq_zero.mp size
    subst bag
    exact finished b
  | succ n ih =>
    have rest (p : Piece) (hp : p ∈ bag) : (bag.erase p).card = n := by
      rw [Finset.card_erase_of_mem hp,size]
      omega
    constructor
    · intro can p hp
      obtain ⟨a,ha,tail⟩ := (canBalance_draw_iff b bag p hp).mp can
      exact ⟨a,ha,(ih _ _ (rest p hp)).mp tail⟩
    · intro online
      obtain ⟨p,hp⟩ := Finset.card_pos.mp (show 0 < bag.card by omega)
      obtain ⟨a,ha,tail⟩ := online p hp
      exact (canBalance_draw_iff b bag p hp).mpr ⟨a,ha,(ih _ _ (rest p hp)).mpr tail⟩

/-- The same finite game with an additional geometric guard at every draw.
Rejecting a candidate by its real afterboard preserves the game's safety
condition. The final board must also meet the column-count target. -/
def Guarded (ok : Board → Prop) : ℕ → Board → Bag → Prop
  | 0, b, _ => ok b ∧ ∀ i j : Fin 10, b.colCount i ≤ b.colCount j + 1
  | n+1, b, bag => ok b ∧ ∀ p ∈ bag, ∃ a ∈ Placement.allValidFor standard p,
      Guarded ok n (a.applyStep standard b) (bag.erase p)

private theorem forget_guard {ok : Board → Prop} (n : ℕ) (b : Board) (bag : Bag) :
    Guarded ok n b bag → WinsAt n b bag := by
  induction n generalizing b bag with
  | zero => exact fun h => h.2
  | succ n ih =>
    intro h p hp
    obtain ⟨a,ha,rest⟩ := h.2 p hp
    exact ⟨a,ha,ih _ _ rest⟩

/-- Impose the additive feasibility test at every node before asking about
the next reveal. Both the guard and all legal draws are retained. -/
def Filtered (ok : Board → Prop) : ℕ → Board → Bag → Prop
  | 0, b, bag => ok b ∧ CanBalance b bag
  | n+1, b, bag => ok b ∧ CanBalance b bag ∧ ∀ p ∈ bag, ∃ a ∈ Placement.allValidFor standard p,
      Filtered ok n (a.applyStep standard b) (bag.erase p)

/-- The quota check is an exact rejection rule even with arbitrary geometric
guards. For example choose the real line-clear top-out test, a hole budget,
or their conjunction. This theorem proves both directions on every board. -/
theorem filtered_iff_guarded (ok : Board → Prop) (b : Board) (bag : Bag) :
    Filtered ok bag.card b bag ↔ Guarded ok bag.card b bag := by
  generalize size : bag.card = n
  induction n generalizing b bag with
  | zero =>
    have := Finset.card_eq_zero.mp size
    subst bag
    exact and_congr_right fun _ => finished b
  | succ n ih =>
    have rest (p : Piece) (hp : p ∈ bag) : (bag.erase p).card = n := by
      rw [Finset.card_erase_of_mem hp,size]
      omega
    constructor
    · rintro ⟨safe,_,moves⟩
      refine ⟨safe,?_⟩
      intro p hp
      obtain ⟨a,ha,tail⟩ := moves p hp
      exact ⟨a,ha,(ih _ _ (rest p hp)).mp tail⟩
    · intro guarded
      refine ⟨guarded.1,(quota_iff_online b bag).mpr ?_,?_⟩
      · rw [size]
        exact forget_guard _ _ _ guarded
      · intro p hp
        obtain ⟨a,ha,tail⟩ := guarded.2 p hp
        exact ⟨a,ha,(ih _ _ (rest p hp)).mpr tail⟩

/-! ## A full bag can give its two smaller deposits to any chosen columns -/

-- Row j*(j-1)/2+i witnesses the unordered pair i<j. Within each row
-- the pieces are O, I, S, Z, T, L, J. Each entry is (rotation, column).
private def pairPlans : List (Fin 7 → Rotation × ℕ) := [
  ![(0,8), (0,3), (0,5), (0,1), (0,3), (2,7), (0,0)],
  ![(0,0), (0,1), (0,2), (1,7), (3,6), (3,4), (3,8)],
  ![(0,3), (0,4), (0,7), (1,5), (0,1), (0,7), (1,0)],
  ![(0,8), (0,6), (0,4), (1,3), (0,0), (0,5), (2,0)],
  ![(0,3), (0,4), (1,5), (1,8), (3,0), (2,7), (3,1)],
  ![(0,8), (0,0), (0,4), (1,0), (0,5), (2,7), (2,2)],
  ![(0,0), (0,6), (1,8), (1,6), (1,1), (0,3), (0,3)],
  ![(0,2), (0,1), (0,7), (0,4), (0,5), (1,0), (2,7)],
  ![(0,0), (0,0), (0,2), (0,7), (1,4), (0,7), (1,6)],
  ![(0,0), (0,0), (0,5), (0,4), (0,7), (2,2), (2,7)],
  ![(0,0), (0,4), (0,2), (0,1), (0,7), (0,4), (2,7)],
  ![(0,7), (0,3), (0,1), (0,5), (1,8), (1,0), (2,2)],
  ![(0,6), (0,6), (1,0), (1,8), (0,3), (0,0), (0,3)],
  ![(0,1), (0,2), (0,3), (0,7), (3,0), (1,6), (2,7)],
  ![(0,4), (0,0), (1,0), (1,2), (0,7), (1,6), (2,7)],
  ![(0,1), (0,4), (1,7), (0,4), (3,3), (2,0), (3,8)],
  ![(0,8), (0,6), (1,4), (0,1), (0,2), (0,5), (1,0)],
  ![(0,1), (0,3), (1,3), (1,8), (3,0), (2,7), (0,5)],
  ![(0,0), (0,4), (0,7), (0,2), (0,4), (0,7), (2,0)],
  ![(0,8), (0,6), (0,0), (1,4), (1,2), (2,0), (2,5)],
  ![(0,8), (0,1), (0,3), (0,5), (0,1), (2,7), (1,0)],
  ![(0,3), (0,6), (1,0), (1,8), (0,5), (3,1), (2,3)],
  ![(0,2), (0,1), (0,5), (1,4), (3,0), (0,6), (3,8)],
  ![(0,8), (0,0), (0,2), (1,0), (0,4), (0,4), (0,7)],
  ![(0,1), (0,2), (0,3), (0,5), (1,8), (1,0), (2,6)],
  ![(0,4), (0,6), (1,8), (0,5), (0,0), (2,0), (3,2)],
  ![(0,0), (0,0), (0,5), (0,3), (1,8), (2,2), (2,6)],
  ![(0,1), (0,6), (0,2), (1,8), (0,3), (2,5), (1,0)],
  ![(0,0), (0,2), (0,1), (0,3), (1,5), (2,7), (2,7)],
  ![(0,4), (0,6), (0,5), (0,1), (0,2), (0,7), (1,0)],
  ![(0,5), (0,3), (1,3), (1,1), (3,0), (2,7), (2,7)],
  ![(0,4), (0,6), (1,0), (0,2), (0,5), (0,0), (2,7)],
  ![(0,4), (0,6), (1,2), (0,5), (3,0), (0,7), (0,1)],
  ![(0,0), (0,0), (0,6), (1,2), (0,5), (1,4), (3,8)],
  ![(0,2), (0,4), (1,4), (0,6), (1,8), (2,1), (1,0)],
  ![(0,0), (0,3), (0,6), (0,2), (0,4), (0,0), (3,8)],
  ![(0,8), (0,0), (1,4), (0,2), (0,0), (2,6), (2,5)],
  ![(0,7), (0,1), (1,4), (1,2), (3,0), (3,5), (2,7)],
  ![(0,5), (0,3), (1,3), (0,7), (0,0), (2,0), (0,7)],
  ![(0,7), (0,1), (1,4), (0,1), (1,5), (1,0), (2,7)],
  ![(0,8), (0,3), (0,6), (1,1), (0,2), (1,0), (0,5)],
  ![(0,1), (0,6), (0,5), (0,7), (1,2), (1,4), (1,0)],
  ![(0,5), (0,0), (1,2), (1,0), (0,7), (1,4), (0,7)],
  ![(0,1), (0,4), (1,8), (0,2), (3,0), (0,3), (0,6)],
  ![(0,8), (0,0), (0,3), (1,0), (0,5), (2,2), (2,5)]]

private def slot : Piece → Fin 7
  | .O => 0 | .I => 1 | .S => 2 | .Z => 3 | .T => 4 | .L => 5 | .J => 6

private def pairPlan (i j : Fin 10) (p : Piece) : Placement :=
  let row := pairPlans.getD (j.val*(j.val-1)/2+i.val) (fun _ => (0,0))
  let move := row (slot p)
  ⟨p,move.1,move.2⟩

def pairQuota (i j : Fin 10) : Load := fun k => if k = i ∨ k = j then 2 else 3

private theorem pairPlan_sound : ∀ i j : Fin 10, i < j →
    (∀ p, (pairPlan i j p).Valid standard) ∧
    ∀ k, (∑ p ∈ Bag.full, footprint (pairPlan i j p) k) = pairQuota i j k := by
  decide

/-- All 45 pairs of physical columns admit a legal seven-piece allocation.
Each selected column receives two cells and all other columns receive three.
The table is checked against the standard piece sprites and placement bounds. -/
theorem pair_realizable (i j : Fin 10) (distinct : i ≠ j) : Realizable Bag.full (pairQuota i j) := by
  have sorted (u v : Fin 10) (lt : u < v) : Realizable Bag.full (pairQuota u v) := by
    obtain ⟨fits,load⟩ := pairPlan_sound u v lt
    exact ⟨pairPlan u v,fun p _ => ⟨rfl,fits p⟩,load⟩
  rcases lt_or_gt_of_ne distinct with h | h
  · exact sorted i j h
  · have swap : pairQuota i j = pairQuota j i := by
      funext k
      by_cases hi : k = i <;> by_cases hj : k = j <;> simp [pairQuota,hi,hj]
    rw [swap]
    exact sorted j i h

/-- From every balanced board, a full bag admits balanced completion,
whatever the order. Give the two smaller deposits to two currently
most-filled columns, with any tie breaking. No board enumeration or
assumption on heights, holes, existing clears or bag phase is involved. -/
theorem balanced_full_bag (b : Board)
    (balanced : ∀ i j : Fin 10, b.colCount i ≤ b.colCount j + 1) : CanBalance b Bag.full := by
  classical
  let f : Fin 10 → ℕ := fun i => b.colCount i
  obtain ⟨i,_,first⟩ := Finset.exists_max_image Finset.univ f Finset.univ_nonempty
  let rest := (Finset.univ : Finset (Fin 10)).erase i
  have nonempty : rest.Nonempty := Finset.card_pos.mp (by simp [rest])
  obtain ⟨j,hj,second⟩ := Finset.exists_max_image rest f nonempty
  have diff := (Finset.mem_erase.mp hj).1
  refine ⟨pairQuota i j,pair_realizable i j diff.symm,?_⟩
  intro x y
  have old := balanced x y
  have top : b.colCount x ≤ b.colCount i := first x (Finset.mem_univ _)
  have runnerUp (h : x ≠ i) : b.colCount x ≤ b.colCount j :=
    second x (Finset.mem_erase.mpr ⟨h,Finset.mem_univ _⟩)
  simp only [completion,pairQuota]
  split_ifs with highX highY highY
  · omega
  · omega
  · rcases highY with rfl | rfl
    · omega
    · have := runnerUp (fun h => highX (Or.inl h))
      omega
  · omega

theorem initial : CanBalance GameState.init.board Bag.full := by
  apply balanced_full_bag
  intro i j
  simp [GameState.init_board,Board.empty,Board.colCount]

/-- A reply must retain feasibility after consuming the piece. Testing the
remainder before refilling forces the last placement to balance its board. -/
def Replies (g : GameState) (p : Piece) (a : Placement) : Prop :=
  a ∈ Placement.allValidFor standard p ∧
    CanBalance (a.applyStep standard g.board) (g.bag.erase p)

/-- Any deterministic tie break among these replies preserves the boundary
target. Later refinements may use the actual hole geometry to break ties. -/
noncomputable def policy : Solver standard := fun g p => by
  classical
  exact if present : ∃ a, Replies g p a then present.choose
    else (Placement.standard_allValidFor_nonempty p).choose

theorem policy_valid : ValidSolver standard policy := by
  intro g p _
  apply (Placement.mem_allValidFor _ _ _).mp
  classical
  unfold policy
  split_ifs with present
  · exact present.choose_spec.1
  · exact (Placement.standard_allValidFor_nonempty p).choose_spec

theorem policy_replies (g : GameState) (p : Piece) (draw : p ∈ g.bag) (ready : CanBalance g.board g.bag) :
    Replies g p (policy g p) := by
  have existsMove : ∃ a, Replies g p a := (canBalance_draw_iff g.board g.bag p draw).mp ready
  classical
  rw [policy,dif_pos existsMove]
  exact existsMove.choose_spec

noncomputable abbrev trace (s : ℕ → Piece) (n : ℕ) := adversarialTrace standard policy s GameState.init n

private theorem trace_draw (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ) : s n ∈ (trace s n).bag := by
  rw [trace, adversarialTrace_bag]
  exact hs n

private theorem next_tail (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ)
    (ready : CanBalance (trace s n).board (trace s n).bag) :
    CanBalance (trace s (n+1)).board ((trace s n).bag.erase (s n)) := by
  have spec := policy_replies (trace s n) (s n) (trace_draw s hs n) ready
  have piece := ((Placement.mem_allValidFor _ _ _).mp spec.1).1
  change CanBalance (adversarialStep standard (trace s n) (s n) (policy (trace s n) (s n))).board _
  rw [adversarialStep_board, Placement.eta_of_piece_eq piece]
  exact spec.2

theorem trace_ready (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ) :
    CanBalance (trace s n).board (trace s n).bag := by
  induction n with
  | zero => exact initial
  | succ n ih =>
    have tail := next_tail s hs n ih
    change CanBalance (trace s (n+1)).board ((trace s n).bag.draw (s n))
    unfold Bag.draw
    split_ifs with last
    · rw [last] at tail
      exact balanced_full_bag _ ((finished _).mp tail)
    · exact tail

private theorem finish_last (b : Board) (bag : Bag) (p : Piece) (draw : p ∈ bag)
    (only : bag.card = 1) (tail : CanBalance b (bag.erase p)) :
    ∀ i j : Fin 10, b.colCount i ≤ b.colCount j + 1 := by
  have last : bag.erase p = ∅ := Finset.card_eq_zero.mp (by rw [Finset.card_erase_of_mem draw,only])
  rw [last] at tail
  exact (finished _).mp tail

private theorem singleton_boundary (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ)
    (card : (trace s n).bag.card = 1) (i j : Fin 10) :
    (trace s (n+1)).board.colCount i ≤ (trace s (n+1)).board.colCount j + 1 :=
  finish_last (trace s (n+1)).board (trace s n).bag (s n) (trace_draw s hs n)
    card (next_tail s hs n (trace_ready s hs n)) i j

/-- One stationary solver using just the visible state balances every bag
boundary on every legal stream of the total standard-game trace. -/
theorem every_boundary (s : ℕ → Piece) (hs : LegalSequence s) (k : ℕ) (i j : Fin 10) :
    (trace s (7*k)).board.colCount i ≤ (trace s (7*k)).board.colCount j + 1 := by
  cases k with
  | zero =>
    change (∅ : Board).colCount i ≤ (∅ : Board).colCount j + 1
    simp [Board.colCount]
  | succ k =>
    let n := 7*k+6
    have card : (trace s n).bag.card = 1 :=
      ((congrArg Finset.card (adversarialTrace_bag standard policy s n)).trans (BagCadence.bagAt_card hs n)).trans
        (show 7 - n%7 = 1 by dsimp [n]; omega)
    have bound := singleton_boundary s hs n card i j
    have time : n+1 = 7*(k+1) := by dsimp [n]; omega
    exact Eq.mp (congrArg (fun t => (trace s t).board.colCount i ≤ (trace s t).board.colCount j + 1) time) bound

end Tetris.FirstLossQuota
