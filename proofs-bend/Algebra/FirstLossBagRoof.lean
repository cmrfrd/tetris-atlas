import FirstLossEnvelopeDrift

/-!
# Exact worst-case column heights from subsets of one bag

Fix the placement for each visible piece before a bag. For each subset
of pieces already played, keep the maximum height of each column over
all its orders. Hard drops commute with the pointwise maximum of any
nonempty finite family of skylines. The subset recurrence therefore
preserves the exact worst height of each column in the no-clear envelope.
A different order may attain the maximum in each column.
-/

namespace Tetris.FirstLossBagRoof

open FirstLossBurial (Skyline offset roof Envelope)
open Finset

private theorem roof_mono {h k : Skyline} (le : ∀ i, h i ≤ k i) (a : Placement) (j : ℕ) :
    roof h a j ≤ roof k a j := by
  have off : offset h a ≤ offset k a := by
    apply Finset.sup_le
    intro x hx
    exact (Nat.sub_le_sub_right (le _) _).trans (le_sup (f := fun c : Coord => k (a.col+c.1)-c.2) hx)
  apply max_le_max (le j)
  apply Finset.sup_le
  intro x hx
  exact (Nat.add_le_add_right (Nat.add_le_add_right off x.2) 1).trans
    (le_sup (f := fun c : Coord => offset k a+c.2+1) hx)

/-- Pushing a hard drop through a finite maximum loses no information
about the individual column maxima, even at floor height zero. -/
theorem roof_sup {ι : Type*} (keys : Finset ι) (present : keys.Nonempty)
    (H : ι → Skyline) (a : Placement) (j : ℕ) :
    roof (fun i => keys.sup fun k => H k i) a j = keys.sup (fun k => roof (H k) a j) := by
  let top (i : ℕ) := keys.sup fun k => H k i
  have lower (k : ι) (hk : k ∈ keys) (i : ℕ) : H k i ≤ top i := le_sup (f := fun k => H k i) hk
  apply le_antisymm
  · apply max_le
    · obtain ⟨k,hk,attain⟩ := exists_mem_eq_sup keys present (fun k => H k j)
      change (keys.sup fun k => H k j) ≤ _
      rw [attain]
      exact (le_max_left _ _).trans (le_sup (f := fun k => roof (H k) a j) hk)
    · apply Finset.sup_le
      intro cell hc
      obtain ⟨x,hx,peak⟩ := exists_mem_eq_sup a.shapeUp a.shapeUp_nonempty
        (fun c : Coord => top (a.col+c.1)-c.2)
      obtain ⟨k,hk,atX⟩ := exists_mem_eq_sup keys present (fun k => H k (a.col+x.1))
      change offset top a = _ at peak
      change top (a.col+x.1) = _ at atX
      rw [atX] at peak
      have other : offset top a ≤ offset (H k) a := peak.le.trans
        (le_sup (f := fun c : Coord => H k (a.col+c.1)-c.2) hx)
      have hi := (le_sup (f := fun c : Coord => offset (H k) a+c.2+1) hc).trans (le_max_right (H k j) _)
      change offset (H k) a + cell.2 + 1 ≤ roof (H k) a j at hi
      have endAt := le_sup (f := fun k => roof (H k) a j) hk
      change offset top a + cell.2 + 1 ≤ _
      exact (Nat.add_le_add_right (Nat.add_le_add_right other _) _).trans (hi.trans endAt)
  · exact Finset.sup_le fun k hk => roof_mono (lower k hk) a j

/-- Sets identify which distinct pieces have appeared. Words are stored
newest first, so a permitted last reveal is one list constructor. -/
inductive Order : Finset Piece → List Piece → Prop
  | empty : Order ∅ []
  | put {S : Finset Piece} {word : List Piece} {p : Piece} :
      p ∈ S → Order (S.erase p) word → Order S (p :: word)

/-- The inductive order covers exactly all permutations of S. -/
theorem order_iff {S : Finset Piece} {w : List Piece} :
    Order S w ↔ w.Nodup ∧ w.toFinset = S := by
  constructor
  · intro valid
    induction valid with
    | empty => simp
    | @put S w p hp _ ih =>
      obtain ⟨nd,eq⟩ := ih
      have absent : p ∉ w := by
        intro mem
        have : p ∈ w.toFinset := List.mem_toFinset.mpr mem
        simp [eq] at this
      exact ⟨List.nodup_cons.mpr ⟨absent,nd⟩,by simp [eq,insert_erase hp]⟩
  · rintro ⟨nd,rfl⟩
    induction w with
    | nil => exact .empty
    | cons p w ih =>
      obtain ⟨absent,tail⟩ := List.nodup_cons.mp nd
      apply Order.put (by simp)
      simpa [absent] using ih tail

def run (action : Piece → Placement) (h : Skyline) : List Piece → Skyline
  | [] => h
  | p :: word => roof (run action h word) (action p)

/-- Exactly one row per subset. The row for S needs only its one-piece
predecessors. A seven-piece bag has 128 rows and 448 predecessor edges. -/
def worst (action : Piece → Placement) (h : Skyline) (S : Finset Piece) : Skyline :=
  if S = ∅ then h else fun j =>
    S.attach.sup fun p => roof (worst action h (S.erase p.val)) (action p.val) j
termination_by S.card
decreasing_by exact card_erase_lt_of_mem p.property

private theorem worst_empty (action : Piece → Placement) (h : Skyline) :
    worst action h ∅ = h := by rw [worst,if_pos rfl]

theorem run_le_worst {S : Finset Piece} {w : List Piece} (order : Order S w)
    (action : Piece → Placement) (h : Skyline) (j : ℕ) : run action h w j ≤ worst action h S j := by
  induction order generalizing j with
  | empty => rw [worst_empty]; rfl
  | @put S w p hp _ ih =>
    have ne : S ≠ ∅ := nonempty_iff_ne_empty.mp ⟨p,hp⟩
    rw [worst,if_neg ne]
    exact (roof_mono ih _ j).trans (le_sup (b := ⟨p,hp⟩) (f := fun z : ↥S =>
      roof (worst action h (S.erase z.val)) (action z.val) j) (mem_attach _ _))

/-- Every coordinate of the subset recurrence is attained by some legal
order. A proof of all ten bounds simultaneously can use one vector per
subset, without storing a board for every prefix. -/
theorem worst_attained (action : Piece → Placement) (h : Skyline) (S : Finset Piece) (j : ℕ) :
    ∃ w, Order S w ∧ run action h w j = worst action h S j := by
  classical
  by_cases empty : S = ∅
  · subst S
    exact ⟨[],.empty,(congrFun (worst_empty action h) j).symm⟩
  · obtain ⟨p,hp⟩ := nonempty_iff_ne_empty.mpr empty
    let val (q : ↥S) := roof (worst action h (S.erase q.val)) (action q.val) j
    obtain ⟨q,_,attains⟩ := exists_mem_eq_sup S.attach ⟨⟨p,hp⟩,mem_attach _ _⟩ val
    let a := action q.val
    let rest := S.erase q.val
    -- Only columns below this piece and the output column can affect the drop.
    let cols := insert j (a.shapeUp.image fun c => a.col+c.1)
    have pick (i : ℕ) := worst_attained action h rest i
    choose words valid realizes using pick
    let projected i := cols.sup fun c => run action h (words c) i
    have leTop (i : ℕ) : projected i ≤ worst action h rest i :=
      Finset.sup_le (fun c _ => run_le_worst (valid c) _ _ _)
    have onCols (i : ℕ) (hc : i ∈ cols) : projected i = worst action h rest i :=
      le_antisymm (leTop i) ((realizes i).symm.le.trans (le_sup (f := fun c => run action h (words c) i) hc))
    have out : projected j = worst action h rest j := onCols j (mem_insert_self ..)
    have off : offset projected a = offset (worst action h rest) a := by
      apply sup_congr rfl
      intro x hx
      rw [onCols _ (mem_insert_of_mem (mem_image_of_mem _ hx))]
    have eq : roof projected a j = val q := by
      change max (projected j) _ = max (worst action h rest j) _
      rw [out,off]
    have nonempty : cols.Nonempty := ⟨j,mem_insert_self ..⟩
    have split := roof_sup cols nonempty (fun i => run action h (words i)) a j
    obtain ⟨i,_,hit⟩ := exists_mem_eq_sup cols nonempty (fun c => roof (run action h (words c)) a j)
    refine ⟨q.val :: words i,.put q.property (valid i),?_⟩
    rw [worst,if_neg empty]
    exact (hit.symm.trans split.symm).trans (eq.trans attains.symm)
termination_by S.card
decreasing_by exact card_erase_lt_of_mem q.property

/-- Checking the whole final vector is equivalent to checking all ten
column heights on every order, even when their maxima are attained on
different orders. -/
theorem all_orders_height_iff (action : Piece → Placement) (h : Skyline) (S : Finset Piece)
    (cap : ℕ) : (∀ w, Order S w → ∀ j : Fin 10, run action h w j ≤ cap) ↔
      ∀ j : Fin 10, worst action h S j ≤ cap := by
  constructor
  · intro all j
    obtain ⟨w,ord,eq⟩ := worst_attained action h S j
    exact eq ▸ all w ord j
  · intro bound w ord j
    exact (run_le_worst ord action h j).trans (bound j)

/-- In a fixed placement plan the intake of each column depends only on
which pieces have been drawn. -/
def intake (action : Piece → Placement) (S : Finset Piece) (j : ℕ) :=
  ∑ p ∈ S, (action p).colProfile j

theorem played_envelope {S : Finset Piece} {w : List Piece} (ord : Order S w)
    (action : Piece → Placement) (start : Envelope) (j : ℕ) :
    let e := (w.reverse.map action).foldl Envelope.step start
    e.height j = run action start.height w j ∧
      e.delivered j = start.delivered j + intake action S j := by
  induction ord generalizing j with
  | empty => simp [run,intake]
  | @put S w p hp _ ih =>
    have heights := funext fun i => (ih i).1
    have count := (ih j).2
    simp only [List.reverse_cons,List.map_append,List.map_singleton,List.foldl_append,List.foldl_cons,List.foldl_nil]
    constructor
    · change roof _ _ j = roof _ _ j
      rw [heights]
    · have sum := sum_erase_add S (fun q => (action q).colProfile j) hp
      change _ + (action p).colProfile j = _
      rw [count]
      rw [Nat.add_assoc]
      exact congrArg (start.delivered j + ·) sum

/-- Exact bound for a single column's envelope gaps under every order.
The vector of per-column maxima gives a sufficient joint bound; its
coordinates can be witnessed by different orders. -/
theorem worst_gap_iff (action : Piece → Placement) (start : Envelope) (S : Finset Piece) (j limit : ℕ) :
    (∀ w, Order S w → ((w.reverse.map action).foldl Envelope.step start).gaps j ≤ limit) ↔
      worst action start.height S j - (start.delivered j + intake action S j) ≤ limit := by
  constructor
  · intro all
    obtain ⟨w,ord,eq⟩ := worst_attained action start.height S j
    have h := all w ord
    obtain ⟨sky,count⟩ := played_envelope ord action start j
    simpa only [Envelope.gaps,sky,count,eq] using h
  · intro cap w ord
    obtain ⟨sky,count⟩ := played_envelope ord action start j
    simp only [Envelope.gaps,sky,count]
    exact (Nat.sub_le_sub_right (run_le_worst ord action start.height j) _).trans cap

/-- The pointwise maximum of envelope gaps over all orders of S. -/
def gapCeiling (action : Piece → Placement) (start : Envelope) (S : Finset Piece) (j : ℕ) :=
  worst action start.height S j - (start.delivered j + intake action S j)

/-- A sufficient row at the full subset for the joint survival guard.
The sum of coordinate maxima can exceed the largest sum on one order. -/
theorem joint_guard {action : Piece → Placement} {start : Envelope} {S : Finset Piece} {limit : ℕ}
    (guard : ∀ j : Fin 10, (∑ i ∈ range 10, gapCeiling action start S i) +
      gapCeiling action start S j ≤ limit) (w : List Piece) (ord : Order S w) (j : Fin 10) :
    FirstLossBurial.burden ((w.reverse.map action).foldl Envelope.step start) j ≤ limit := by
  have col (i : ℕ) := (worst_gap_iff action start S i (gapCeiling action start S i)).mpr le_rfl w ord
  exact (Nat.add_le_add (sum_le_sum fun i _ => col i) (col j)).trans (guard j)

/-- Counting the subset keys and their last-piece choices. Memoizing each
key once realizes these counts; direct recursive evaluation can revisit keys. -/
theorem table_size : Bag.full.powerset.card = 128 ∧
    (∑ S ∈ Bag.full.powerset, S.card) = 448 := by
  constructor
  · rw [card_powerset,Bag.full_card]
    decide
  · rw [sum_powerset_apply_card (fun n => n),Bag.full_card]
    decide

theorem opening_run (w : List Piece) :
    run FirstLossBurial.placement (fun _ => 0) w = (FirstLossBurial.envelope w).height := by
  induction w with
  | nil => rfl
  | cons p w ih => exact congrArg (fun h => roof h (FirstLossBurial.placement p)) ih

/-- On the proved three-lane opening, the worst skyline over the full
subset respects the same six-row bound as all of the legal orders. -/
theorem opening_row (j : Fin 10) :
    worst FirstLossBurial.placement (fun _ => 0) Bag.full j ≤ 6 := by
  obtain ⟨w,ord,hit⟩ := worst_attained FirstLossBurial.placement (fun _ => 0) Bag.full j
  rw [← hit,opening_run]
  exact ((FirstLossBurial.prefix_bounds w (order_iff.mp ord).1).2 j).2

private abbrev openingStart : Envelope := ⟨fun _ => 0,fun _ => 0⟩

private theorem opening_intake (i : Fin 10) :
    intake FirstLossBurial.placement Bag.full i = FirstLossBurial.intake i := by
  fin_cases i <;> decide

/-- The eight opening covers give a six-high ceiling. In columns 6, 7,
8 and 9 they also exhibit why summing columnwise worst cases is too
conservative. The witnesses below are actual full bags. -/
private def witnessOrder (i : ℕ) : List Piece :=
  let left := if i = 0 then [Piece.L,Piece.J] else [Piece.J,Piece.L]
  let middle := if i = 3 then [Piece.Z,Piece.T] else [Piece.T,Piece.Z]
  let right := if i ≤ 7 then [Piece.O,Piece.I,Piece.S] else [Piece.S,Piece.I,Piece.O]
  left ++ middle ++ right

private def lowerGaps : Fin 10 → ℕ := ![1,0,1,1,1,2,3,3,3,2]

private theorem witness_valid (i : Fin 10) :
    (witnessOrder i).Nodup ∧ (witnessOrder i).toFinset = Bag.full ∧
    lowerGaps i ≤ run FirstLossBurial.placement openingStart.height (witnessOrder i) i -
      intake FirstLossBurial.placement Bag.full i := by
  have word (j : Fin 10) : (witnessOrder j).Nodup ∧ (witnessOrder j).toFinset = Bag.full := by
    fin_cases j <;> decide
  refine ⟨(word i).1,(word i).2,?_⟩
  have project := (FirstLossBurial.project (witnessOrder i) (FirstLossBurial.owner i) i rfl).1
  have localBound (j : Fin 10) : lowerGaps j ≤ (FirstLossBurial.envelope
      (FirstLossBurial.localWord (FirstLossBurial.owner j) (witnessOrder j))).height j -
        FirstLossBurial.intake j := by
    fin_cases j <;> decide
  change lowerGaps i ≤ run FirstLossBurial.placement (fun _ => 0) _ i - _
  rw [opening_run,project,opening_intake]
  exact localBound i

/-- On every actual full first bag the burden is at most 15. Summing
the independent column maxima instead gives at least 20 at column 6.
The gap is caused by combining mutually incompatible orders. -/
theorem opening_needs_joint_information :
    (∀ w, Order Bag.full w → ∀ j : Fin 10,
      FirstLossBurial.burden (FirstLossBurial.envelope w) j ≤ 15) ∧
    20 ≤ (∑ i : Fin 10, gapCeiling FirstLossBurial.placement openingStart Bag.full i) +
      gapCeiling FirstLossBurial.placement openingStart Bag.full 6 := by
  constructor
  · intro w ord j
    obtain ⟨total,cols⟩ := FirstLossBurial.prefix_bounds w (order_iff.mp ord).1
    exact Nat.add_le_add total (cols j).1
  · have lower (j : Fin 10) : lowerGaps j ≤ gapCeiling FirstLossBurial.placement openingStart Bag.full j := by
      obtain ⟨nd,eq,h⟩ := witness_valid j
      have runLe := run_le_worst (order_iff.mpr ⟨nd,eq⟩) FirstLossBurial.placement openingStart.height j
      change lowerGaps j ≤ worst FirstLossBurial.placement openingStart.height Bag.full j -
        (0 + intake FirstLossBurial.placement Bag.full j)
      rw [Nat.zero_add]
      exact h.trans (Nat.sub_le_sub_right runLe _)
    have sum := sum_le_sum (s := (univ : Finset (Fin 10))) (fun j _ => lower j)
    rw [show (∑ j : Fin 10, lowerGaps j) = 17 by decide] at sum
    have last := lower (6 : Fin 10)
    change 3 ≤ gapCeiling FirstLossBurial.placement openingStart Bag.full 6 at last
    exact Nat.add_le_add sum last

/-- With a shared subset the deliveries agree. A dominating height vector
remains an upper bound on every column after any common continuation. -/
theorem run_mono (action : Piece → Placement) {h g : Skyline} (le : ∀ i, h i ≤ g i)
    (w : List Piece) (j : ℕ) : run action h w j ≤ run action g w j := by
  induction w generalizing j with
  | nil => exact le j
  | cons p w ih => exact roof_mono ih _ _

/-- Exact pruning for a correlated guard. Retain an attainable family
of joint height vectors such that every original vector is dominated by
one retained vector. For any fixed continuation and monotone observation,
the two universal tests are equivalent. Pointwise maxima need not be
attained jointly, whereas every retained vector here is attainable. -/
theorem retained_test_iff {ι : Type*} (all kept : Finset ι) (H : ι → Skyline)
    (retained : kept ⊆ all) (covers : ∀ x ∈ all, ∃ y ∈ kept, ∀ j, H x j ≤ H y j)
    (action : Piece → Placement) (word : List Piece) (score : Skyline → ℕ)
    (mono : ∀ h g, (∀ j, h j ≤ g j) → score h ≤ score g) (limit : ℕ) :
    (∀ x ∈ all, score (run action (H x) word) ≤ limit) ↔
      ∀ x ∈ kept, score (run action (H x) word) ≤ limit := by
  constructor
  · exact fun valid x hx => valid x (retained hx)
  · intro valid x hx
    obtain ⟨y,hy,above⟩ := covers x hx
    exact (mono _ _ (run_mono action above word)).trans (valid y hy)

theorem burden_mono (h g delivered : Skyline) (le : ∀ j, h j ≤ g j) (j : Fin 10) :
    FirstLossBurial.burden ⟨h,delivered⟩ j ≤ FirstLossBurial.burden ⟨g,delivered⟩ j :=
  Nat.add_le_add (sum_le_sum fun i _ => Nat.sub_le_sub_right (le i) _) (Nat.sub_le_sub_right (le j) _)

open FirstLossProfile (standard state)

/-- The seven fixed choices of one block may depend on the start of
that bag. This agreement is on the solver's actual visible turns. -/
private theorem segment_is_fold {σ : Solver standard} {s : ℕ → Piece} (k : ℕ)
    (action : Piece → Placement)
    (agree : ∀ t < 7, let n := 7*k+t
      ({σ (state σ s n) (s n) with piece := s n} : Placement) = action (s n)) :
    FirstLossEnvelopeDrift.segment σ s (7*k) 7 =
      ((bagBlock s k).map action).foldl Envelope.step
        (FirstLossEnvelopeDrift.segment σ s (7*k) 0) := by
  have prefixEq (n : ℕ) (hn : n ≤ 7) :
      FirstLossEnvelopeDrift.segment σ s (7*k) n =
        ((List.range n).map (fun t => action (s (7*k+t)))).foldl Envelope.step
          (FirstLossEnvelopeDrift.segment σ s (7*k) 0) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [List.range_succ,List.map_append,List.foldl_append]
      change (FirstLossEnvelopeDrift.segment σ s (7*k) n).step _ = _
      rw [ih (by omega)]
      change Envelope.step _ ({σ (state σ s (7*k+n)) (s (7*k+n)) with piece := s (7*k+n)} : Placement) = _
      rw [agree n (by omega)]
      rfl
  simpa [bagBlock,List.map_map,Function.comp_def] using prefixEq 7 le_rfl

private theorem block_order {s : ℕ → Piece} (hs : LegalSequence s) (k : ℕ) :
    Order Bag.full (bagBlock s k).reverse := by
  have perm : (bagBlock s k).Perm BagBurst.bag := isBagOrder_of_legal_block hs k
  apply order_iff.mpr
  constructor
  · exact List.nodup_reverse.mpr (perm.nodup_iff.mpr (by decide))
  · ext p
    simp only [List.mem_toFinset,List.mem_reverse]
    exact perm.mem_iff.trans ((by decide : ∀ p : Piece, p ∈ BagBurst.bag ↔ p ∈ Bag.full) p)

/-- A fixed bag plan passes the count check using only the input board
and seven column footprints. Every row clear subtracts the same count
from each column, so the test is exact on every bag ordering. -/
def balancedQuota (b : Board) (action : Piece → Placement) : Prop :=
  ∀ i j : Fin 10, b.colCount i + intake action Bag.full i ≤ b.colCount j + intake action Bag.full j + 1

theorem quota_iff_balanced {σ : Solver standard} (legal : ValidSolver standard σ) {s : ℕ → Piece}
    (hs : LegalSequence s) (k : ℕ) (action : Piece → Placement)
    (agree : ∀ t < 7, let n := 7*k+t
      ({σ (state σ s n) (s n) with piece := s n} : Placement) = action (s n)) :
    balancedQuota (state σ s (7*k)).board action ↔ FirstLossProfile.Balanced (state σ s (7*(k+1))).board := by
  let b := (state σ s (7*k)).board
  obtain ⟨c,covers⟩ := FirstLossEnvelopeDrift.segment_covers legal hs (7*k) 7
  have counts (i : Fin 10) := ((played_envelope (block_order hs k) action
    (FirstLossEnvelopeDrift.segment σ s (7*k) 0) i).2)
  simp only [List.reverse_reverse] at counts
  rw [segment_is_fold k action agree] at covers
  have equality (i : Fin 10) : (state σ s (7*(k+1))).board.colCount i + c =
      b.colCount i + intake action Bag.full i := (covers i i.isLt).2.trans (counts i)
  constructor <;> intro h i j
  · have bound := h i j
    change b.colCount i + _ ≤ b.colCount j + _ + 1 at bound
    have := equality i
    have := equality j
    omega
  · have bound := h i j
    change b.colCount i + _ ≤ b.colCount j + _ + 1
    have := equality i
    have := equality j
    omega

/-- A finite sufficient condition for renewing one *chosen* solver. It
allows different fixed-piece plans at different refills. A causal solver
and the agreement hypothesis prevent the unseen bag order from changing
its decision at a shared prefix. -/
theorem solves_of_order_guards {σ : Solver standard} (legal : ValidSolver standard σ)
    (choose : GameState → Piece → Placement)
    (agree : ∀ s, LegalSequence s → ∀ k t, t < 7 → let n := 7*k+t
      ({σ (state σ s n) (s n) with piece := s n} : Placement) = choose (state σ s (7*k)) (s n))
    (quota : ∀ s, LegalSequence s → ∀ k, let g := state σ s (7*k); balancedQuota g.board (choose g))
    (guard : ∀ s, LegalSequence s → ∀ k w, Order Bag.full w → ∀ j : Fin 10,
      let g := state σ s (7*k)
      let start : Envelope := ⟨g.board.colHeight,g.board.colCount⟩
      FirstLossBurial.burden ((w.reverse.map (choose g)).foldl Envelope.step start) j ≤ 16) :
    SolvesTetrisValid standard σ := by
  apply FirstLossEnvelopeDrift.solves_of_bag_endpoints legal
  · intro s hs k
    cases k with
    | zero => exact fun _ _ => by simp [FirstLossProfile.state,GameState.init,Board.empty]
    | succ k => exact (quota_iff_balanced legal hs k _ (agree s hs k)).mp (quota s hs k)
  intro s hs k j
  have order := block_order hs k
  have bound := guard s hs k _ order j
  rw [List.reverse_reverse] at bound
  rw [segment_is_fold k _ (agree s hs k)]
  exact bound

/-- The coordinate-wise upper bound gives a sufficient version of the joint guard. -/
theorem solves_of_subset_guards {σ : Solver standard} (legal : ValidSolver standard σ)
    (choose : GameState → Piece → Placement)
    (agree : ∀ s, LegalSequence s → ∀ k t, t < 7 → let n := 7*k+t
      ({σ (state σ s n) (s n) with piece := s n} : Placement) = choose (state σ s (7*k)) (s n))
    (quota : ∀ s, LegalSequence s → ∀ k, let g := state σ s (7*k); balancedQuota g.board (choose g))
    (guard : ∀ s, LegalSequence s → ∀ k (j : Fin 10),
      let g := state σ s (7*k)
      let gaps := gapCeiling (choose g) ⟨g.board.colHeight,g.board.colCount⟩ Bag.full
      (∑ i ∈ range 10, gaps i) + gaps j ≤ 16) : SolvesTetrisValid standard σ := by
  apply solves_of_order_guards legal choose agree quota
  intro s hs k w ord j
  exact joint_guard (action := choose (state σ s (7*k))) (fun i => guard s hs k i) w ord j

end Tetris.FirstLossBagRoof
