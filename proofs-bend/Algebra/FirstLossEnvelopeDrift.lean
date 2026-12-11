import FirstLossBurial
import FirstLossProfile
import Proofs.Invariants.BagGrowth

/-!
# A five-bag lower bound on the gaps in an unrevised skyline

At aligned five-bag boundaries, balanced settled column counts force 14
new cells in each column. If the envelope creates no new gap during this
block, its ending skyline is its starting skyline translated by 14 rows.
The translation adds 70 black cells. Five T pieces require an odd number
of black cells, since every other piece covers exactly two. Even a single
legal stream therefore needs an increasing gap budget when its aligned
boundary columns remain balanced.

Restarting the envelope at a physical refill replaces its gaps by the
actual holes. Positive savings require a clear that decreased those holes.
This gives a finite upper bound on the interval between such clears and a
sufficient renewal test on the final envelope of each seven-piece bag.
-/

namespace Tetris.FirstLossEnvelopeDrift

open FirstLossBurial (Envelope)
open Finset

/-- Sum of the ten column gaps in the skyline that omits clears. -/
def debt (e : Envelope) : ℕ := ∑ j : Fin 10, e.gaps j

private abbrev sky (h : ℕ → ℕ) := Board.skyline GameConfig.standard h

/-- If every column rises by the number of deposited cells, the placed
piece fills the entire strip between the two skylines. -/
theorem fills_skyline {h : ℕ → ℕ} {a : Placement} (valid : a.Valid GameConfig.standard)
    (exactRise : ∀ j : Fin 10, FirstLossBurial.roof h a j = h j + a.colProfile j) :
    a.place (sky h) = sky (FirstLossBurial.roof h a) := by
  let cfg := GameConfig.standard
  have offset : a.dropOffset (sky h) = FirstLossBurial.offset h a := by
    rw [Placement.dropOffset_eq_sup]
    exact sup_congr rfl (fun c hc => by rw [Board.colHeight_skyline (valid c hc)])
  apply eq_of_subset_of_card_le
  · intro x hx
    have wf : Board.WF cfg (sky h) := fun c hc => ((Board.mem_skyline' cfg h c).mp hc).1
    have inside := Placement.place_wf wf valid x hx
    apply (Board.mem_skyline' cfg _ x).mpr
    refine ⟨inside, ?_⟩
    have bound := Board.lt_colHeight hx
    rw [SurfaceCalculus.colHeight_place_eq, Board.colHeight_skyline inside, offset] at bound
    exact bound
  · change (Board.skyline cfg _).card ≤ (a.place (sky h)).card
    rw [Board.card_skyline, show (a.place (sky h)).card = (Board.skyline cfg h).card + 4
        from Placement.count_place _ _, Board.card_skyline]
    have sum : (∑ j ∈ range cfg.cols, FirstLossBurial.roof h a j) =
        ∑ j ∈ range cfg.cols, (h j + a.colProfile j) :=
      sum_congr rfl (fun j hj => exactRise ⟨j,mem_range.mp hj⟩)
    rw [sum, sum_add_distrib, Placement.sum_colProfile valid]

private def color (j h : ℕ) : ZMod 2 := ∑ r ∈ range h, ((j+r : ℕ) : ZMod 2)

private theorem charge_sky (h : ℕ → ℕ) : BagGrowth.charge (sky h) =
    ∑ j ∈ range 10, color j (h j) := by
  unfold sky Board.skyline BagGrowth.charge
  rw [sum_biUnion (by
    intro i hi j hj ne
    apply disjoint_left.mpr
    rintro x hx hy
    obtain ⟨a,_,rfl⟩ := mem_image.mp hx
    obtain ⟨b,_,eq⟩ := mem_image.mp hy
    exact ne (congrArg Prod.fst eq).symm)]
  refine sum_congr rfl (fun j _ => ?_)
  rw [sum_image (by intro a _ b _ hab; simpa using hab)]
  rfl

/-- Each pair of additional cells in one column contributes one black cell.
Ten such pairs have even charge, whatever the original heights were. -/
private theorem charge_translate (h : ℕ → ℕ) (m : ℕ) :
    BagGrowth.charge (sky (fun j => h j + 2*m)) = BagGrowth.charge (sky h) := by
  have pairs (j r : ℕ) : color j (r+2) = color j r + 1 := by
    simp only [color,sum_range_succ,Nat.cast_add,Nat.cast_one]
    have charTwo : (2 : ZMod 2) = 0 := by decide
    linear_combination (j + r : ZMod 2) * charTwo
  rw [charge_sky,charge_sky]
  induction m with
  | zero => simp
  | succ m ih =>
    simp only [Nat.mul_succ,← Nat.add_assoc,pairs,sum_add_distrib,ih,sum_const,card_range]
    change _ + (10 : ZMod 2) = _
    rw [show (10 : ZMod 2) = 0 by decide,add_zero]

private theorem exact_of_equal_debt {e : Envelope} {a : Placement}
    (possible : ∀ j : Fin 10, e.delivered j ≤ e.height j)
    (same : debt (e.step a) = debt e) (j : Fin 10) :
    (e.step a).height j = e.height j + a.colProfile j := by
  have leGap (i : Fin 10) := FirstLossBurial.gap_mono e a i
  have eqGap : e.gaps j = (e.step a).gaps j := by
    by_contra ne
    have strict := sum_lt_sum (s := (univ : Finset (Fin 10))) (fun i _ => leGap i)
      ⟨j,mem_univ _,lt_of_le_of_ne (leGap j) ne⟩
    exact (ne_of_lt strict) same.symm
  have start := possible j
  have rise := FirstLossBurial.roof_ge_intake e.height a j
  change e.height j - e.delivered j =
    FirstLossBurial.roof e.height a j - (e.delivered j + a.colProfile j) at eqGap
  change FirstLossBurial.roof e.height a j = _
  omega

private theorem checker_step {e : Envelope} {a : Placement} (valid : a.Valid GameConfig.standard)
    (possible : ∀ j : Fin 10, e.delivered j ≤ e.height j)
    (same : debt (e.step a) = debt e) :
    BagGrowth.charge (sky (e.step a).height) =
      BagGrowth.charge (sky e.height) + if a.piece = .T then 1 else 0 := by
  have fills := fills_skyline valid (exact_of_equal_debt possible same)
  change BagGrowth.charge (sky (FirstLossBurial.roof e.height a)) = _
  rw [← fills, BagGrowth.charge_place, BagGrowth.charge_shapeUp_pl]

/-- No assumptions about the shape or parity of the initial skyline are needed.
An odd number of T pieces cannot fill an even vertical translation without
increasing the envelope gaps somewhere in the window. -/
theorem strict_of_even_translation {e : ℕ → Envelope} {a : ℕ → Placement} {len shift : ℕ}
    (step : ∀ t < len, e (t+1) = (e t).step (a t))
    (valid : ∀ t < len, (a t).Valid GameConfig.standard)
    (possible : ∀ j : Fin 10, (e 0).delivered j ≤ (e 0).height j)
    (delivery : ∀ j : Fin 10, (e len).delivered j = (e 0).delivered j + shift)
    (evenShift : Even shift)
    (oddT : Odd ((range len).filter fun t => (a t).piece = .T).card) :
    debt (e 0) < debt (e len) := by
  have consistent (t : ℕ) (ht : t ≤ len) (j : Fin 10) : (e t).delivered j ≤ (e t).height j := by
    induction t with
    | zero => exact possible j
    | succ t ih =>
      rw [step t (by omega)]
      exact (Nat.add_le_add_right (ih (by omega)) _).trans (FirstLossBurial.roof_ge_intake _ _ _)
  have gaps (i k : ℕ) (hik : i ≤ k) (hk : k ≤ len) (j : Fin 10) : (e i).gaps j ≤ (e k).gaps j := by
    induction k, hik using Nat.le_induction with
    | base => rfl
    | succ k _ ih =>
      rw [step k (by omega)]
      exact (ih (by omega)).trans (FirstLossBurial.gap_mono _ _ _)
  have nondec (i k : ℕ) (hik : i ≤ k) (hk : k ≤ len) : debt (e i) ≤ debt (e k) :=
    sum_le_sum fun j _ => gaps i k hik hk j
  by_contra! flat
  have same (t : ℕ) (ht : t < len) : debt ((e t).step (a t)) = debt (e t) := by
    rw [← step t ht]
    exact le_antisymm (((nondec _ _ (by omega) (le_refl len)).trans flat).trans
      (nondec 0 t (Nat.zero_le _) (by omega))) (nondec _ _ (by omega) (by omega))
  have increment (t : ℕ) (ht : t ≤ len) (j : Fin 10) :
      (e t).height j + (e 0).delivered j = (e 0).height j + (e t).delivered j := by
    induction t with
    | zero => rfl
    | succ t ih =>
      have old := ih (by omega)
      have h := exact_of_equal_debt (consistent t (by omega)) (same t (by omega)) j
      rw [step t (by omega)]
      change _ + _ = _ + ((e t).delivered j + (a t).colProfile j)
      omega
  obtain ⟨m,hm⟩ := evenShift
  have skyEq : sky (e len).height = sky (fun j => (e 0).height j + 2*m) := by
    apply Board.skyline_congr
    intro j hj
    have h := increment len le_rfl ⟨j,hj⟩
    have d := delivery ⟨j,hj⟩
    change (e len).height j + (e 0).delivered j = (e 0).height j + (e len).delivered j at h
    change (e len).delivered j = (e 0).delivered j + shift at d
    omega
  have charge (t : ℕ) (ht : t ≤ len) :
      BagGrowth.charge (sky (e t).height) = BagGrowth.charge (sky (e 0).height) +
        (((range t).filter fun k => (a k).piece = .T).card : ZMod 2) := by
    induction t with
    | zero => simp
    | succ t ih =>
      have next := checker_step (valid t (by omega)) (consistent t (by omega)) (same t (by omega))
      rw [← step t (by omega),ih (by omega)] at next
      rw [next,range_add_one,filter_insert]
      split_ifs <;> simp [add_assoc]
  have finalCharge := charge len le_rfl
  rw [skyEq,charge_translate] at finalCharge
  have zero : (((range len).filter fun t => (a t).piece = .T).card : ZMod 2) = 0 :=
    (add_eq_left.mp finalCharge.symm)
  rw [ZMod.natCast_eq_zero_iff] at zero
  have := Nat.odd_iff.mp oddT
  omega

open FirstLossProfile (standard state Balanced)

private abbrev played (σ : Solver standard) (s : ℕ → Piece) (n : ℕ) : Placement :=
  {σ (state σ s n) (s n) with piece := s n}

/-- Restart the envelope using the actual settled board. Subsequent choices
are still made by the solver on its physical trace. -/
def segment (σ : Solver standard) (s : ℕ → Piece) (start : ℕ) : ℕ → Envelope
  | 0 => let b := (state σ s start).board; ⟨b.colHeight,b.colCount⟩
  | n+1 => (segment σ s start n).step (played σ s (start+n))

theorem segment_covers {σ : Solver standard} (legal : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) (start n : ℕ) :
    ∃ c, FirstLossBurial.Covers (segment σ s start n) (state σ s (start+n)).board c := by
  induction n with
  | zero => exact ⟨0,fun _ _ => ⟨by simp [segment], by simp [segment]⟩⟩
  | succ n ih =>
    obtain ⟨c,prev⟩ := ih
    exact ⟨_,FirstLossBurial.covers_step prev _ (FirstLossProfile.valid_on_trace legal s hs (start+n))⟩

theorem segment_initial_debt (σ : Solver standard) (s : ℕ → Piece) (start : ℕ) :
    debt (segment σ s start 0) = Board.holes standard (state σ s start).board := by
  unfold debt Board.holes
  rw [Fin.sum_univ_eq_sum_range]
  apply sum_congr rfl
  intro j _
  change (state σ s start).board.colHeight j - (state σ s start).board.colCount j = _
  rw [ClearRate.colHeight_eq_colCount_add_colHoles,Nat.add_sub_cancel_left]

private theorem segment_ledger (σ : Solver standard) (s : ℕ → Piece) (base n j : ℕ) :
    (segment σ s base n).delivered j + ClearRate.colDeliveredAdv σ s j base =
      (state σ s base).board.colCount j + ClearRate.colDeliveredAdv σ s j (base+n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [show base+(n+1) = (base+n)+1 from rfl,ClearRate.colDeliveredAdv_succ]
    change (segment σ s base n).delivered j + (played σ s (base+n)).colProfile j + _ =
      _ + (_ + (played σ s (base+n)).colProfile j)
    omega

/-- One additional gap in a five-bag block, even when the envelope restarts
later in the game. Balance is required only at its two aligned endpoints. -/
theorem balanced_block_adds_gap {σ : Solver standard} (legal : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) (k base : ℕ) (hb : base ≤ 35*k)
    (before : Balanced (state σ s (35*k)).board) (after : Balanced (state σ s (35*(k+1))).board) :
    debt (segment σ s base (35*k-base)) < debt (segment σ s base (35*(k+1)-base)) := by
  let start := 35*k-base
  have current : base+start = 35*k := by dsimp [start]; omega
  have stop : start+35 = 35*(k+1)-base := by dsimp [start]; omega
  have elapsed : base + (start+35) = 35*(k+1) := by omega
  have full : bagAt Bag.full s (35*k) = Bag.full := by
    simpa [Nat.mul_assoc,Nat.mul_left_comm,Nat.mul_comm] using
      (BagCadence.bagAt_full_iterate hs (r := 0) rfl (5*k))
  have ts := BagCadence.refill_multiblock_balanced hs full Piece.T 5
  rw [← stop]
  apply strict_of_even_translation (e := fun t => segment σ s base (start+t))
    (a := fun t => played σ s (base+(start+t))) (len := 35) (shift := 14)
  · intros; rfl
  · exact fun t _ => FirstLossProfile.valid_on_trace legal s hs _
  · intro j
    obtain ⟨clears,h⟩ := segment_covers legal hs base (start+0)
    obtain ⟨ceil,count⟩ := h j j.isLt
    have := ClearRate.colHeight_eq_colCount_add_colHoles (state σ s (base+(start+0))).board j
    omega
  · intro j
    have left := segment_ledger σ s base start j
    have right := segment_ledger σ s base (start+35) j
    rw [current,FirstLossProfile.uniform_of_balanced_cycle legal s hs k before j] at left
    rw [elapsed,FirstLossProfile.uniform_of_balanced_cycle legal s hs (k+1) after j] at right
    simpa only [Nat.add_zero] using
      (show (segment σ s base (start+35)).delivered j = (segment σ s base start).delivered j+14 by omega)
  · decide
  · change Odd ((range 35).filter fun t => s (base+(start+t)) = .T).card
    simp only [← Nat.add_assoc,current]
    rw [show ((range 35).filter fun t => s (35*k+t) = .T).card = 5 from ts]
    decide

/-- No fixed absolute cap supports indefinite balanced renewal on an
envelope left running from the empty board. -/
theorem balanced_blocks_debt {σ : Solver standard} (legal : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) (blocks : ℕ)
    (balance : ∀ k ≤ blocks, Balanced (state σ s (35*k)).board) :
    blocks ≤ debt (segment σ s 0 (35*blocks)) := by
  induction blocks with
  | zero => exact Nat.zero_le _
  | succ k ih =>
    have old := ih fun i hi => balance i (by omega)
    have next := balanced_block_adds_gap legal hs k 0 (Nat.zero_le _) (balance k (by omega)) (balance (k+1) le_rfl)
    simp only [Nat.sub_zero] at next
    omega

/-- The clear-adjusted occupied counts are exact. Any excess in the
predicted gaps comes from the upper bound on column heights. -/
theorem actual_holes_le_segment {σ : Solver standard} (legal : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) (base n : ℕ) :
    Board.holes standard (state σ s (base+n)).board ≤ debt (segment σ s base n) := by
  obtain ⟨c,cover⟩ := segment_covers legal hs base n
  unfold debt Board.holes
  rw [Fin.sum_univ_eq_sum_range]
  exact sum_le_sum fun j hj => FirstLossBurial.holes_le cover j (mem_range.mp hj)

/-- Excess of the five-bag prediction over the actual holes at its endpoint. -/
def savings (σ : Solver standard) (s : ℕ → Piece) (k : ℕ) :=
  debt (segment σ s (35*k) 35) - Board.holes standard (state σ s (35*(k+1))).board

/-- Restarting at each fifth bag must recover at least one unit of slack
per block on average if the real hole count stays bounded. This inequality
is finite and pathwise. The final real holes account for the unpaid part. -/
theorem savings_plus_holes {σ : Solver standard} (legal : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) (blocks : ℕ)
    (balance : ∀ k ≤ blocks, Balanced (state σ s (35*k)).board) :
    blocks ≤ (∑ k ∈ range blocks, savings σ s k) + Board.holes standard (state σ s (35*blocks)).board := by
  induction blocks with
  | zero => exact Nat.zero_le _
  | succ k ih =>
    have old := ih fun i hi => balance i (by omega)
    have next := balanced_block_adds_gap legal hs k (35*k) le_rfl (balance k (by omega)) (balance (k+1) le_rfl)
    simp only [Nat.sub_self, Nat.mul_succ, Nat.add_sub_cancel_left,segment_initial_debt] at next
    rw [sum_range_succ,savings]
    omega

/-- Physical event of interest. Compare holes immediately after the hard
drop with holes after clearing rows on that same turn. -/
def shedsHole (σ : Solver standard) (s : ℕ → Piece) (t : ℕ) : Prop :=
  Board.holes standard (state σ s (t+1)).board <
    Board.holes standard ((played σ s t).place (state σ s t).board)

/-- When no column sheds a hole, clearing subtracts exactly the number
of full rows from every pre-clear column height. -/
private theorem no_shed_height {b : Board}
    (noShed : ¬ Board.holes standard (Board.clearLines standard b) < Board.holes standard b)
    (j : Fin 10) :
    (Board.clearLines standard b).colHeight j + (Board.fullRows standard b).card = b.colHeight j := by
  have col (i : Fin 10) := ClearRate.colHoles_clearLines_le (cfg := standard) (b := b) i.isLt
  have eqHoles : (Board.clearLines standard b).colHoles j = b.colHoles j := by
    by_contra ne
    have lt := sum_lt_sum (s := (univ : Finset (Fin 10))) (fun i _ => col i)
      ⟨j,mem_univ _,lt_of_le_of_ne (col j) ne⟩
    rw [Fin.sum_univ_eq_sum_range,Fin.sum_univ_eq_sum_range] at lt
    exact noShed lt
  rw [ClearRate.colHeight_eq_colCount_add_colHoles, ClearRate.colHeight_eq_colCount_add_colHoles b,
    eqHoles,Board.colCount_clearLines_add standard b j.isLt]
  omega

/-- An exact envelope remains exact at the drop, up to its shared vertical
offset. The lifted lower bound and the elementary upper bound meet. -/
private theorem exact_drop {e : Envelope} {b : Board} {clears : ℕ} {a : Placement}
    (valid : a.Valid standard) (exactHeight : ∀ j < 10, e.height j = b.colHeight j + clears)
    (j : Fin 10) : (e.step a).height j = (a.place b).colHeight j + clears := by
  have lower := FirstLossBurial.lifted_offset b clears e.height a valid fun i hi => (exactHeight i hi).ge
  have upper : FirstLossBurial.offset e.height a ≤ a.dropOffset b + clears := by
    apply Finset.sup_le
    intro x hx
    have point := Finset.le_sup (s := a.shapeUp) (f := fun c : Coord => b.colHeight (a.col+c.1)-c.2) hx
    change b.colHeight (a.col+x.1) - x.2 ≤ a.dropOffset b at point
    rw [exactHeight _ (valid x hx)]
    omega
  have eqOff := le_antisymm upper lower
  change FirstLossBurial.roof e.height a j = _
  unfold FirstLossBurial.roof
  rw [SurfaceCalculus.colHeight_place_eq, ← max_add_add_right, exactHeight _ j.isLt, eqOff]
  by_cases active : (SurfaceCalculus.cellsInCol a j).Nonempty
  · congr 1
    obtain ⟨x,hx,hmax⟩ := exists_mem_eq_sup _ active (fun c : Coord => a.dropOffset b+c.2+1)
    rw [hmax]
    apply le_antisymm
    · apply Finset.sup_le
      intro y hy
      have bound := Finset.le_sup (s := SurfaceCalculus.cellsInCol a j) (f := fun c : Coord => a.dropOffset b+c.2+1) hy
      rw [hmax] at bound
      dsimp only at bound ⊢
      omega
    · have bound := Finset.le_sup (s := SurfaceCalculus.cellsInCol a j)
          (f := fun c : Coord => a.dropOffset b+clears+c.2+1) hx
      dsimp only at bound
      simpa only [Nat.add_assoc,Nat.add_left_comm,Nat.add_comm] using bound
  · rw [not_nonempty_iff_eq_empty.mp active]
    simp

private theorem segment_exact_of_no_shed {σ : Solver standard} (legal : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) (base n : ℕ)
    (stable : ∀ t < n, ¬ shedsHole σ s (base+t)) :
    ∃ c, ∀ j : Fin 10,
      (segment σ s base n).height j = (state σ s (base+n)).board.colHeight j + c ∧
      (segment σ s base n).delivered j = (state σ s (base+n)).board.colCount j + c := by
  induction n with
  | zero => exact ⟨0,fun _ => ⟨rfl,rfl⟩⟩
  | succ n ih =>
    obtain ⟨c,prev⟩ := ih fun t ht => stable t (by omega)
    let a := played σ s (base+n)
    let b := (state σ s (base+n)).board
    let lines := (Board.fullRows standard (a.place b)).card
    refine ⟨c+lines,fun j => ?_⟩
    have drop := exact_drop (a := a) (FirstLossProfile.valid_on_trace legal s hs (base+n))
      (fun i hi => (prev ⟨i,hi⟩).1) j
    change ((segment σ s base n).step a).height j = (a.place b).colHeight j + c at drop
    have after := no_shed_height (b := a.place b) (stable n (by omega)) j
    have count := applyStep_colCount standard b a j.isLt
    have old := (prev j).2
    change (segment σ s base n).delivered j = b.colCount j + c at old
    change (a.applyStep standard b).colHeight j + lines = (a.place b).colHeight j at after
    change (a.applyStep standard b).colCount j + lines = b.colCount j + a.colProfile j at count
    change ((segment σ s base n).step a).height j = (a.applyStep standard b).colHeight j + (c+lines) ∧
      (segment σ s base n).delivered j + a.colProfile j = (a.applyStep standard b).colCount j + (c+lines)
    omega

/-- Positive five-bag savings imply actual hole removal somewhere in the
block. A lower roof at reset cannot be credited to model slack alone. -/
theorem shed_in_block_of_savings {σ : Solver standard} (legal : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) (k : ℕ) (saved : 0 < savings σ s k) :
    ∃ t < 35, shedsHole σ s (35*k+t) := by
  by_contra! none
  obtain ⟨c,exact⟩ := segment_exact_of_no_shed legal hs (35*k) 35 none
  have eq : debt (segment σ s (35*k) 35) = Board.holes standard (state σ s (35*k+35)).board := by
    unfold debt Board.holes
    rw [Fin.sum_univ_eq_sum_range]
    apply sum_congr rfl
    intro j hj
    obtain ⟨h,d⟩ := exact ⟨j,mem_range.mp hj⟩
    have count := ClearRate.colHeight_eq_colCount_add_colHoles (state σ s (35*k+35)).board j
    change (segment σ s (35*k) 35).height j - (segment σ s (35*k) 35).delivered j = _
    change (segment σ s (35*k) 35).height j = (state σ s (35*k+35)).board.colHeight j + c at h
    change (segment σ s (35*k) 35).delivered j = (state σ s (35*k+35)).board.colCount j + c at d
    omega
  simp [savings,Nat.mul_succ,eq] at saved

/-- If no turn discharges a hole, every five-bag obstruction is visible
on the physical board itself. Allows arbitrary finite windows starting
at a phase-zero refill. -/
theorem holes_grow_without_shedding {σ : Solver standard} (legal : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) (first blocks : ℕ)
    (balance : ∀ i ≤ blocks, Balanced (state σ s (35*(first+i))).board)
    (quiet : ∀ t, 35*first ≤ t → t < 35*(first+blocks) → ¬ shedsHole σ s t) :
    Board.holes standard (state σ s (35*first)).board + blocks ≤
      Board.holes standard (state σ s (35*(first+blocks))).board := by
  induction blocks with
  | zero => simp
  | succ k ih =>
    have prior := ih (fun i hi => balance i (by omega)) (fun t lo hi => quiet t lo (by omega))
    let b := first+k
    have inc := balanced_block_adds_gap legal hs b (35*b) le_rfl (balance k (by omega)) (balance (k+1) le_rfl)
    simp only [Nat.sub_self,Nat.mul_succ,Nat.add_sub_cancel_left,segment_initial_debt] at inc
    have noSavings : savings σ s b = 0 := by
      by_contra! pos
      obtain ⟨t,ht,shed⟩ := shed_in_block_of_savings legal hs b (Nat.pos_of_ne_zero pos)
      exact quiet _ (by dsimp [b]; omega) (by dsimp [b]; omega) shed
    have upper := Nat.sub_eq_zero_iff_le.mp noSavings
    change debt (segment σ s (35*b) 35) ≤ Board.holes standard (state σ s (35*(b+1))).board at upper
    rw [Nat.mul_succ] at upper
    change Board.holes standard (state σ s (35*first)).board + (k+1) ≤
      Board.holes standard (state σ s (35*b+35)).board
    change Board.holes standard (state σ s (35*first)).board + k ≤
      Board.holes standard (state σ s (35*b)).board at prior
    omega

/-- With an endpoint hole cap H, at least one clear in the next H+1
balanced blocks must reduce physical holes. Only the final board needs
the cap. This is a finite recurrence bound on a necessary game event. -/
theorem shed_within_cap {σ : Solver standard} (legal : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) (first cap : ℕ)
    (balance : ∀ i ≤ cap+1, Balanced (state σ s (35*(first+i))).board)
    (bounded : Board.holes standard (state σ s (35*(first+(cap+1)))).board ≤ cap) :
    ∃ t, 35*first ≤ t ∧ t < 35*(first+(cap+1)) ∧ shedsHole σ s t := by
  by_contra! quiet
  have := holes_grow_without_shedding legal hs first (cap+1) balance quiet
  omega

/-- Every nonempty live column has at most nineteen holes. Since row 19
is incomplete on a settled board, one column has at most eighteen. -/
theorem live_hole_cap {σ : Solver standard} {s : ℕ → Piece} {n : ℕ}
    (live : ¬ (state σ s n).lost standard) : Board.holes standard (state σ s n).board ≤ 189 := by
  let b := (state σ s n).board
  have heights (j : ℕ) : b.colHeight j ≤ 20 :=
    Board.colHeight_le_rows_of_in_field ((GameState.not_lost_iff_forall_row_lt _ _).mp live) j
  have cap (j : ℕ) : b.colHoles j ≤ 19 := by
    have height := heights j
    have split := ClearRate.colHeight_eq_colCount_add_colHoles b j
    by_cases zero : b.colCount j = 0
    · have h : b.colRows j = ∅ := Finset.card_eq_zero.mp ((ClearRate.colRows_card_eq_colCount b j).trans zero)
      have : b.colHeight j = 0 := by simp [Board.colHeight,h]
      omega
    · omega
  have noFull : ¬ Board.isFull standard b 19 := ClearRate.adversarialTrace_board_no_full n 19
  obtain ⟨col,inside,absent⟩ := (Board.not_isFull_iff_exists_missing standard b 19).mp noFull
  let j : Fin 10 := ⟨col,mem_range.mp inside⟩
  have miss : (j.val,19) ∉ b := absent
  have hmin : b.colHeight j ≤ 19 := by
    unfold Board.colHeight
    apply Finset.sup_le
    intro r hr
    obtain ⟨⟨c,t⟩,hc,eq⟩ := mem_image.mp hr
    obtain ⟨cell,ceq⟩ := mem_filter.mp hc
    have bound := ((GameState.not_lost_iff_forall_row_lt _ _).mp live) (c,t) cell
    change c = j.val at ceq
    change t = r at eq
    change t < 20 at bound
    change r+1 ≤ 19
    have diff : t ≠ 19 := by intro h; exact miss (by simpa only [ceq,h] using cell)
    omega
  have small : b.colHoles j < 19 := by
    have split := ClearRate.colHeight_eq_colCount_add_colHoles b j
    by_cases zero : b.colCount j = 0
    · have h : b.colRows j = ∅ := Finset.card_eq_zero.mp ((ClearRate.colRows_card_eq_colCount b j).trans zero)
      have : b.colHeight j = 0 := by simp [Board.colHeight,h]
      omega
    · omega
  have strict := sum_lt_sum (s := range 10) (f := b.colHoles) (g := fun _ => 19)
    (fun i _ => cap i) ⟨j,mem_range.mpr j.isLt,small⟩
  change (∑ i ∈ range 10, b.colHoles i) ≤ 189
  simp only [sum_const,card_range,smul_eq_mul] at strict
  omega

/-- Independently of any proposed eight- or sixteen-hole target, a live
balanced trace must shed a physical hole within 190 consecutive five-bag
blocks. A sharper endpoint hole budget reduces this window to cap+1. -/
theorem shed_on_live_balanced_window {σ : Solver standard} (legal : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) (first : ℕ)
    (balance : ∀ i ≤ 190, Balanced (state σ s (35*(first+i))).board)
    (live : ¬ (state σ s (35*(first+190))).lost standard) :
    ∃ t, 35*first ≤ t ∧ t < 35*(first+190) ∧ shedsHole σ s t :=
  shed_within_cap legal hs first 189 balance (live_hole_cap live)

private theorem segment_gap_mono (σ : Solver standard) (s : ℕ → Piece) (base : ℕ) (j : Fin 10) :
    Monotone (fun n => (segment σ s base n).gaps j) :=
  monotone_nat_of_le_succ fun _ => FirstLossBurial.gap_mono _ _ _

/-- Sufficient renewal test. Start each seven-draw bound on the actual
refill board. The gap budget at the end of the bag controls every prefix
because each envelope column gap is nondecreasing within that bag. -/
theorem solves_of_bag_endpoints {σ : Solver standard} (legal : ValidSolver standard σ)
    (balance : ∀ s, LegalSequence s → ∀ k, Balanced (state σ s (7*k)).board)
    (budget : ∀ s, LegalSequence s → ∀ k (j : Fin 10), FirstLossBurial.burden (segment σ s (7*k) 7) j ≤ 16) :
    SolvesTetrisValid standard σ := by
  apply FirstLossProfile.solves_of_boundary_budget legal balance
  intro s hs n j
  let base := 7*(n/7)
  have cut : base+n%7 = n := Nat.div_add_mod n 7
  have earlier : n%7 ≤ 7 := by omega
  have total := actual_holes_le_segment legal hs base (n%7)
  obtain ⟨c,cover⟩ := segment_covers legal hs base (n%7)
  have col := FirstLossBurial.holes_le cover j j.isLt
  rw [cut] at total col
  have mono (i : Fin 10) := segment_gap_mono σ s base i earlier
  have allCols : debt (segment σ s base (n%7)) ≤ debt (segment σ s base 7) :=
    sum_le_sum fun i _ => mono i
  have last := budget s hs (n/7) j
  change (∑ i ∈ range 10, (segment σ s base 7).gaps i) + (segment σ s base 7).gaps j ≤ 16 at last
  rw [← Fin.sum_univ_eq_sum_range] at last
  change debt (segment σ s base 7) + _ ≤ 16 at last
  exact (Nat.add_le_add (total.trans allCols) (col.trans (mono j))).trans last

end Tetris.FirstLossEnvelopeDrift
