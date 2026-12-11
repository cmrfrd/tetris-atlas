import Proofs.Safety.AdversarialRate
import Proofs.Safety.BagBlock
import Proofs.Experiments.HoleyTopical

/-!
# A balanced five-bag schedule on the standard board

The column and rotation depend on the piece and the bag phase. The player
recovers this phase from occupancy and bag size before the reveal. Each
five-bag block deposits fourteen cells in every physical column. More generally,
requiring only a one-cell spread at bag boundaries gives an exact mask update
and caps the spread inside each bag. The height theorem adds a separate
buried-hole budget. The S, I, Z opening distinguishes the two hole bounds.
-/

namespace Tetris.FirstLossProfile

abbrev standard := GameConfig.standard

/-- A move in each of the five bag phases, given as (rotation, column).
In phase q, columns 2q and 2q+1 each receive two cells, and all other
columns receive three. -/
def move (p : Piece) (q : Fin 5) : Rotation × ℕ :=
  match p with
  | .O => ![(0, 2), (0, 7), (0, 4), (0, 7), (0, 8)] q
  | .I => ![(0, 2), (0, 3), (0, 0), (0, 1), (0, 4)] q
  | .S => ![(1, 4), (0, 5), (1, 2), (1, 5), (0, 0)] q
  | .Z => ![(1, 0), (0, 0), (1, 0), (0, 1), (1, 6)] q
  | .T => ![(0, 7), (0, 3), (0, 7), (0, 3), (0, 2)] q
  | .L => ![(1, 6), (3, 8), (1, 6), (3, 8), (0, 3)] q
  | .J => ![(2, 7), (0, 0), (2, 7), (1, 0), (0, 0)] q

def placement (q : Fin 5) (p : Piece) : Placement := ⟨p, (move p q).1, (move p q).2⟩

theorem fits : ∀ q p, (placement q p).piece = p ∧ (placement q p).Valid standard := by decide

def index (n : ℕ) : Fin 5 := ⟨n % 5, Nat.mod_lt _ (by decide)⟩

/-- In bag q after r draws, occupancy is 28q + 4r modulo ten. Multiplying
the even residue by two recovers q after discounting the current r. -/
def phase (g : GameState) : Fin 5 :=
  index (2*(g.board.count % 10) + 2*(7-g.bag.card))

def policy : Solver standard := fun g p => placement (phase g) p

theorem valid : ValidSolver standard policy := fun g p _ => fits (phase g) p

abbrev state (σ : Solver standard) (s : ℕ → Piece) (n : ℕ) :=
  adversarialTrace standard σ s GameState.init n

/-- An online solver may change rotations and columns after observing the
board as long as it supplies the scheduled footprint. The geometric choice
within a footprint can affect holes and future clears. -/
def PreservesProfile (σ : Solver standard) : Prop :=
  ValidSolver standard σ ∧ ∀ g p, p ∈ g.bag → ∀ j : Fin 10,
    (σ g p).colProfile j = (placement (phase g) p).colProfile j

theorem baseline_profile : PreservesProfile policy := ⟨valid, fun _ _ _ _ => rfl⟩

variable {σ : Solver standard}

theorem drawn (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ) : s n ∈ (state σ s n).bag := by
  rw [state,adversarialTrace_bag]
  exact hs n

theorem valid_on_trace (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (n : ℕ) : ({σ (state σ s n) (s n) with piece := s n} : Placement).Valid standard := by
  obtain ⟨piece,fits⟩ := legal _ _ (drawn s hs n)
  rwa [Placement.eta_of_piece_eq piece]

theorem phase_on_trace (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ) :
    phase (state σ s n) = index (n/7) := by
  have mass := ClearRate.adversarialTrace_count_mod_ten (g0 := GameState.init)
    (σ := σ) (s := s) (Board.empty_wf _) (valid_on_trace legal s hs) n
  have bag := adversarialTrace_bag standard σ s n
  have size := BagCadence.bagAt_card hs n
  apply Fin.ext
  change (2*((state σ s n).board.count % 10) + 2*(7-(state σ s n).bag.card)) % 5 = n/7 % 5
  simp only [GameState.init_board_count, Nat.zero_add] at mass
  change (state σ s n).board.count % 10 = (4*n)%10 at mass
  rw [mass,bag,size]
  omega

def charge (q : Fin 5) (j : Fin 10) : ℕ :=
  (BagBurst.bag.map (fun p => (placement q p).colProfile j)).sum

theorem cycle_charge : ∀ j : Fin 10, ∑ q : Fin 5, charge q j = 14 := by decide

theorem bag_profile : ∀ (q : Fin 5) (j : Fin 10), charge q j = if j.val / 2 = q.val then 2 else 3 := by decide

theorem one_charge (profile : PreservesProfile σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (n : ℕ) (j : Fin 10) :
    ClearRate.colDeliveredAdv σ s j (n+1) = ClearRate.colDeliveredAdv σ s j n +
      (placement (index (n/7)) (s n)).colProfile j := by
  rw [ClearRate.colDeliveredAdv_succ]
  obtain ⟨piece,_⟩ := profile.1 (state σ s n) (s n) (drawn s hs n)
  rw [Placement.eta_of_piece_eq piece, profile.2 _ _ (drawn s hs n) j, phase_on_trace profile.1 s hs]

/-- The permutation law removes any dependence on how the bag was ordered. -/
theorem bag_charge (profile : PreservesProfile σ) (s : ℕ → Piece) (hs : LegalSequence s) (b : ℕ) (j : Fin 10) :
    ClearRate.colDeliveredAdv σ s j (7*b+7) =
      ClearRate.colDeliveredAdv σ s j (7*b) + charge (index b) j := by
  let load := ClearRate.colDeliveredAdv σ s j
  have partial_load (r : ℕ) (hr : r ≤ 7) : load (7*b+r) = load (7*b) +
      ((List.range r).map (fun i => (placement (index b) (s (7*b+i))).colProfile j)).sum := by
    induction r with
    | zero => simp
    | succ r ih =>
      change ClearRate.colDeliveredAdv σ s j ((7*b+r)+1) = _
      rw [one_charge profile s hs, show (7*b+r)/7 = b by omega]
      change load (7*b+r) + _ = _
      rw [ih (by omega)]
      simp [List.range_succ, Nat.add_assoc]
  have h := partial_load 7 (by decide)
  have perm := ((isBagOrder_of_legal_block hs b).map (fun p => (placement (index b) p).colProfile j)).sum_eq
  simp only [bagBlock, List.map_map, Function.comp_def] at perm
  exact h.trans (congrArg (load (7*b) + ·) perm)

/-- Exact cumulative intake at every bag boundary. The first q pairs
have already taken their one-cell discount in the current five-bag cycle. -/
def expected (b : ℕ) (j : Fin 10) : ℕ :=
  14*(b/5) + (3*(b%5) - if j.val/2 < b%5 then 1 else 0)

theorem expected_step (b : ℕ) (j : Fin 10) :
    expected (b+1) j = expected b j + charge (index b) j := by
  rw [bag_profile]
  unfold expected index
  dsimp only
  have bounds := j.isLt
  split_ifs <;> omega

theorem bag_boundary_load (profile : PreservesProfile σ) (s : ℕ → Piece) (hs : LegalSequence s) (b : ℕ) (j : Fin 10) :
    ClearRate.colDeliveredAdv σ s j (7*b) = expected b j := by
  induction b with
  | zero => rfl
  | succ b ih =>
    rw [Nat.mul_succ,bag_charge profile s hs,ih,expected_step]

theorem boundary_load (profile : PreservesProfile σ) (s : ℕ → Piece) (hs : LegalSequence s) (k : ℕ) (j : Fin 10) :
    ClearRate.colDeliveredAdv σ s j (35*k) = 14*k := by
  rw [show 35*k = 7*(5*k) by omega,bag_boundary_load profile s hs]
  simp [expected]

/-! ## A relaxation that only checks settled boards at bag boundaries -/

/-- A boundary board is balanced if the numbers of occupied cells in any two
columns differ by at most one. This allows the policy to choose new physical
placements and to redistribute the individual pieces' footprints. -/
def Balanced (b : Board) := ∀ i j : Fin 10, b.colCount i ≤ b.colCount j + 1

theorem scheduled_balanced (profile : PreservesProfile σ) (s : ℕ → Piece)
    (hs : LegalSequence s) (b : ℕ) : Balanced (state σ s (7*b)).board := by
  intro i j
  have atCol (k : Fin 10) := (ClearRate.colDeliveredAdv_ledger (σ := σ) (s := s) k.isLt (7*b)).trans
    (bag_boundary_load profile s hs b k)
  have hi := atCol i
  have hj := atCol j
  change (state σ s (7*b)).board.colCount i + _ = _ at hi
  change (state σ s (7*b)).board.colCount j + _ = _ at hj
  unfold expected at hi hj
  split_ifs at hi hj <;> omega

private theorem total_delivered (legal : ValidSolver standard σ) (s : ℕ → Piece)
    (hs : LegalSequence s) (n : ℕ) : (∑ i : Fin 10, ClearRate.colDeliveredAdv σ s i n) = 4*n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [ClearRate.colDeliveredAdv_succ,Finset.sum_add_distrib,ih]
    have four := Placement.sum_colProfile (valid_on_trace legal s hs n)
    rw [Fin.sum_univ_eq_sum_range]
    change (∑ i ∈ Finset.range 10, _) = 4 at four
    rw [four, Nat.mul_succ]

/-- The nine other columns can each differ from a selected column by one.
These inequalities place its integer count between the floor and ceiling
of the mean, with exact equality when the mean is integral. -/
private theorem near_mean (f : Fin 10 → ℕ) (balance : ∀ i j, f i ≤ f j + 1) (i : Fin 10) :
    10*f i ≤ (∑ j, f j) + 9 ∧ (∑ j, f j) ≤ 10*f i + 9 := by
  classical
  let rest := (Finset.univ : Finset (Fin 10)).erase i
  have card : rest.card = 9 := by simp [rest]
  have whole : (∑ j ∈ rest, f j) + f i = ∑ j, f j := Finset.sum_erase_add _ _ (Finset.mem_univ i)
  have lo := Finset.sum_le_sum (s := rest) (fun j _ => balance i j)
  have hi := Finset.sum_le_sum (s := rest) (fun j _ => balance j i)
  simp only [Finset.sum_add_distrib,Finset.sum_const,card,smul_eq_mul] at lo hi
  omega

/-- From only the ten observed counts at one bag boundary, recover each
column's total delivery up to the rounding of the common mean. -/
theorem boundary_bracket (legal : ValidSolver standard σ) (s : ℕ → Piece)
    (hs : LegalSequence s) (b : ℕ) (balance : Balanced (state σ s (7*b)).board) (i : Fin 10) :
    28*b/10 ≤ ClearRate.colDeliveredAdv σ s i (7*b) ∧
    ClearRate.colDeliveredAdv σ s i (7*b) ≤ (28*b+9)/10 := by
  let load (j : Fin 10) := ClearRate.colDeliveredAdv σ s j (7*b)
  have ledger (j : Fin 10) := ClearRate.colDeliveredAdv_ledger (σ := σ) (s := s) j.isLt (7*b)
  have balanced (k j : Fin 10) : load k ≤ load j + 1 := by
    have := balance k j
    simpa only [load, ← ledger, state, Nat.add_right_comm] using
      Nat.add_le_add_right this (ClearRate.clearedAdv standard σ s GameState.init (7*b))
  have bound := near_mean load balanced i
  dsimp only [load] at bound
  rw [total_delivered legal s hs] at bound
  omega

/-- Heavy columns are precisely the physical columns carrying one more
cell than a least-filled column. This mask uses only the visible board. -/
def heavy (b : Board) : Finset (Fin 10) :=
  Finset.univ.filter fun i => ∃ j : Fin 10, b.colCount j < b.colCount i

private theorem attains_floor (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (b : ℕ) (balance : Balanced (state σ s (7*b)).board) :
    ∃ i : Fin 10, ClearRate.colDeliveredAdv σ s i (7*b) = 28*b/10 := by
  by_contra! miss
  have all (i : Fin 10) : 28*b/10 + 1 ≤ ClearRate.colDeliveredAdv σ s i (7*b) := by
    have := (boundary_bracket legal s hs b balance i).1
    exact Nat.succ_le_of_lt (lt_of_le_of_ne this (miss i).symm)
  have strict := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin 10))) (fun i _ => all i)
  rw [total_delivered legal s hs] at strict
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,smul_eq_mul] at strict
  omega

/-- At a balanced boundary the bag number and a visible ten-bit mask
recover the entire column delivery ledger. The common clear count cancels
when comparing two column populations. -/
theorem decode_boundary (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (b : ℕ) (balance : Balanced (state σ s (7*b)).board) (i : Fin 10) :
    ClearRate.colDeliveredAdv σ s i (7*b) =
      28*b/10 + if i ∈ heavy (state σ s (7*b)).board then 1 else 0 := by
  let board := (state σ s (7*b)).board
  have ledger (k : Fin 10) : board.colCount k + ClearRate.clearedAdv standard σ s GameState.init (7*b) =
      ClearRate.colDeliveredAdv σ s k (7*b) := ClearRate.colDeliveredAdv_ledger k.isLt _
  have range := boundary_bracket legal s hs b balance i
  obtain ⟨m,atMin⟩ := attains_floor legal s hs b balance
  have low := ledger m
  have val := ledger i
  split_ifs with h
  · obtain ⟨j,hj⟩ := (Finset.mem_filter.mp h).2
    change board.colCount j < board.colCount i at hj
    have := ledger j
    have := (boundary_bracket legal s hs b balance j).1
    omega
  · have order : board.colCount i ≤ board.colCount m := by
      by_contra! lt
      exact h (Finset.mem_filter.mpr ⟨Finset.mem_univ _,m,lt⟩)
    omega

/-- The high-column population cycles through 0, 8, 6, 4, 2 in successive
bag phases. Which physical columns are high is the player's remaining freedom. -/
theorem heavy_card (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (b : ℕ) (balance : Balanced (state σ s (7*b)).board) :
    (heavy (state σ s (7*b)).board).card = (28*b)%10 := by
  have mass := total_delivered legal s hs (7*b)
  simp_rw [decode_boundary legal s hs b balance] at mass
  simp [Finset.sum_add_distrib] at mass
  omega

/-- The exact one-bag constraint involves just the masks of the two endpoints.
Any choice of piece placements may qualify. Row clears cancel in the ledger. -/
theorem bag_mask_update (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (b : ℕ) (before : Balanced (state σ s (7*b)).board)
    (after : Balanced (state σ s (7*(b+1))).board) (i : Fin 10) :
    (ClearRate.colDeliveredAdv σ s i (7*(b+1)) - ClearRate.colDeliveredAdv σ s i (7*b)) +
      (if i ∈ heavy (state σ s (7*b)).board then 1 else 0) =
      (28*(b+1)/10 - 28*b/10) + (if i ∈ heavy (state σ s (7*(b+1))).board then 1 else 0) := by
  rw [decode_boundary legal s hs b before,decode_boundary legal s hs (b+1) after]
  split_ifs <;> omega

/-- The converse one-bag rule. Choose a candidate high-column mask for the
next boundary. If the placements deliver the indicated amounts, the actual
settled board is balanced. Matching the mask size is automatic by mass.
This direction can certify a local policy without assuming its endpoint. -/
theorem balance_of_bag_quota (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (b : ℕ) (before : Balanced (state σ s (7*b)).board) (target : Finset (Fin 10))
    (quota : ∀ i : Fin 10,
      (ClearRate.colDeliveredAdv σ s i (7*(b+1)) - ClearRate.colDeliveredAdv σ s i (7*b)) +
        (if i ∈ heavy (state σ s (7*b)).board then 1 else 0) =
        (28*(b+1)/10 - 28*b/10) + (if i ∈ target then 1 else 0)) :
    Balanced (state σ s (7*(b+1))).board := by
  have exactLoad (i : Fin 10) : ClearRate.colDeliveredAdv σ s i (7*(b+1)) =
      28*(b+1)/10 + if i ∈ target then 1 else 0 := by
    have old := decode_boundary legal s hs b before i
    have inc := ClearRate.colDeliveredAdv_mono σ s i (show 7*b ≤ 7*(b+1) by omega)
    have actual := quota i
    omega
  intro i j
  have ledger (k : Fin 10) := (ClearRate.colDeliveredAdv_ledger (σ := σ) (s := s) k.isLt (7*(b+1))).trans (exactLoad k)
  have hi := ledger i
  have hj := ledger j
  change (state σ s (7*(b+1))).board.colCount i + _ = _ at hi
  change (state σ s (7*(b+1))).board.colCount j + _ = _ at hj
  split_ifs at hi hj <;> omega

/-- At a balanced boundary, the heavy-column mask consists of zero, eight,
six, four or two physical columns depending on the bag phase. -/
theorem heavy_phase (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (b : ℕ) (balance : Balanced (state σ s (7*b)).board) :
    (heavy (state σ s (7*b)).board).card = ![0,8,6,4,2] (index b) := by
  rw [heavy_card legal s hs b balance]
  have period : (28*b)%10 = (28*(b%5))%10 := by omega
  rw [period]
  exact (show ∀ q : Fin 5, (28*q.val)%10 = ![0,8,6,4,2] q by decide) (index b)

/-- Checking just the two enclosing bag boundaries bounds the spread after
every draw in between. The rounding gap is four in three bag phases and three
in the others. No constraint on the intervening moves is needed. -/
theorem spread_of_boundaries (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (n : ℕ) (before : Balanced (state σ s (7*(n/7))).board)
    (after : Balanced (state σ s (7*(n/7+1))).board) (i j : Fin 10) :
    (state σ s n).board.colCount i ≤ (state σ s n).board.colCount j + ((28*(n/7+1)+9)/10 - 28*(n/7)/10) := by
  have bot := (boundary_bracket legal s hs _ before j).1
  have top := (boundary_bracket legal s hs _ after i).2
  have lo := ClearRate.colDeliveredAdv_mono σ s j (show 7*(n/7) ≤ n by omega)
  have hi := ClearRate.colDeliveredAdv_mono σ s i (show n ≤ 7*(n/7+1) by omega)
  have li := ClearRate.colDeliveredAdv_ledger (σ := σ) (s := s) i.isLt n
  have lj := ClearRate.colDeliveredAdv_ledger (σ := σ) (s := s) j.isLt n
  change (state σ s n).board.colCount i + _ = _ at li
  change (state σ s n).board.colCount j + _ = _ at lj
  omega

/-- The two enclosing rounded means differ by 3, 4, 4, 4, 3 across the
five-bag cycle. -/
theorem spread_allowance (b : ℕ) :
    (28*(b+1)+9)/10 - 28*b/10 = ![3,4,4,4,3] (index b) := by
  have bounds := Nat.mod_lt b (show 0 < 5 by decide)
  have phases : b%5 = 0 ∨ b%5 = 1 ∨ b%5 = 2 ∨ b%5 = 3 ∨ b%5 = 4 := by omega
  rcases phases with h|h|h|h|h <;> simp [index,h] <;> omega

theorem uniform_of_balanced_cycle (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (k : ℕ) (balance : Balanced (state σ s (35*k)).board) (i : Fin 10) :
    ClearRate.colDeliveredAdv σ s i (35*k) = 14*k := by
  rw [show 35*k = 7*(5*k) by omega] at balance ⊢
  have := boundary_bracket legal s hs _ balance i
  omega

/-- Between balanced boundaries five bags apart at the same zero phase,
each column receives fourteen cells. Every partition of the columns with
an odd-sized side must therefore be crossed by some placed piece: whole
tetrominoes on either side could deposit only a multiple of four. The set
of columns need not be contiguous or fixed by the policy. -/
theorem crosses_odd_cut (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (k : ℕ) (before : Balanced (state σ s (35*k)).board)
    (after : Balanced (state σ s (35*(k+1))).board) (cols : Finset (Fin 10)) (odd : Odd cols.card) :
    ∃ t < 35, let n := 35*k+t
      let a := ({σ (state σ s n) (s n) with piece := s n} : Placement)
      0 < (∑ j ∈ cols, a.colProfile j) ∧ (∑ j ∈ cols, a.colProfile j) < 4 := by
  let move (t : ℕ) := ({σ (state σ s (35*k+t)) (s (35*k+t)) with piece := s (35*k+t)} : Placement)
  let amount (t : ℕ) := ∑ j ∈ cols, (move t).colProfile j
  have column (j : Fin 10) : (∑ t ∈ Finset.range 35, (move t).colProfile j) = 14 := by
    have window := ClearRate.colDeliveredAdv_window σ s j (35*k) 35
    rw [← Nat.mul_succ,uniform_of_balanced_cycle legal s hs (k+1) after,
      uniform_of_balanced_cycle legal s hs k before] at window
    change 14*(k+1) - 14*k = _ at window
    simpa [move,Nat.mul_succ] using window.symm
  have mass : (∑ t ∈ Finset.range 35, amount t) = cols.card * 14 := by
    simp only [amount,Finset.sum_comm (s := Finset.range 35) (t := cols),column,
      Finset.sum_const,smul_eq_mul]
  have cap (t : ℕ) : amount t ≤ 4 := by
    have four := Placement.sum_colProfile (valid_on_trace legal s hs (35*k+t))
    have limit := Finset.sum_le_univ_sum_of_nonneg (s := cols) (f := fun j : Fin 10 => (move t).colProfile j)
      (fun _ => Nat.zero_le _)
    rw [Fin.sum_univ_eq_sum_range] at limit
    exact limit.trans four.le
  by_contra none
  have multiples : 4 ∣ ∑ t ∈ Finset.range 35, amount t := by
    apply Finset.dvd_sum
    intro t ht
    have either : ¬ (0 < amount t ∧ amount t < 4) := fun h => none ⟨t,Finset.mem_range.mp ht,h⟩
    have bound := cap t
    rcases (show amount t = 0 ∨ amount t = 4 by omega) with h | h <;> simp [h]
  rw [mass] at multiples
  obtain ⟨m,hm⟩ := odd
  omega

/-- Every row below a shortest column contains a buried gap somewhere, since
settled boards have no full row. Count spread then bounds the height of
each column by the total holes, its own holes, and the filled-cell spread. -/
theorem height_le_of_spread (b : Board) (noFull : Board.fullRows standard b = ∅)
    {d : ℕ} (balance : ∀ i j : Fin 10, b.colCount i ≤ b.colCount j + d) (i : Fin 10) :
    b.colHeight i ≤ Board.holes standard b + b.colHoles i + d := by
  obtain ⟨j,hj,heq⟩ := Finset.exists_mem_eq_inf' (s := Finset.range standard.cols)
    ⟨0, Finset.mem_range.mpr standard.cols_pos⟩ b.colHeight
  change HoleyTopical.minColHeight standard b = b.colHeight j at heq
  have floor := HoleyTopical.minColHeight_le_holes_add_fullRows standard b
  rw [noFull, Finset.card_empty, Nat.add_zero, heq] at floor
  have spread := balance i ⟨j,Finset.mem_range.mp hj⟩
  change b.colCount i ≤ b.colCount j + d at spread
  have := ClearRate.colHeight_eq_colCount_add_colHoles b j
  have := ClearRate.colHeight_eq_colCount_add_colHoles b i
  omega

/-- A trace can only top out if some column exceeds this hole budget.
It also applies to the draw which actually fails. -/
theorem live_of_budget (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (n d : ℕ) (balance : ∀ i j : Fin 10,
      (state σ s n).board.colCount i ≤ (state σ s n).board.colCount j + d)
    (budget : ∀ i : Fin 10,
      Board.holes standard (state σ s n).board + (state σ s n).board.colHoles i + d ≤ 20) :
    ¬ (state σ s n).lost standard := by
  let b := (state σ s n).board
  have noFull : Board.fullRows standard b = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    exact fun r hr => ClearRate.adversarialTrace_board_no_full n r (Board.isFull_of_mem_fullRows hr)
  have wf := ClearRate.adversarialTrace_board_wf (GameState.init_board_wf standard)
    (valid_on_trace legal s hs) n
  apply (GameState.not_lost_iff_forall_row_lt _ _).2
  intro cell mem
  let i : Fin 10 := ⟨cell.1, wf cell mem⟩
  exact lt_of_lt_of_le (Board.lt_colHeight mem)
    ((height_le_of_spread b noFull balance i).trans (budget i))

theorem colHoles_le_holes (b : Board) (i : Fin 10) : b.colHoles i ≤ Board.holes standard b :=
  Finset.single_le_sum (f := b.colHoles) (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr i.isLt)

/-- On a legal stream, one enclosing pair of balanced bag boundaries and the
hole budget at draw n suffice. The Lean trace is total, so this estimate
also applies when investigating the first draw that could top out. -/
theorem live_between_boundaries (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (n : ℕ) (before : Balanced (state σ s (7*(n/7))).board)
    (after : Balanced (state σ s (7*(n/7+1))).board)
    (budget : ∀ i : Fin 10,
      Board.holes standard (state σ s n).board + (state σ s n).board.colHoles i ≤ 16) :
    ¬ (state σ s n).lost standard :=
  live_of_budget legal s hs n _ (spread_of_boundaries legal s hs n before after) fun i => by
    have := budget i
    omega

/-- A sufficient condition on a legal online solver for the unrestricted
standard game. The hypotheses are obligations on its actual traces. -/
theorem solves_of_boundary_budget (legal : ValidSolver standard σ)
    (balanced : ∀ s, LegalSequence s → ∀ b, Balanced (state σ s (7*b)).board)
    (budget : ∀ s, LegalSequence s → ∀ n (i : Fin 10),
      Board.holes standard (state σ s n).board + (state σ s n).board.colHoles i ≤ 16) :
    SolvesTetrisValid standard σ :=
  ⟨legal, fun s hs n => live_between_boundaries legal s hs n (balanced s hs _) (balanced s hs _) (budget s hs n)⟩

/-- Eight total holes suffice at any prefix of the example profile. -/
theorem live_of_eight (profile : PreservesProfile σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (n : ℕ) (holes : Board.holes standard (state σ s n).board ≤ 8) : ¬ (state σ s n).lost standard :=
  live_between_boundaries profile.1 s hs n (scheduled_balanced profile s hs _) (scheduled_balanced profile s hs _)
    fun i => by
      have := colHoles_le_holes (state σ s n).board i
      omega

/-- At a balanced five-bag boundary, exact balance gives two extra holes
of headroom. The moves and all earlier boundaries are unrestricted. -/
theorem boundary_live_of_ten (legal : ValidSolver standard σ) (s : ℕ → Piece) (hs : LegalSequence s)
    (k : ℕ) (balanced : Balanced (state σ s (35*k)).board)
    (holes : Board.holes standard (state σ s (35*k)).board ≤ 10) : ¬ (state σ s (35*k)).lost standard := by
  apply live_of_budget legal s hs (35*k) 0
  · intro i j
    have atCol (z : Fin 10) := (ClearRate.colDeliveredAdv_ledger (σ := σ) (s := s) z.isLt (35*k)).trans
      (uniform_of_balanced_cycle legal s hs k balanced z)
    have hi := atCol i
    have hj := atCol j
    change (state σ s (35*k)).board.colCount i + _ = _ at hi
    change (state σ s (35*k)).board.colCount j + _ = _ at hj
    omega
  · intro i
    have := colHoles_le_holes (state σ s (35*k)).board i
    omega

/-- The three-draw opening S, I, Z has no geometric choice in this
profile class. Equivalent rotation labels yield the same hard drop. -/
def opening : ℕ → Piece
  | 0 => .S
  | 1 => .I
  | 2 => .Z
  | 3 => .O
  | 4 => .T
  | 5 => .L
  | _ => .J

def stream (n : ℕ) := opening (n % 7)

theorem stream_legal : LegalSequence stream := BagCadence.periodic_stream_legal opening (by decide)

private theorem rigid_opening : ∀ t : Fin 3, ∀ a ∈ Placement.allValidFor standard (stream t),
    (∀ j : Fin 10, a.colProfile j = (placement 0 (stream t)).colProfile j) →
    a.col = (placement 0 (stream t)).col ∧ a.shapeUp = (placement 0 (stream t)).shapeUp := by decide

private theorem same_step {a b : Placement} (col : a.col = b.col) (shape : a.shapeUp = b.shapeUp)
    (board : Board) : a.applyStep standard board = b.applyStep standard board := by
  simp only [Placement.applyStep,Placement.place,Placement.dropped,Placement.cellsAt,
    Placement.dropOffset,col,shape]

private def openingBoard : ℕ → Board
  | 0 => ∅
  | n+1 => (placement 0 (stream n)).applyStep standard (openingBoard n)

private theorem opening_board (profile : PreservesProfile σ) (n : ℕ) (hn : n ≤ 3) :
    (state σ stream n).board = openingBoard n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    let g := state σ stream n
    let a := σ g (stream n)
    have mem := drawn (σ := σ) stream stream_legal n
    have valid := profile.1 g _ mem
    have phase0 : phase g = 0 := (phase_on_trace profile.1 stream stream_legal n).trans (by
      rw [show n / 7 = 0 by omega]; rfl)
    obtain ⟨col,shape⟩ := rigid_opening ⟨n,by omega⟩ a
      ((Placement.mem_allValidFor _ _ _).2 valid) (fun j => (profile.2 g _ mem j).trans (by rw [phase0]))
    change (adversarialStep standard g (stream n) a).board = _
    rw [adversarialStep_board,Placement.eta_of_piece_eq valid.1]
    change a.applyStep standard g.board = (placement 0 (stream n)).applyStep standard (openingBoard n)
    exact (same_step col shape _).trans (congrArg (fun b => (placement 0 (stream n)).applyStep standard b) (ih (by omega)))

/-- One legal opening forces exactly nine holes for *every* solver in
the balanced class. This refutes a uniform eight-hole strategy in the class
even though more precise headroom budgets can still hold on this board. -/
theorem nine_holes_forced (profile : PreservesProfile σ) :
    Board.holes standard (state σ stream 3).board = 9 := by
  rw [opening_board profile 3 (by decide)]
  decide

/-- On this opening the combined budget actually holds: total holes are
nine and the worst single column has three. The exact guard therefore
accepts a reachable state that an eight-hole cutoff discards. -/
theorem opening_budget (profile : PreservesProfile σ) :
    ∀ i : Fin 10, Board.holes standard (state σ stream 3).board + (state σ stream 3).board.colHoles i ≤ 12 := by
  rw [opening_board profile 3 (by decide)]
  decide

end Tetris.FirstLossProfile
