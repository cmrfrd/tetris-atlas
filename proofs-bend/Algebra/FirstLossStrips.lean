import Proofs.Safety.HeadroomIterate
import Proofs.Safety.BagBlock
import Proofs.Safety.AdversarialRate

/-!
# A five-bag zero window from four disjoint strips

This rule chooses a fixed placement from the visible piece. It uses the existing
Lean hard drop, clear and loss definitions. A prefix of any five legal bags
charges at most twenty rows to any strip, even when no rows clear. Unequal
column deposits give a loss deadline of draw 47. FirstLossStripParity.lean
sharpens this deadline to an exact first loss on draw 36.
-/

namespace Tetris.FirstLossStrips

open BagBurst

def start : Piece → ℕ
  | .O | .T => 0
  | .S | .Z => 3
  | .L | .J => 6
  | .I => 9

def rotation : Piece → Rotation
  | .I => 1
  | _ => 0

def width : Piece → ℕ
  | .I => 1
  | _ => 3

def rise : Piece → ℕ
  | .I => 4
  | _ => 2

def place (p : Piece) : Placement := ⟨p, rotation p, start p⟩

def owner (j : ℕ) : ℕ := if j < 3 then 0 else if j < 6 then 3 else if j < 9 then 6 else 9

theorem footprint : ∀ p : Piece, ∀ c ∈ p.shapeUp (rotation p), c.1 < width p ∧ c.2 < rise p := by
  decide

theorem in_strip (p : Piece) (j : ℕ) (lo : start p ≤ j) (hi : j < start p + width p) :
    owner j = start p ∧ j < GameConfig.standard.cols := by
  cases p <;> simp only [owner, start, width, GameConfig.standard_cols] at * <;>
    split_ifs <;> constructor <;> omega

theorem legal (p : Piece) : (place p).piece = p ∧
    ∀ c ∈ (place p).shapeUp, (place p).col + c.1 < GameConfig.standard.cols := by
  refine ⟨rfl, fun c hc => ?_⟩
  apply (in_strip p _ (Nat.le_add_right _ _) _).2
  exact Nat.add_lt_add_left (footprint p c hc).1 _

/-- Exact sum of the allowed height increases in one strip. -/
def cost (s : ℕ) (p : Piece) : ℕ := if start p = s then rise p else 0

def budget (s : ℕ) (word : List Piece) : ℕ := (word.map (cost s)).sum

def board (word : List Piece) : Board :=
  word.foldl (fun b p => (place p).applyStep GameConfig.standard b) ∅

theorem step {b : Board} {H : ℕ → ℕ} (p : Piece)
    (before : ∀ q ∈ b, q.2 < H (owner q.1)) :
    ∀ q ∈ (place p).applyStep GameConfig.standard b,
      q.2 < H (owner q.1) + cost (owner q.1) p := by
  intro q hq
  rcases applyStep_group_bound' (H := H (start p)) (c₀ := start p) (w := width p) (h := rise p)
    (fun c hc => (footprint p c hc).1) (fun c hc => (footprint p c hc).2)
    (fun z hz lo hi => by simpa [(in_strip p _ lo hi).1] using before z hz) hq with
    ⟨z, hz, same, down⟩ | ⟨lo, hi, bound⟩
  · have old := before z hz
    rw [same]
    exact down.trans_lt (old.trans_le (Nat.le_add_right _ _))
  · simpa [(in_strip p _ lo hi).1, cost] using bound

theorem row_lt_budget (word : List Piece) : ∀ q ∈ board word, q.2 < budget (owner q.1) word := by
  induction word using List.reverseRecOn with
  | nil => simp [board]
  | append_singleton word p ih =>
    intro q hq
    have one := step (H := fun s => budget s word) p ih q (by simpa [board] using hq)
    simpa [budget] using one

theorem one_bag (b : List Piece) (full : IsBagOrder b) (j : ℕ) : budget (owner j) b = 4 := by
  unfold budget
  rw [(full.map (cost (owner j))).sum_eq]
  unfold owner
  split_ifs <;> decide

theorem many_bags (bags : List (List Piece)) (full : ∀ b ∈ bags, IsBagOrder b) (j : ℕ) :
    budget (owner j) bags.flatten = 4 * bags.length := by
  induction bags with
  | nil => rfl
  | cons b rest ih =>
    have hb := one_bag b (full b (by simp)) j
    have hr := ih (fun t ht => full t (by simp [ht]))
    simp only [List.flatten_cons, budget, List.map_append, List.sum_append] at hb hr ⊢
    rw [hb, hr, List.length_cons]
    omega

/-- A certificate for *every placement prefix*, even if an order puts both
members of a strip's pair first. The rule works on all such prefixes
simultaneously, including across bag refills. -/
theorem five_bags (bags : List (List Piece)) (full : ∀ b ∈ bags, IsBagOrder b)
    (count : bags.length ≤ 5) (word tail : List Piece) (ordered : word ++ tail = bags.flatten) :
    ¬ Board.isLost GameConfig.standard (board word) := by
  apply (Board.not_isLost_iff_forall_row_lt _ _).2
  intro q hq
  have h := row_lt_budget word q hq
  have total := many_bags bags full q.1
  rw [← ordered] at total
  simp only [budget, List.map_append, List.sum_append] at h total
  change q.2 < 20
  omega

/-- The same board, obtained directly from the project's online adversarial
runner with its normal bag transitions. -/
def policy : Solver GameConfig.standard := fun _ p => place p

theorem valid_policy : ValidSolver GameConfig.standard policy := fun _ p _ => legal p

theorem trace_board (s : ℕ → Piece) (n : ℕ) :
    (adversarialTrace GameConfig.standard policy s GameState.init n).board =
      board ((List.range n).map s) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [adversarialTrace_succ, adversarialStep_board, ih, List.range_succ, List.map_append]
    simp [policy, board, place]

theorem legal_stream_thirty_five (s : ℕ → Piece) (hs : LegalSequence s)
    (n : ℕ) (depth : n ≤ 35) :
    ¬ (adversarialTrace GameConfig.standard policy s GameState.init n).lost GameConfig.standard := by
  rw [GameState.not_lost_iff_not_board_isLost, trace_board]
  let bags := (List.range 5).map (bagBlock s)
  have complete : ∀ b ∈ bags, IsBagOrder b := by
    intro b hb
    obtain ⟨m, _, rfl⟩ := List.mem_map.mp hb
    exact isBagOrder_of_legal_block hs m
  have flatten : bags.flatten = (List.range 35).map s := by
    rfl
  apply five_bags bags complete (by simp [bags]) _ (((List.range 35).drop n).map s)
  rw [flatten, ← List.map_append]
  congr 1
  have t : (List.range 35).take n = List.range n := by simp [List.take_range, depth]
  rw [← t, List.take_append_drop]

/-- The actual skyline budget is only an upper bound on growth. The
column ledger provides the opposite obstruction, even with all clears. -/
def cells (j : ℕ) (word : List Piece) : ℕ := (word.map (fun p => (place p).colProfile j)).sum

theorem delivered (s : ℕ → Piece) (j n : ℕ) :
    ClearRate.colDeliveredAdv policy s j n = cells j ((List.range n).map s) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [ClearRate.colDeliveredAdv_succ, ih, List.range_succ]
    simp [cells,policy,place]

theorem cells_bags (bags : List (List Piece)) (full : ∀ b ∈ bags, IsBagOrder b) (j : ℕ) :
    cells j bags.flatten = cells j BagBurst.bag * bags.length := by
  induction bags with
  | nil => simp [cells]
  | cons b rest ih =>
    have hb : cells j b = cells j BagBurst.bag :=
      ((full b (by simp)).map (fun p => (place p).colProfile j)).sum_eq
    have hr := ih (fun t ht => full t (by simp [ht]))
    simp only [List.flatten_cons, List.length_cons, cells, List.map_append, List.sum_append] at hb hr ⊢
    rw [hb,hr,Nat.mul_succ,Nat.add_comm]

theorem strip_intake : cells 1 BagBurst.bag = 4 ∧ cells 2 BagBurst.bag = 1 := by decide

theorem seven_bags_delivered (s : ℕ → Piece) (hs : LegalSequence s) (j : ℕ) :
    ClearRate.colDeliveredAdv policy s j 49 = cells j BagBurst.bag * 7 := by
  let bags := (List.range 7).map (bagBlock s)
  have full : ∀ b ∈ bags, IsBagOrder b := by
    intro b hb
    obtain ⟨m, _, rfl⟩ := List.mem_map.mp hb
    exact isBagOrder_of_legal_block hs m
  have words : bags.flatten = (List.range 49).map s := by rfl
  rw [delivered, ← words, cells_bags _ full]
  simp [bags]

/-- Columns 1, 4 and 9 each receive four cells per bag, in disjoint strips.
Any two unplayed pieces leave at least one of these columns untouched. -/
theorem untouched_column : ∀ p q : Piece, ∃ j : Fin 10,
    cells j BagBurst.bag = 4 ∧ (place p).colProfile j = 0 ∧ (place q).colProfile j = 0 := by
  decide

/-- By draw 47 at least one fast-filling column has received all 28 of
its seven-bag cells. Column 2 has received at most seven. The two
unplayed pieces are used only in the proof of the bound. -/
theorem legal_stream_loses_by_forty_seven (s : ℕ → Piece) (hs : LegalSequence s) :
    (adversarialTrace GameConfig.standard policy s GameState.init 47).lost GameConfig.standard := by
  by_contra live
  obtain ⟨j,fast,hp,hq⟩ := untouched_column (s 47) (s 48)
  have whole := seven_bags_delivered s hs j
  rw [fast] at whole
  have step (n : ℕ) : ClearRate.colDeliveredAdv policy s j (n+1) =
      ClearRate.colDeliveredAdv policy s j n + (place (s n)).colProfile j := by
    rfl
  rw [show 49 = 48+1 by decide, step 48, hq, show 48 = 47+1 by decide, step 47, hp] at whole
  have slow := seven_bags_delivered s hs 2
  rw [strip_intake.2] at slow
  have mono := ClearRate.colDeliveredAdv_mono policy s 2 (show 47 ≤ 49 by decide)
  obtain ⟨_,hi⟩ := ClearRate.adversary_column_load_bracket j.isLt live
  obtain ⟨lo,_⟩ := ClearRate.adversary_column_load_bracket (j := 2) (by decide) live
  omega

/-- The first failure time on the actual trace. -/
noncomputable def firstLoss (s : ℕ → Piece) (hs : LegalSequence s) : ℕ := by
  classical
  exact Nat.find (show ∃ n, (adversarialTrace GameConfig.standard policy s GameState.init n).lost
    GameConfig.standard from ⟨47, legal_stream_loses_by_forty_seven s hs⟩)

theorem firstLoss_spec (s : ℕ → Piece) (hs : LegalSequence s) :
    (adversarialTrace GameConfig.standard policy s GameState.init (firstLoss s hs)).lost
      GameConfig.standard ∧
    ∀ i < firstLoss s hs,
      ¬ (adversarialTrace GameConfig.standard policy s GameState.init i).lost GameConfig.standard := by
  classical
  unfold firstLoss
  exact ⟨Nat.find_spec (p := fun n => (adversarialTrace GameConfig.standard policy s GameState.init n).lost GameConfig.standard) _, fun _ hi => Nat.find_min _ hi⟩

theorem firstLoss_window (s : ℕ → Piece) (hs : LegalSequence s) :
    36 ≤ firstLoss s hs ∧ firstLoss s hs ≤ 47 := by
  classical
  constructor
  · by_contra! h
    exact legal_stream_thirty_five s hs _ (by omega) (firstLoss_spec s hs).1
  · exact Nat.find_min' _ (legal_stream_loses_by_forty_seven s hs)

/-- A uniformly chosen seven-bag prefix is seven independent permutations.
How the stream continues after the prefix is immaterial by the loss bound.
Repeating that prefix gives a total legal input to the existing game runner. -/
abbrev SevenBags := Fin 7 → (Fin 7 ↪ Piece)

def stream (w : SevenBags) (n : ℕ) : Piece :=
  w ⟨(n / 7) % 7, Nat.mod_lt _ (by decide)⟩ ⟨n % 7, Nat.mod_lt _ (by decide)⟩

theorem stream_legal (w : SevenBags) : LegalSequence (stream w) := by
  apply (BagCadence.legalSequenceFrom_iff_block_injective _).2
  intro b i hi j hj ne
  have at_slot (k : ℕ) (hk : k < 7) :
      stream w (7*b+k) = w ⟨b % 7, Nat.mod_lt _ (by decide)⟩ ⟨k,hk⟩ := by
    unfold stream
    congr 2 <;> first | omega | (apply Fin.ext; dsimp; omega)
  rw [at_slot _ hi, at_slot _ hj]
  exact fun eq => ne (congrArg Fin.val ((w _).injective eq))

/-- Agreement on the first 47 reveals suffices for agreement on the first
loss, regardless of the continuation of either stream. -/
theorem firstLoss_congr {s t : ℕ → Piece} (hs : LegalSequence s) (ht : LegalSequence t)
    (agree : ∀ k < 47, s k = t k) : firstLoss s hs = firstLoss t ht := by
  have same (n : ℕ) (hn : n ≤ 47) :=
    adversarialTrace_congr GameConfig.standard policy s t GameState.init n
      (fun k hk => agree k (lt_of_lt_of_le hk hn))
  rcases lt_trichotomy (firstLoss s hs) (firstLoss t ht) with lt | eq | gt
  · have h := (firstLoss_spec s hs).1
    rw [same _ (firstLoss_window s hs).2] at h
    exact False.elim ((firstLoss_spec t ht).2 _ lt h)
  · exact eq
  · have h := (firstLoss_spec t ht).1
    rw [← same _ (firstLoss_window t ht).2] at h
    exact False.elim ((firstLoss_spec s hs).2 _ gt h)

noncomputable def lossTime (w : SevenBags) := firstLoss (stream w) (stream_legal w)

/-- Exact Taylor coefficient on draw n, under independent uniform bags.
Counts use one common denominator because every game has ended before the seventh bag ends. -/
noncomputable def probability (n : ℕ) : ℚ := by
  classical
  exact ((Finset.univ.filter (fun w : SevenBags => lossTime w = n)).card : ℚ) /
    Fintype.card SevenBags

theorem sample_count : Fintype.card SevenBags = 5040 ^ 7 := by
  rw [Fintype.card_fun, BagCadence.card_block_patterns, Fintype.card_fin]

theorem probability_outside (n : ℕ) (outside : n < 36 ∨ 47 < n) : probability n = 0 := by
  classical
  have no_hit (w : SevenBags) : lossTime w ≠ n := by
    have bounds := firstLoss_window (stream w) (stream_legal w)
    change 36 ≤ lossTime w ∧ lossTime w ≤ 47 at bounds
    omega
  simp [probability, no_hit]

theorem probability_total : ∑ n ∈ Finset.Icc 36 47, probability n = 1 := by
  classical
  have counts := Finset.card_eq_sum_card_fiberwise
    (s := (Finset.univ : Finset SevenBags)) (t := Finset.Icc 36 47) (f := lossTime)
    (fun w _ => Finset.mem_Icc.mpr (firstLoss_window (stream w) (stream_legal w)))
  unfold probability
  rw [← Finset.sum_div, ← Nat.cast_sum, ← counts, Finset.card_univ, sample_count]
  norm_num

/-- Every possible opening has its correct mass in the finite formula:
extract its seven actual permutations and extend that prefix periodically. -/
def opening (s : ℕ → Piece) (hs : LegalSequence s) : SevenBags := fun b =>
  ⟨fun j => s (7 * b.val + j.val), fun {i j} h => Fin.ext (by
    by_contra ne
    exact (BagCadence.legalSequenceFrom_iff_block_injective s).mp hs b i i.isLt j j.isLt ne h)⟩

theorem opening_agrees (s : ℕ → Piece) (hs : LegalSequence s) (k : ℕ) (hk : k < 49) :
    stream (opening s hs) k = s k := by
  change s (7 * ((k / 7) % 7) + k % 7) = s k
  congr 1
  rw [Nat.mod_eq_of_lt (show k / 7 < 7 by omega)]
  omega

theorem opening_lossTime (s : ℕ → Piece) (hs : LegalSequence s) :
    lossTime (opening s hs) = firstLoss s hs :=
  firstLoss_congr _ hs (fun k hk => opening_agrees s hs k (by omega))

/-- The piece-scale homogeneous recurrence used by FirstLossClasses, indexed
from offset zero (loss on the first draw). -/
def HasOrder (a : ℕ → ℚ) (d : ℕ) : Prop :=
  ∃ weights : ℕ → ℚ, ∀ n, a (n+d) = ∑ j ∈ Finset.range d, weights j * a (n+j)

/-- The smallest order of a nonzero finitely supported sequence is exactly
one past its last nonzero offset. The first nonzero weight would otherwise
produce a nonzero output *after* the end of the sequence. -/
theorem finite_support_order (a : ℕ → ℚ) (last : ℕ) (active : a last ≠ 0)
    (tail_zero : ∀ i, last < i → a i = 0) (d : ℕ) : HasOrder a d ↔ last < d := by
  classical
  constructor
  · rintro ⟨w, h⟩
    by_contra! small
    by_cases used : ∃ j, j < d ∧ w j ≠ 0
    · let j := Nat.find used
      have ⟨jd, wj⟩ := Nat.find_spec used
      let n := last - j
      have at_last : n+j = last := by dsimp [n,j]; omega
      have later : last < n+d := by dsimp [n,j]; omega
      have eq := h n
      rw [tail_zero _ later, Finset.sum_eq_single j] at eq
      · rw [at_last] at eq
        exact (mul_ne_zero wj active) eq.symm
      · intro i hi different
        rcases lt_or_gt_of_ne different with early | late
        · have unused := Nat.find_min used early
          have zero : w i = 0 := by simpa [Finset.mem_range.mp hi] using unused
          rw [zero,zero_mul]
        · rw [tail_zero _ (by omega), mul_zero]
      · exact fun hmem => False.elim (hmem (Finset.mem_range.mpr jd))
    · push Not at used
      have eq := h (last-d)
      rw [Nat.sub_add_cancel small] at eq
      exact active (eq.trans (Finset.sum_eq_zero (fun j hj =>
        by rw [used j (Finset.mem_range.mp hj), zero_mul])))
  · intro larger
    exact ⟨fun _ => 0, fun n => by rw [tail_zero _ (by omega)]; simp⟩

/-- The Taylor coefficients have unit total mass, finite support, and a sharp
recurrence order between 36 and 47. Its value is the latest first loss with
positive mass. -/
theorem strip_recurrence_order : ∃ m ∈ Finset.Icc 36 47, probability m ≠ 0 ∧
    (∀ n, m < n → probability n = 0) ∧ ∀ d, HasOrder (fun i => probability (i+1)) d ↔ m ≤ d := by
  classical
  let support := (Finset.Icc 36 47).filter (fun n => probability n ≠ 0)
  have nonempty : support.Nonempty := by
    by_contra! empty
    have zero (n : ℕ) (hn : n ∈ Finset.Icc 36 47) : probability n = 0 := by
      by_contra h
      have member : n ∈ support := Finset.mem_filter.mpr ⟨hn,h⟩
      simp [empty] at member
    have total := probability_total
    rw [Finset.sum_eq_zero zero] at total
    norm_num at total
  let m := support.max' nonempty
  have mem := Finset.mem_filter.mp (support.max'_mem nonempty)
  have lo := (Finset.mem_Icc.mp mem.1).1
  have hi := (Finset.mem_Icc.mp mem.1).2
  have end_at : m-1+1 = m := by change 36 ≤ m at lo; omega
  have tail_zero (n : ℕ) (later : m < n) : probability n = 0 := by
    by_cases inside : n ∈ Finset.Icc 36 47
    · by_contra nonzero
      exact (Nat.not_le_of_lt later) (support.le_max' n (Finset.mem_filter.mpr ⟨inside,nonzero⟩))
    · apply probability_outside
      simp only [Finset.mem_Icc] at inside
      omega
  refine ⟨m, mem.1, mem.2, tail_zero, fun d => ?_⟩
  rw [finite_support_order (fun i => probability (i+1)) (m-1)
    (by simpa only [end_at] using mem.2) (fun i hi => tail_zero _ (by omega))]
  omega

/-- Combine the probabilities of failing on any draw of a block. Index zero
is the first block, as it is for the recurrence on piece offsets. -/
def block (a : ℕ → ℚ) (width n : ℕ) : ℚ :=
  ∑ j ∈ Finset.range width, a (n*width+j)

/-- Under nonnegative coefficients there is no cancellation inside the last
occupied block. Passing to blocks divides the final offset by the block
width, with integer rounding down. This is an exact minimum-order formula. -/
theorem block_order_iff (a : ℕ → ℚ) (nonneg : ∀ i, 0 ≤ a i) (last width : ℕ)
    (positive : 0 < width) (active : a last ≠ 0) (tail_zero : ∀ i, last < i → a i = 0)
    (d : ℕ) : HasOrder (block a width) d ↔ last / width < d := by
  apply finite_support_order
  · have term := Finset.single_le_sum (f := fun j => a (last / width * width+j))
      (fun j _ => nonneg _) (Finset.mem_range.mpr (Nat.mod_lt last positive))
    change a (last / width * width + last % width) ≤ block a width (last / width) at term
    rw [Nat.div_add_mod' last width] at term
    exact (lt_of_lt_of_le (lt_of_le_of_ne (nonneg last) (Ne.symm active)) term).ne'
  · intro i hi
    have smaller : last < i*width := (Nat.div_lt_iff_lt_mul positive).mp hi
    exact Finset.sum_eq_zero fun j _ => tail_zero _ (lt_of_lt_of_le smaller (Nat.le_add_right _ _))

theorem probability_nonnegative (n : ℕ) : 0 ≤ probability n := by
  unfold probability
  exact div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)

/-- The same losing rule needs 36–47 preceding piece coefficients and
only 6–7 preceding bag coefficients. The numerical relation between
the two minimum orders is exact even without enumerating a single bag. -/
theorem strip_bag_order : ∃ m ∈ Finset.Icc 36 47,
    (∀ d, HasOrder (fun i => probability (i+1)) d ↔ m ≤ d) ∧
    (∀ d, HasOrder (block (fun i => probability (i+1)) 7) d ↔ (m-1)/7 < d) ∧
    (m-1)/7+1 ∈ Finset.Icc 6 7 := by
  obtain ⟨m,hm,active,tail_zero,order⟩ := strip_recurrence_order
  have bounds := Finset.mem_Icc.mp hm
  have at_m : m-1+1 = m := by omega
  refine ⟨m,hm,order,fun d => ?_,Finset.mem_Icc.mpr (by omega)⟩
  exact block_order_iff (fun i => probability (i+1)) (fun i => probability_nonnegative _) (m-1) 7
    (by decide) (by simpa only [at_m] using active) (fun i hi => tail_zero _ (by omega)) d

end Tetris.FirstLossStrips
