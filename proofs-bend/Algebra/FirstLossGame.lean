import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Powerset
import Mathlib.Order.Interval.Set.Nat
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Data.Finset.Max

/-!
# Choosing a single policy in the first-loss game

A state is a live board and its bag before the draw. Each member of
`turns x` is a visible turn the adversary can reveal. The outcome of a move
depends only on that turn. Thus two hidden histories presenting the same
turn necessarily receive the same move, even when a deeper horizon would
suggest a different tie-break. A failed placement has outcome `none`.
-/

namespace FirstLossGame

variable {State Turn Move : Type*} (turns : State → Set Turn)
  (moves : Turn → Set Move) (play : Turn → Move → Option State)

/-- Every visible draw permits a move into the target. -/
def predecessor (target : Set State) : Set State :=
  {x | ∀ t ∈ turns x, ∃ a ∈ moves t, ∃ y ∈ target, play t a = some y}

/-- The player may use the remaining horizon in each finite problem. -/
def viable : ℕ → Set State
  | 0 => Set.univ
  | n+1 => predecessor turns moves play (viable n)

/-- The given fixed policy survives every adversarial reveal through n draws. -/
def survives (policy : Turn → Move) : ℕ → Set State
  | 0 => Set.univ
  | n+1 => {x | ∀ t ∈ turns x, policy t ∈ moves t ∧
      ∃ y ∈ survives policy n, play t (policy t) = some y}

theorem viable_antitone : Antitone (viable turns moves play) := by
  apply antitone_nat_of_succ_le
  intro n
  induction n with
  | zero => exact Set.subset_univ _
  | succ n ih =>
    intro x hx t ht
    obtain ⟨a, ha, y, hy, h⟩ := hx t ht
    exact ⟨a, ha, y, ih hy, h⟩

/-- Any policy surviving a horizon witnesses finite viability there. -/
theorem survives_subset (policy : Turn → Move) (n : ℕ) :
    survives turns moves play policy n ⊆ viable turns moves play n := by
  induction n with
  | zero => exact fun _ h => h
  | succ n ih =>
    intro x hx t ht
    obtain ⟨ha, y, hy, h⟩ := hx t ht
    exact ⟨policy t, ha, y, ih hy, h⟩

/-- An inductive region supplies one turn-only selector shared by every
starting state, every legal reveal and every horizon. -/
theorem policy_of_postfixed [Nonempty Move] (K : Set State)
    (closed : K ⊆ predecessor turns moves play K) :
    ∃ policy : Turn → Move, ∀ n, K ⊆ survives turns moves play policy n := by
  classical
  let good (t : Turn) (a : Move) := a ∈ moves t ∧ ∃ y ∈ K, play t a = some y
  let pick (t : Turn) := if h : ∃ a, good t a then h.choose else Classical.arbitrary Move
  have keeps (x : State) (hx : x ∈ K) (t : Turn) (ht : t ∈ turns x) : good t (pick t) := by
    have existsGood : ∃ a, good t a := closed hx t ht
    simpa [pick, existsGood] using existsGood.choose_spec
  refine ⟨pick, ?_⟩
  intro n
  induction n with
  | zero => exact Set.subset_univ _
  | succ n ih =>
    intro x hx t ht
    obtain ⟨ha, y, hy, h⟩ := keeps x hx t ht
    exact ⟨ha, y, ih hy, h⟩

/-- At most one strict deletion per state is necessary. The proof counts
abstract sets. It never constructs the state space or a transition matrix. -/
theorem finite_stabilization [Fintype State] :
    viable turns moves play (Fintype.card State) =
      viable turns moves play (Fintype.card State + 1) := by
  classical
  let V := viable turns moves play
  let N := Fintype.card State
  have mono := viable_antitone turns moves play
  have fix (n k : ℕ) (same : V n = V (n+1)) : V (n+k) = V (n+k+1) := by
    induction k with
    | zero => simpa using same
    | succ k ih =>
      exact congrArg (predecessor turns moves play) ih
  change V N = V (N+1)
  by_contra different
  have strict (n : ℕ) (hn : n ≤ N) : V (n+1) ⊂ V n := by
    apply ssubset_of_subset_of_ne (mono (Nat.le_succ n))
    intro eq
    have e := fix n (N-n) eq.symm
    rw [Nat.add_sub_of_le hn] at e
    exact different e
  have lower (n : ℕ) (hn : n ≤ N+1) : (V n).toFinset.card + n ≤ N := by
    induction n with
    | zero => simpa [N] using Finset.card_le_univ (V 0).toFinset
    | succ n ih =>
      have small := ih (by omega)
      have dec := Finset.card_lt_card (Set.toFinset_ssubset_toFinset.mpr (strict n (by omega)))
      omega
  have impossible := lower (N+1) (le_refl _)
  omega

/-- Even if the finite-horizon solver may change its decisions with each
horizon, at the cardinality cutoff a single stationary visible-turn policy
works on the entire surviving region. -/
theorem one_policy_at_cutoff [Fintype State] [Nonempty Move] :
    ∃ policy : Turn → Move, ∀ x,
      x ∈ viable turns moves play (Fintype.card State) ↔
        ∀ n, x ∈ survives turns moves play policy n := by
  let K := viable turns moves play (Fintype.card State)
  have closed : K ⊆ predecessor turns moves play K :=
    (finite_stabilization turns moves play).subset
  obtain ⟨policy, keeps⟩ := policy_of_postfixed turns moves play K closed
  refine ⟨policy, fun x => ⟨fun hx n => keeps n hx, fun h => ?_⟩⟩
  exact survives_subset turns moves play policy _ (h _)

section Probability

variable (slots : State → Finset Turn) (decisions : Turn → Finset Move)
  (denom : ∀ x, (slots x).Nonempty) (menu : ∀ t, (decisions t).Nonempty)

/-- Each rejected placement loses immediately. A successful move incurs the
child's remaining-horizon risk. The player minimizes after the reveal. -/
def risk : ℕ → State → ℚ
  | 0, _ => 0
  | n+1, x =>
      (∑ t ∈ slots x, (decisions t).inf' (menu t)
        (fun a => (play t a).elim 1 (risk n))) / (slots x).card

omit denom in
theorem risk_nonneg (n : ℕ) (x : State) : 0 ≤ risk play slots decisions menu n x := by
  induction n generalizing x with
  | zero => exact le_rfl
  | succ n ih =>
    apply div_nonneg _ (Nat.cast_nonneg _)
    apply Finset.sum_nonneg
    intro t _
    apply Finset.le_inf'
    intro a ha
    cases h : play t a with
    | none => simp
    | some y => exact ih y

include denom

/-- Exact zero expected optimal loss under full-support draws has the same
finite winning region as the universal adversary. Draws can be dependent
through the bag encoded in the state. -/
theorem risk_zero_iff (n : ℕ) (x : State) :
    risk play slots decisions menu n x = 0 ↔
      x ∈ viable (fun y => ↑(slots y)) (fun t => ↑(decisions t)) play n := by
  induction n generalizing x with
  | zero => exact ⟨fun _ => Set.mem_univ _, fun _ => rfl⟩
  | succ n ih =>
    let cost (t : Turn) (a : Move) := (play t a).elim (1 : ℚ) (risk play slots decisions menu n)
    have pos (t a) : 0 ≤ cost t a := by
      cases h : play t a with
      | none => simp [cost, h]
      | some y => simpa [cost,h] using risk_nonneg play slots decisions menu n y
    have opt (t : Turn) : 0 ≤ (decisions t).inf' (menu t) (cost t) :=
      Finset.le_inf' _ _ fun a _ => pos t a
    have den : ((slots x).card : ℚ) ≠ 0 := by exact_mod_cast (Finset.card_pos.mpr (denom x)).ne'
    change (∑ t ∈ slots x, (decisions t).inf' (menu t) (cost t)) / (slots x).card = 0 ↔ _
    rw [div_eq_zero_iff, or_iff_left den, Finset.sum_eq_zero_iff_of_nonneg (fun t _ => opt t)]
    constructor
    · intro zero t ht
      obtain ⟨a, ha, best⟩ := Finset.exists_mem_eq_inf' (menu t) (cost t)
      have ca : cost t a = 0 := best.symm.trans (zero t ht)
      cases h : play t a with
      | none => simp [cost,h] at ca
      | some y => exact ⟨a, ha, y, (ih y).mp (by simpa [cost,h] using ca), h⟩
    · intro hx t ht
      obtain ⟨a, ha, y, hy, h⟩ := hx t ht
      have ca : cost t a = 0 := by simp [cost,h,(ih y).mpr hy]
      exact le_antisymm (ca ▸ Finset.inf'_le (cost t) ha) (opt t)

/-- A single scalar zero test at the cardinality horizon characterizes
whether a stationary visible-turn policy exists. This condition also
chooses the same policy simultaneously for all zero-risk states. -/
theorem universal_zero_test [Fintype State] [Nonempty Move] :
    ∃ policy : Turn → Move, ∀ x,
      risk play slots decisions menu (Fintype.card State) x = 0 ↔
        ∀ n, x ∈ survives (fun y => ↑(slots y)) (fun t => ↑(decisions t)) play policy n := by
  obtain ⟨policy,h⟩ := one_policy_at_cutoff (fun y => ↑(slots y)) (fun t => ↑(decisions t)) play
  exact ⟨policy, fun x => (risk_zero_iff play slots decisions denom menu _ x).trans (h x)⟩

omit denom in
/-- The best full-support loss risk can only rise with the horizon. -/
theorem risk_monotone (x : State) : Monotone (fun n => risk play slots decisions menu n x) := by
  apply monotone_nat_of_le_succ
  intro n
  induction n generalizing x with
  | zero => exact risk_nonneg play slots decisions menu 1 x
  | succ n ih =>
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    apply Finset.sum_le_sum
    intro t ht
    apply Finset.le_inf'
    intro a ha
    apply (Finset.inf'_le (fun a => (play t a).elim (1 : ℚ) (risk play slots decisions menu n)) ha).trans
    cases h : play t a with
    | none => simp
    | some y => exact ih y

omit denom in
/-- All achievable risks lie in the closed unit interval. The input may
visit the same state indefinitely. This bound applies at every horizon. -/
theorem risk_le_one (n : ℕ) (x : State) : risk play slots decisions menu n x ≤ 1 := by
  induction n generalizing x with
  | zero => change (0 : ℚ) ≤ 1; exact zero_le_one
  | succ n ih =>
    cases h : (slots x).card with
    | zero => simp [risk,h]
    | succ k =>
      have den : 0 < ((slots x).card : ℚ) := by exact_mod_cast (show 0 < (slots x).card by omega)
      apply (div_le_iff₀ den).mpr
      rw [one_mul]
      calc
        _ ≤ ∑ _t ∈ slots x, (1 : ℚ) := by
          apply Finset.sum_le_sum
          intro t _
          obtain ⟨a,ha⟩ := menu t
          apply (Finset.inf'_le _ ha).trans
          cases hv : play t a with
          | none => simp
          | some y => exact ih y
        _ = _ := by simp

/-- One adversarially losing finite horizon forces strictly positive
optimal risk there and at every larger horizon. -/
theorem positive_from_defeat {n : ℕ} {x : State}
    (lost : x ∉ viable (fun y => ↑(slots y)) (fun t => ↑(decisions t)) play n)
    (m : ℕ) (hm : n ≤ m) : 0 < risk play slots decisions menu m x := by
  have nz := (risk_zero_iff play slots decisions denom menu n x).not.mpr lost
  exact (lt_of_le_of_ne (risk_nonneg play slots decisions menu n x) (Ne.symm nz)).trans_le
    (risk_monotone play slots decisions menu x hm)

/-- For a complete set of legal reveals at each state, the smallest nonzero
risk has a finite lower bound. With at most B equiprobable legal reveals,
one failing branch by depth n has mass at least B^(-n), even after
minimization over all placement choices. -/
theorem risk_gap (B : ℕ) (atLeastOne : 0 < B) (degree : ∀ x, (slots x).card ≤ B)
    (n : ℕ) (x : State) :
    risk play slots decisions menu n x = 0 ∨
      (1 : ℚ) / (B : ℚ)^n ≤ risk play slots decisions menu n x := by
  induction n generalizing x with
  | zero => exact Or.inl rfl
  | succ n ih =>
    let cost (t : Turn) (a : Move) := (play t a).elim (1 : ℚ) (risk play slots decisions menu n)
    let best (t : Turn) := (decisions t).inf' (menu t) (cost t)
    have costNonneg (t a) : 0 ≤ cost t a := by
      cases h : play t a with
      | none => simp [cost,h]
      | some y => simpa [cost,h] using risk_nonneg play slots decisions menu n y
    have bestNonneg (t : Turn) : 0 ≤ best t := Finset.le_inf' _ _ fun a _ => costNonneg t a
    change (∑ t ∈ slots x, best t) / (slots x).card = 0 ∨ _
    by_cases allZero : ∀ t ∈ slots x, best t = 0
    · exact Or.inl (by rw [Finset.sum_eq_zero allZero,zero_div])
    · right
      push Not at allZero
      obtain ⟨t, ht, nz⟩ := allZero
      obtain ⟨a, ha, attained⟩ := Finset.exists_mem_eq_inf' (menu t) (cost t)
      have chosen : best t = cost t a := attained
      have lower : (1 : ℚ) / (B : ℚ)^n ≤ best t := by
        rw [chosen]
        cases act : play t a with
        | none =>
          have oneB : (1 : ℚ) ≤ B := by exact_mod_cast atLeastOne
          simpa [cost,act] using ((div_le_one₀ (pow_pos (by exact_mod_cast atLeastOne : (0:ℚ) < B) n)).mpr
            (one_le_pow₀ oneB : (1:ℚ) ≤ (B:ℚ)^n))
        | some y =>
          rcases ih y with zero | lower
          · exact False.elim (nz (by simp [chosen,cost,act,zero]))
          · simpa [cost,act] using lower
      have den : (0 : ℚ) < (slots x).card := by exact_mod_cast Finset.card_pos.mpr (denom x)
      have bpos : (0:ℚ) < B := by exact_mod_cast atLeastOne
      change _ ≤ (∑ t ∈ slots x, best t) / (slots x).card
      calc
        (1:ℚ) / (B:ℚ)^(n+1) = ((1:ℚ)/(B:ℚ)^n) / B := by rw [pow_succ, div_div]
        _ ≤ ((1:ℚ)/(B:ℚ)^n) / (slots x).card :=
          div_le_div_of_nonneg_left (div_nonneg zero_le_one (pow_nonneg bpos.le n)) den (by exact_mod_cast degree x)
        _ ≤ _ := div_le_div_of_nonneg_right
          (lower.trans (Finset.single_le_sum (fun u _ => bestNonneg u) ht)) den.le

/-- Number of length-n input prefixes at a phase of an input generator.
For a seven-bag this multiplies 7,6,...,1 and repeats on refill. -/
def prefixes {Phase : Type*} (width : Phase → ℕ) (advance : Phase → Phase) : ℕ → Phase → ℕ
  | 0, _ => 1
  | n+1, p => width p * prefixes width advance n (advance p)

/-- The exact minimum count of losing input words. If a placement fails
now, every legal continuation of the input is a losing word. -/
def lossCount {Phase : Type*} (phase : State → Phase) (width : Phase → ℕ) (advance : Phase → Phase) :
    ℕ → State → ℕ
  | 0, _ => 0
  | n+1, x => ∑ t ∈ slots x, (decisions t).inf' (menu t) (fun a =>
      (play t a).elim (prefixes width advance n (advance (phase x))) (lossCount phase width advance n))

omit denom in
theorem prefixes_pos {Phase : Type*} (width : Phase → ℕ) (advance : Phase → Phase)
    (pos : ∀ p, 0 < width p) (n : ℕ) (p : Phase) : 0 < prefixes width advance n p := by
  induction n generalizing p with
  | zero => exact Nat.zero_lt_one
  | succ n ih => exact Nat.mul_pos (pos p) (ih _)

omit denom in
/-- All children of a revealed piece have the same next bag phase,
irrespective of the chosen placement. This common denominator makes the
minimum over placements a minimum over natural numbers. -/
theorem risk_eq_count {Phase : Type*} (phase : State → Phase) (width : Phase → ℕ)
    (advance : Phase → Phase) (pos : ∀ p, 0 < width p)
    (fan : ∀ x, (slots x).card = width (phase x))
    (kept : ∀ x t, t ∈ slots x → ∀ a ∈ decisions t, ∀ y,
      play t a = some y → phase y = advance (phase x))
    (n : ℕ) (x : State) :
    risk play slots decisions menu n x =
      lossCount play slots decisions menu phase width advance n x / (prefixes width advance n (phase x) : ℚ) := by
  induction n generalizing x with
  | zero => simp [risk, lossCount, prefixes]
  | succ n ih =>
    let tail := prefixes width advance n (advance (phase x))
    have positive : (0 : ℚ) < tail := by exact_mod_cast prefixes_pos width advance pos n _
    let N (t : Turn) (a : Move) := (play t a).elim tail (lossCount play slots decisions menu phase width advance n)
    let R (t : Turn) (a : Move) := (play t a).elim (1 : ℚ) (risk play slots decisions menu n)
    have costs (t : Turn) (ht : t ∈ slots x) (a : Move) (ha : a ∈ decisions t) :
        R t a = (N t a : ℚ) / tail := by
      cases act : play t a with
      | none => simp [R,N,act,positive.ne']
      | some y => simpa [R,N,act,tail,kept x t ht a ha y act] using ih y
    have chooses (t : Turn) (ht : t ∈ slots x) :
        (decisions t).inf' (menu t) (R t) = (((decisions t).inf' (menu t) (N t) : ℕ) : ℚ) / tail := by
      obtain ⟨a, ha, hmin⟩ := Finset.exists_mem_eq_inf' (menu t) (N t)
      apply le_antisymm
      · rw [hmin, ← costs t ht a ha]
        exact Finset.inf'_le _ ha
      · apply Finset.le_inf'
        intro b hb
        rw [costs t ht b hb]
        apply div_le_div_of_nonneg_right _ positive.le
        exact_mod_cast Finset.inf'_le (N t) hb
    change (∑ t ∈ slots x, (decisions t).inf' (menu t) (R t)) / (slots x).card =
      ((∑ t ∈ slots x, (decisions t).inf' (menu t) (N t) : ℕ) : ℚ) /
        ((width (phase x) * tail : ℕ) : ℚ)
    rw [Finset.sum_congr rfl chooses, ← Finset.sum_div, div_div, Nat.cast_sum, Nat.cast_mul, fan x, mul_comm]

/-- A rigorous upper bound below the mass of one legal word certifies
survival for every legal draw through the horizon, including optimal
choices made online after each reveal. -/
theorem viable_of_subprefix_risk {Phase : Type*} (phase : State → Phase) (width : Phase → ℕ)
    (advance : Phase → Phase) (pos : ∀ p, 0 < width p)
    (fan : ∀ x, (slots x).card = width (phase x))
    (kept : ∀ x t, t ∈ slots x → ∀ a ∈ decisions t, ∀ y,
      play t a = some y → phase y = advance (phase x))
    (n : ℕ) (x : State) (small : risk play slots decisions menu n x <
      1 / (prefixes width advance n (phase x) : ℚ)) :
    x ∈ viable (fun y => ↑(slots y)) (fun t => ↑(decisions t)) play n := by
  apply (risk_zero_iff play slots decisions denom menu n x).mp
  have exactRisk := risk_eq_count play slots decisions menu phase width advance pos fan kept n x
  rw [exactRisk] at small ⊢
  have den : (0 : ℚ) < prefixes width advance n (phase x) := by exact_mod_cast prefixes_pos width advance pos n _
  have bound : lossCount play slots decisions menu phase width advance n x < 1 := by
    exact_mod_cast (div_lt_div_iff_of_pos_right den).mp small
  simp [Nat.lt_one_iff.mp bound]

/-- An upper bound on failure costs one on an immediately losing move.
Each reveal gets its own best legal placement. The mean is over legal draws. -/
def bellmanUpper (U : State → ℚ) : Prop := ∀ x,
  (∑ t ∈ slots x, (decisions t).inf' (menu t) (fun a => (play t a).elim 1 U)) /
    (slots x).card ≤ U x

omit denom in
/-- A nonnegative scalar supersolution bounds the optimized cumulative
loss at every horizon. There is no state-cardinality premise. -/
theorem risk_le_upper (U : State → ℚ) (nonneg : ∀ x, 0 ≤ U x)
    (upper : bellmanUpper play slots decisions menu U) (n : ℕ) (x : State) :
    risk play slots decisions menu n x ≤ U x := by
  induction n generalizing x with
  | zero => exact nonneg x
  | succ n ih =>
    apply le_trans _ (upper x)
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    apply Finset.sum_le_sum
    intro t _
    obtain ⟨a, ha, hmin⟩ := Finset.exists_mem_eq_inf' (menu t)
      (fun a => (play t a).elim (1 : ℚ) U)
    rw [hmin]
    exact (Finset.inf'_le _ ha).trans (by cases h : play t a with
      | none => simp
      | some y => simpa [h] using ih y)

/-- At zero, nonnegativity forces a zero-cost reply to each individual
reveal. These replies can be selected by the visible turn alone. -/
theorem zero_upper_policy (U : State → ℚ) (nonneg : ∀ x, 0 ≤ U x)
    (upper : bellmanUpper play slots decisions menu U) [Nonempty Move] :
    ∃ policy : Turn → Move, ∀ n x, U x = 0 →
      x ∈ survives (fun y => ↑(slots y)) (fun t => ↑(decisions t)) play policy n := by
  let K := {x | U x = 0}
  apply policy_of_postfixed (fun y => ↑(slots y)) (fun t => ↑(decisions t)) play K
  intro x hx
  have bound := upper x
  change U x = 0 at hx
  rw [hx] at bound
  let cost (t : Turn) (a : Move) := (play t a).elim (1 : ℚ) U
  have pos (t a) : 0 ≤ cost t a := by
    cases h : play t a with
    | none => simp [cost,h]
    | some y => simpa [cost,h] using nonneg y
  have minpos (t : Turn) : 0 ≤ (decisions t).inf' (menu t) (cost t) :=
    Finset.le_inf' _ _ fun a _ => pos t a
  have den : (0 : ℚ) < (slots x).card := by exact_mod_cast Finset.card_pos.mpr (denom x)
  have sum_zero : (∑ t ∈ slots x, (decisions t).inf' (menu t) (cost t)) = 0 :=
    le_antisymm (by simpa using (div_le_iff₀ den).mp bound)
      (Finset.sum_nonneg (fun t _ => minpos t))
  intro t ht
  have each := (Finset.sum_eq_zero_iff_of_nonneg (fun t _ => minpos t)).mp sum_zero t ht
  obtain ⟨a, ha, best⟩ := Finset.exists_mem_eq_inf' (menu t) (cost t)
  have ca := best.symm.trans each
  cases h : play t a with
  | none => simp [cost,h] at ca
  | some y => exact ⟨a,ha,y,by simpa [K,cost,h] using ca,h⟩

/-- Conversely, a winning policy supplies a two-valued scalar certificate.
The argument uses the same selected move at all horizons and the uniqueness
of its successor. Thus scalar inequalities and stationary survival agree
even on an infinite state space with finite nonempty menus. -/
theorem universal_iff_zero_upper [Nonempty Move] (x : State) :
    (∃ policy : Turn → Move, ∀ n,
      x ∈ survives (fun y => ↑(slots y)) (fun t => ↑(decisions t)) play policy n) ↔
    ∃ U : State → ℚ, (∀ y, U y = 0 ∨ U y = 1) ∧ U x = 0 ∧
      bellmanUpper play slots decisions menu U := by
  classical
  constructor
  · rintro ⟨policy,wins⟩
    let K (y : State) := ∀ n, y ∈ survives (fun z => ↑(slots z))
      (fun t => ↑(decisions t)) play policy n
    let U (y : State) : ℚ := if K y then 0 else 1
    refine ⟨U, fun y => by unfold U; split <;> simp, by simp [U, show K x from wins], ?_⟩
    intro y
    have den : (0 : ℚ) < (slots y).card := by exact_mod_cast Finset.card_pos.mpr (denom y)
    apply (div_le_iff₀ den).mpr
    calc
      _ ≤ ∑ _t ∈ slots y, U y := by
        apply Finset.sum_le_sum
        intro t ht
        by_cases hy : K y
        · obtain ⟨ha,z,_,edge⟩ := hy 1 t ht
          have hz : K z := by
            intro n
            obtain ⟨_,z',hz',edge'⟩ := hy (n+1) t ht
            exact (Option.some.inj (edge'.symm.trans edge)) ▸ hz'
          apply (Finset.inf'_le _ ha).trans
          simp [edge,U,hy,hz]
        · obtain ⟨a,ha⟩ := menu t
          apply (Finset.inf'_le _ ha).trans
          cases h : play t a with
          | none => simp [U,hy]
          | some z => simp [U,hy]; split <;> norm_num
      _ = _ := by simp [mul_comm]
  · rintro ⟨U,binary,hx,upper⟩
    have nonneg (y : State) : 0 ≤ U y := by rcases binary y with h | h <;> simp [h]
    obtain ⟨policy,h⟩ := zero_upper_policy play slots decisions denom menu U nonneg upper
    exact ⟨policy, fun n => h n x hx⟩

omit denom in
/-- A separated score can certify a policy even with positive error. States
in K have scores at most low. Outside K every state has score at least high,
and an illegal move costs one. At every state in K, proving the *sum* of the
best per-reveal costs is strictly below high forces a legal reply into K on
each reveal. Only states in K need a local inequality. -/
theorem policy_of_separated_scores [Nonempty Move] (U : State → ℚ) (low high : ℚ)
    (nonneg : ∀ y, 0 ≤ U y) (fail_cost : high ≤ 1)
    (gap : ∀ y, low < U y → high ≤ U y)
    (local_bound : ∀ y, U y ≤ low →
      ∑ t ∈ slots y, (decisions t).inf' (menu t) (fun a => (play t a).elim 1 U) < high) :
    ∃ policy : Turn → Move, ∀ n y, U y ≤ low →
      y ∈ survives (fun z => ↑(slots z)) (fun t => ↑(decisions t)) play policy n := by
  let K := {y | U y ≤ low}
  apply policy_of_postfixed (fun y => ↑(slots y)) (fun t => ↑(decisions t)) play K
  intro y hy t ht
  let cost (v : Turn) (a : Move) := (play v a).elim (1 : ℚ) U
  have minpos (v : Turn) : 0 ≤ (decisions v).inf' (menu v) (cost v) := by
    apply Finset.le_inf'
    intro a _
    cases h : play v a with
    | none => simp [cost,h]
    | some z => simpa [cost,h] using nonneg z
  have below : (decisions t).inf' (menu t) (cost t) < high :=
    lt_of_le_of_lt (Finset.single_le_sum (fun v _ => minpos v) ht) (local_bound y hy)
  obtain ⟨a, ha, best⟩ := Finset.exists_mem_eq_inf' (menu t) (cost t)
  rw [best] at below
  cases h : play t a with
  | none => exact False.elim ((not_lt_of_ge fail_cost) (by simpa [cost,h] using below))
  | some z =>
    have hz : U z < high := by simpa [cost,h] using below
    exact ⟨a,ha,z,le_of_not_gt (fun outside => (not_le_of_gt hz) (gap z outside)),h⟩

/-- Express the margin in the units of a learned/approximate mean. Each
state uses its actual number of reveals, which changes as the bag empties.
The error bound must hold at every
low-score state, and the gap must hold throughout the score range. -/
theorem policy_of_mean_margin [Nonempty Move] (U : State → ℚ) (low high error : ℚ)
    (nonneg : ∀ y, 0 ≤ U y) (fail_cost : high ≤ 1)
    (gap : ∀ y, low < U y → high ≤ U y)
    (mean_bound : ∀ y, U y ≤ low →
      (∑ t ∈ slots y, (decisions t).inf' (menu t) (fun a => (play t a).elim 1 U)) /
        (slots y).card ≤ U y + error)
    (margin : ∀ y, U y ≤ low → (low+error) * (slots y).card < high) :
    ∃ policy : Turn → Move, ∀ n y, U y ≤ low →
      y ∈ survives (fun z => ↑(slots z)) (fun t => ↑(decisions t)) play policy n := by
  apply policy_of_separated_scores play slots decisions menu U low high nonneg fail_cost gap
  intro y hy
  have positive : (0 : ℚ) < (slots y).card := by exact_mod_cast Finset.card_pos.mpr (denom y)
  exact lt_of_le_of_lt ((div_le_iff₀ positive).mp (mean_bound y hy))
    (lt_of_le_of_lt (mul_le_mul_of_nonneg_right (add_le_add_left hy error) positive.le) (margin y hy))

end Probability

end FirstLossGame
