import FirstLossPolicySeries
import Proofs.Safety.BagBlock
import Proofs.Invariants.StateSpace
import Proofs.Safety.AdversarialRate

/-!
# Finite cutoff at actual standard-game refills

For a fixed valid memoryless solver, consider all refill boards that occur
on a legal stream which has stayed alive since the empty board. In a
globally shortest losing play these boards are pairwise distinct. If two
agreed, the full bag, board and solver would all agree, so removing the
intervening bags gives a strictly earlier loss on another legal stream.
This comparison includes a loss partway through the last bag.
-/

namespace Tetris.FirstLossBoundaryCutoff

open Finset
open FirstLossPolicySeries

abbrev standard := GameConfig.standard
abbrev trace (σ : Solver standard) (s : ℕ → Piece) := adversarialTrace standard σ s GameState.init

/-- The complete history through a boundary must be live. A trace may
continue to update after it first loses, so a live endpoint alone does
not suffice. -/
def Reachable (σ : Solver standard) (b : Board) : Prop :=
  ∃ (s : ℕ → Piece) (k : ℕ), LegalSequence s ∧
    (∀ n ≤ 7*k, ¬ (trace σ s n).lost standard) ∧ (trace σ s (7*k)).board = b

theorem inField {σ : Solver standard} (valid : ValidSolver standard σ)
    {s : ℕ → Piece} (legal : LegalSequence s) {n : ℕ} (ok : ¬ (trace σ s n).lost standard) :
    Board.WF standard (trace σ s n).board ∧ ∀ p ∈ (trace σ s n).board, p.2 < standard.rows := by
  refine ⟨ClearRate.adversarialTrace_board_wf (Board.empty_wf _) (fun k => ?_) n,
    (GameState.not_lost_iff_forall_row_lt _ _).mp ok⟩
  have draw : s k ∈ (trace σ s k).bag := by rw [adversarialTrace_bag]; exact legal k
  obtain ⟨same,fits⟩ := valid _ _ draw
  rwa [Placement.eta_of_piece_eq same]

/-- A mathematical carrier. Its cardinality is used as a bound and no
reachable board enumeration is required by the proof. -/
abbrev Boundary (σ : Solver standard) := {b : InFieldBoard standard // Reachable σ b.val}

noncomputable instance (σ : Solver standard) : Fintype (Boundary σ) := by
  classical
  exact Fintype.ofFinite _

/-- Deleting whole bags between equal boundary boards gives a legal
input ending at the very same losing state earlier. -/
theorem shorten {σ : Solver standard} {s : ℕ → Piece} (hs : LegalSequence s)
    {i j n : ℕ} (lt : i < j) (before : 7*j ≤ n)
    (same : (trace σ s (7*i)).board = (trace σ s (7*j)).board)
    (lost : (trace σ s n).lost standard) :
    ∃ t, LegalSequence t ∧ (trace σ t (7*i+(n-7*j))).lost standard ∧ 7*i+(n-7*j) < n := by
  let u (m : ℕ) := s (7*j+m)
  have eq : trace σ s (7*i) = trace σ s (7*j) := by
    have ext (x y : GameState) (b : x.board = y.board) (g : x.bag = y.bag) : x = y := by
      cases x; cases y; simp_all
    apply ext _ _ same
    simp only [trace,adversarialTrace_bag,bagAt_full_block hs]
  have cont := LegalSequenceFrom.suffix hs (7*j)
  rw [bagAt_full_block hs j] at cont
  have ok : LegalSequenceFrom (bagAt Bag.full s (7*i)) u := by rwa [bagAt_full_block hs i]
  refine ⟨fun k => if k < 7*i then s k else u (k-7*i),LegalSequenceFrom.splice hs ok,?_,by omega⟩
  have rew := adversarialTrace_splice_past_N standard σ s u GameState.init
    (N := 7*i) (k := 7*i+(n-7*j)) (by omega)
  simp only [Nat.add_sub_cancel_left] at rew
  unfold trace at eq
  rw [eq] at rew
  have tail := adversarialTrace_add standard σ s GameState.init (7*j) (n-7*j)
  rw [show 7*j+(n-7*j) = n by omega] at tail
  unfold trace
  rw [rew]
  change (adversarialTrace standard σ (fun k => s (7*j+k)) _ _).lost standard
  rw [← tail]
  exact lost

/-- A shortest losing prefix needs a distinct reachable refill board at
each strict prior multiple of seven, including the empty board. -/
theorem shortest_bound {σ : Solver standard} (valid : ValidSolver standard σ)
    {s : ℕ → Piece} (hs : LegalSequence s) {n : ℕ} (lost : (trace σ s n).lost standard)
    (earliest : ∀ m < n, ∀ t, LegalSequence t → ¬ (trace σ t m).lost standard) :
    n ≤ 7 * Fintype.card (Boundary σ) := by
  classical
  let size := (n+6)/7
  have early (i : Fin size) : 7*i.val < n := by have hi := i.isLt; dsimp [size] at hi; omega
  let f (i : Fin size) : Boundary σ := ⟨⟨(trace σ s (7*i.val)).board,
    inField valid hs (earliest _ (early i) _ hs)⟩,
    s,i.val,hs,(fun m hm => earliest _ (by have := early i; omega) _ hs),rfl⟩
  have distinct (i j : Fin size) (lt : i.val < j.val) (eq : f i = f j) : False := by
    have same := congrArg (fun x : Boundary σ => x.val.val) eq
    obtain ⟨t,ht,death,earlier⟩ := shorten hs lt (early j).le same lost
    exact earliest _ earlier t ht death
  have inj : Function.Injective f := by
    intro i j eq
    rcases lt_trichotomy i.val j.val with h|h|h
    · exact False.elim (distinct i j h eq)
    · exact Fin.ext h
    · exact False.elim (distinct j i h eq.symm)
  have cap := Fintype.card_le_of_injective f inj
  rw [Fintype.card_fin] at cap
  dsimp [size] at cap
  omega

/-- Refills give a finite universal-survival test for this very policy
in the actual game. No recurrence is assumed. -/
theorem solves_iff_window {σ : Solver standard} (valid : ValidSolver standard σ)
    (D : ℕ) (cap : Fintype.card (Boundary σ) ≤ D) :
    SolvesTetrisValid standard σ ↔
      ∀ j < 7*D, FirstLossMeasure.taylorCoeff width (live σ) (j+1) = 0 := by
  classical
  constructor
  · intro sol
    exact (zero_window_iff σ _).mpr (fun s hs j _ => sol.2 s hs j)
  · intro zeros
    refine ⟨valid,?_⟩
    intro s hs n bad
    let failed (m : ℕ) := ∃ t, LegalSequence t ∧ (trace σ t m).lost standard
    have existsBad : ∃ m, failed m := ⟨n,s,hs,bad⟩
    obtain ⟨t,ht,fail⟩ := Nat.find_spec existsBad
    have least : ∀ m < Nat.find existsBad, ∀ u, LegalSequence u → ¬ (trace σ u m).lost standard :=
      fun m hm u hu h => Nat.find_min existsBad hm ⟨u,hu,h⟩
    have bound := shortest_bound valid ht fail least
    exact (zero_window_iff σ (7*D)).mp zeros t ht _ (by omega) fail

private abbrev Row := {r : Finset (Fin 10) // r ≠ univ}

private def row (b : Board) (r : Fin 20) : Finset (Fin 10) :=
  univ.filter fun c => (c.val,r.val) ∈ b

private theorem proper (σ : Solver standard) (b : Boundary σ) (r : Fin 20) : row b.val.val r ≠ univ := by
  obtain ⟨s,k,hs,_,board⟩ := b.property
  intro full
  apply ClearRate.adversarialTrace_board_no_full (σ := σ) (s := s) (7*k) r
  intro c hc
  have inside : c < 10 := mem_range.mp hc
  have mem : (⟨c,inside⟩ : Fin 10) ∈ row b.val.val r := by rw [full]; exact mem_univ _
  exact board ▸ (mem_filter.mp mem).2

/-- A live settled refilled board has twenty ten-bit rows, each missing
at least one square. This gives an explicit bound independent of policy,
without counting bag masks or arbitrary policy memory. -/
theorem boundary_card_le (σ : Solver standard) : Fintype.card (Boundary σ) ≤ 1023^20 := by
  classical
  let code (b : Boundary σ) (r : Fin 20) : Row := ⟨row b.val.val r,proper σ b r⟩
  have inj : Function.Injective code := by
    intro x y same
    apply Subtype.ext
    apply Subtype.ext
    ext z
    have incl (a b : Boundary σ) (eq : code a = code b) (mem : z ∈ a.val.val) : z ∈ b.val.val := by
      obtain ⟨c,r⟩ := z
      let j : Fin 10 := ⟨c,a.val.property.1 _ mem⟩
      let i : Fin 20 := ⟨r,a.val.property.2 _ mem⟩
      have eqRow := congrArg Subtype.val (congrFun eq i)
      have hit : j ∈ row a.val.val i := mem_filter.mpr ⟨mem_univ _,mem⟩
      rw [show row a.val.val i = row b.val.val i from eqRow] at hit
      exact (mem_filter.mp hit).2
    exact ⟨incl x y same,incl y x same.symm⟩
  have cardRow : Fintype.card Row = 1023 := by
    change Fintype.card {r : Finset (Fin 10) // ¬r = univ} = _
    rw [Fintype.card_subtype_compl]
    simp
  have bound := Fintype.card_le_of_injective code inj
  simpa only [Fintype.card_fun,cardRow,Fintype.card_fin] using bound

/-- One certified bound on the full discounted series can therefore decide
survival even without a separate recurrence assumption. D may be any
proved upper bound on the number of reachable live refill boards. -/
theorem solves_of_discount {σ : Solver standard} (valid : ValidSolver standard σ)
    {D : ℕ} (cap : Fintype.card (Boundary σ) ≤ D) {z : ENNReal} (discount : z ≤ 1)
    (bound : FirstLossMeasure.series width (live σ) z < (1 / (5040 : ENNReal)^D) * z^(7*D)) :
    SolvesTetrisValid standard σ := by
  apply (solves_iff_window valid D cap).mpr
  apply window_of_discount_bound σ _ discount
  simpa only [count_at_refill,Nat.cast_pow,Nat.cast_ofNat] using bound

end Tetris.FirstLossBoundaryCutoff
