import FirstLossPolicySeries
import FirstLossEnvelopeDrift
import FirstLossStrips

/-!
# What a finite safe opening tells us about the actual series

The strip solver has strictly positive discounted risk for every positive
discount despite 35 certified zero coefficients. Its risk is at most
z^36 for z ≤ 1. Any real homogeneous recurrence for its full sequence
therefore needs more than 35 piece offsets or more than five bag offsets.

For the balanced construction, renewing the checked one-bag envelope
would give zero at every discount.
-/

namespace Tetris.FirstLossPolicyExamples

open scoped ENNReal
open FirstLossPolicySeries
open FirstLossStrips (policy)

/-- The five-bag strip opening, measured on the infinite legal stream
space with a fresh uniformly distributed draw at each bag slot. -/
theorem strip_window (n : ℕ) (early : n < 35) :
    FirstLossMeasure.taylorCoeff width (live policy) (n+1) = 0 :=
  (zero_window_iff policy 35).mpr FirstLossStrips.legal_stream_thirty_five n early

private theorem strip_loses : ¬ SolvesTetrisValid GameConfig.standard policy := by
  obtain ⟨s,hs,_⟩ := BagCadence.exists_periodic_legal_stream
  exact fun solves => (solves.2 s hs 47) (FirstLossStrips.legal_stream_loses_by_forty_seven s hs)

/-- Small risk alone can coexist with certain eventual defeat. -/
theorem strip_discount {z : ℝ≥0∞} (positive : z ≠ 0) (discount : z ≤ 1) :
    0 < FirstLossMeasure.series width (live policy) z ∧
      FirstLossMeasure.series width (live policy) z ≤ z^36 :=
  ⟨pos_iff_ne_zero.mpr (fun zero => strip_loses ((zero_iff_solves FirstLossStrips.valid_policy positive).mp zero)),
    discount_le_of_zero_window policy 35 discount strip_window⟩

/-- With discount one every legal stream has a first failure by draw 47,
so the infinite-stream measure assigns loss mass one. -/
theorem strip_series_one : FirstLossMeasure.series width (live policy) 1 = 1 := by
  rw [FirstLossMeasure.series_one]
  have start (p : FirstLossMeasure.Prefix width 0) : live policy 0 p :=
    GameState.init_not_lost GameConfig.standard
  have all : FirstLossMeasure.eventualFailure width (FirstLossMeasure.firstAt width (live policy)) = Set.univ := by
    apply Set.eq_univ_of_forall
    intro digits
    apply (FirstLossMeasure.ever_dead width (live policy) start digits).mpr
    refine ⟨47,fun ok => ?_⟩
    exact (live_restrict policy digits 47).mp ok
      (FirstLossStrips.legal_stream_loses_by_forty_seven (reveal digits) (reveal_legal digits))
  rw [all,MeasureTheory.measure_univ]

/-- Any recurrence for the actual piece coefficients needs at least 36
terms. Five opening bags of survival already force this lower bound. -/
theorem strip_piece_order {d : ℕ} (w : Fin d → ℝ)
    (step : ∀ n, FirstLossMeasure.taylorCoeff width (live policy) (n+d+1) =
      ∑ j : Fin d, w j * FirstLossMeasure.taylorCoeff width (live policy) (n+j+1)) : 35 < d := by
  by_contra! small
  apply strip_loses (solves_of_recurrence FirstLossStrips.valid_policy d w step ?_)
  intro n hn
  rw [strip_window n (by omega)]
  exact one_div_pos.mpr (by exact_mod_cast FirstLossMeasure.count_pos width (n+1))

/-- Bag aggregation reduces the number of offsets. It cannot reduce
the order below six for this particular policy. -/
theorem strip_bag_order {d : ℕ} (w : Fin d → ℝ)
    (step : ∀ k, bagMass policy (k+d) = ∑ j : Fin d, w j * bagMass policy (k+j)) : 5 < d := by
  by_contra! small
  apply strip_loses (solves_of_bag_recurrence FirstLossStrips.valid_policy d w step ?_)
  intro k hk
  have zero : bagMass policy k = 0 := Finset.sum_eq_zero (fun j hj =>
    strip_window _ (by have := Finset.mem_range.mp hj; omega))
  rw [zero]
  positivity

/-- The endpoint conditions give a sufficient geometric proof of a
vanishing analytic series. Constructing a policy with both conditions
for every refill is the remaining obligation. -/
theorem zero_of_endpoint_renewal {σ : Solver GameConfig.standard} (legal : ValidSolver GameConfig.standard σ)
    (balance : ∀ s, LegalSequence s → ∀ k, FirstLossProfile.Balanced (FirstLossProfile.state σ s (7*k)).board)
    (budget : ∀ s, LegalSequence s → ∀ k (j : Fin 10),
      FirstLossBurial.burden (FirstLossEnvelopeDrift.segment σ s (7*k) 7) j ≤ 16) {z : ℝ≥0∞} (hz : z ≠ 0) :
    FirstLossMeasure.series width (live σ) z = 0 :=
  (zero_iff_solves legal hz).mpr (FirstLossEnvelopeDrift.solves_of_bag_endpoints legal balance budget)

end Tetris.FirstLossPolicyExamples
