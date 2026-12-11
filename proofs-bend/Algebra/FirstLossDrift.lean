import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Column demand on a repeated seven-bag order

The Bend column-history law counts delivered cells from the recorded piece,
rotation and horizontal placement and charges each cleared row to every
column. This companion proves the arithmetic obstruction independently. A
live 20-row board from empty permits a spread of at most twenty delivered
cells between any pair of the ten columns.
-/

namespace FirstLossDrift

/-- If every column's total is in the common interval [lines, lines+h],
any two delivered totals differ by at most the height h. -/
theorem spread_le {n : ℕ} (total : Fin n → ℕ) {lines h : ℕ}
    (bracket : ∀ j, lines ≤ total j ∧ total j ≤ lines + h) (i j : Fin n) :
    total i ≤ total j + h :=
  (bracket i).2.trans (Nat.add_le_add_right (bracket j).1 h)

/-- A block that deposits an indivisible total has a pair of columns with
unequal integer loads. The size of the block and the board width are arbitrary. -/
theorem unequal_pair {n : ℕ} (positive : 0 < n) (block : Fin n → ℕ)
    (indivisible : ¬ n ∣ ∑ j, block j) : ∃ i j, block i < block j := by
  by_contra! uniform
  let z : Fin n := ⟨0, positive⟩
  have same (i : Fin n) : block i = block z := le_antisymm (uniform z i) (uniform i z)
  apply indivisible
  exact ⟨block z, by simp [same]⟩

/-- If i receives fewer cells than j per block, a live trace consisting
of k identical deposit profiles must satisfy k times their gap ≤ h. -/
theorem repeat_gap_le {n k lines h : ℕ} (block : Fin n → ℕ)
    (bracket : ∀ j, lines ≤ k * block j ∧ k * block j ≤ lines + h)
    (i j : Fin n) : k * (block j - block i) ≤ h := by
  have bound := spread_le (fun j => k * block j) bracket j i
  rw [Nat.mul_sub_left_distrib]
  omega

/-- If the block population is indivisible by the width, its profile
cannot repeat more than h times from empty while all columns remain live. -/
theorem repeats_le_height {n k lines h : ℕ} (positive : 0 < n) (block : Fin n → ℕ)
    (indivisible : ¬ n ∣ ∑ j, block j)
    (bracket : ∀ j, lines ≤ k * block j ∧ k * block j ≤ lines + h) : k ≤ h := by
  obtain ⟨i, j, lt⟩ := unequal_pair positive block indivisible
  have one : 1 ≤ block j - block i := by omega
  exact (by simpa using Nat.mul_le_mul_left k one : k ≤ k * (block j - block i)).trans
    (repeat_gap_le block bracket i j)

/-- A standard seven-piece block deposits 28 cells. A board-independent
placement profile repeated for 21 bags (147 pieces) contradicts the live
column ledger from the empty board. -/
theorem standard_bag_bound (block : Fin 10 → ℕ) (four_per_piece : ∑ j, block j = 28)
    {k lines : ℕ} (bracket : ∀ j, lines ≤ k * block j ∧ k * block j ≤ lines + 20) :
    k ≤ 20 :=
  repeats_le_height (by decide) block (by rw [four_per_piece]; decide) bracket

/-- An indefinitely repeated balanced period of whole bags on a ten-column
board must contain a multiple of five bags. This statement assumes equal
period deposits, without requiring identical boundary boards. -/
theorem balanced_period {bags : ℕ} (block : Fin 10 → ℕ)
    (cells : ∑ j, block j = 28 * bags) (uniform : ∀ j, block j = block 0) : 5 ∣ bags := by
  have total : 10 * block 0 = 28 * bags := by simpa [uniform] using cells
  omega

end FirstLossDrift
