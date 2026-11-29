module

import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
# Test für das Zeta-Switch-Modell
Formalisierung des partiellen Dirichlet-Walks $P_k(t)$ und der dyadischen Leiter.
-/

set_option linter.privateModule false

open Complex
open Finset

-- ============================================================================
-- 1. Definition des partiellen Dirichlet-Walks P_k(t) für σ = 1/2
-- ============================================================================
noncomputable def P (k : ℕ) (t : ℝ) : ℂ :=
  ∑ n ∈ Finset.Icc 1 k,
    ↑((n : ℝ) ^ (-(1 / 2 : ℝ))) * Complex.exp (-Complex.I * t * Real.log n)

-- Satz 1: Für k = 1 startet der Walk für jedes t exakt bei 1 + 0i
theorem P_eins_gleich_eins (t : ℝ) : P 1 t = 1 := by
  unfold P
  simp [Finset.Icc_self]

-- Satz 2: Schritt-Rekursion P_{k+1}(t) = P_k(t) + nächster Term
theorem P_schritt (k : ℕ) (t : ℝ) :
    P (k + 1) t = P k t +
      ↑(((k + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ))) * Complex.exp (-Complex.I * t * Real.log (k + 1)) := by
  unfold P
  rw [Finset.sum_Icc_succ_top (Nat.le_add_left 1 k)]
  simp

-- ============================================================================
-- 2. Die dyadische Leiter aus s27_throne_check.py
-- ============================================================================
noncomputable def dyadisches_z (φ : ℝ) : ℂ :=
  ↑((2 : ℝ) ^ (-(1 / 2 : ℝ))) * Complex.exp (Complex.I * φ)

noncomputable def dyadische_summe (M : ℕ) (φ : ℝ) : ℂ :=
  ∑ i ∈ Finset.range M, (dyadisches_z φ) ^ (i + 1)

-- Satz 3: Geschlossene Form der dyadischen Summe (geometrische Reihe)
theorem dyadische_leiter_geschlossen (M : ℕ) (φ : ℝ) :
    dyadische_summe M φ * (1 - dyadisches_z φ) =
      dyadisches_z φ * (1 - (dyadisches_z φ) ^ M) := by
  unfold dyadische_summe
  induction M with
  | zero =>
    simp
  | succ M ih =>
    rw [Finset.sum_range_succ, add_mul, ih]
    ring

-- L_pred(M, φ) ist der Betrag (Norm) dieser komplexen Summe
noncomputable def L_pred (M : ℕ) (φ : ℝ) : ℝ :=
  ‖dyadische_summe M φ‖

#check P_eins_gleich_eins
#check P_schritt
#print axioms dyadische_leiter_geschlossen
