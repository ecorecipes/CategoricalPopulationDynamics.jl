import CpmProofs.SimpsonRule

/-!
# SA-PASS shadow module: Simpson's O(h⁴) quadrature rule and Simpson kernel

Claim `cpm.simpson-quadrature`, from `SimpsonRule.lean`. Separates:
1. Weighted midpoint/trapezoidal identity, affine exactness, and exactness when fourth derivative vanishes.
2. Per-cell `O(h⁴)` bound `M₄ (b-a)⁴ / 720` and non-uniform composite bound `M₄ hMax⁴ L / 720`.
3. Small-`h` dominance over midpoint/trapezoidal bounds and `O(1/N⁴)` refinement rate.
4. Simpson Dirac-mixture kernel integration equals `simpsonAverage` and approximates `lanValue`.
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.SimpsonQuadrature

open MeasureTheory ProbabilityTheory Set Finset
open CpmProofs

abbrev Candidate : Prop :=
  ((∀ (f : ℝ → ℝ) (I : IntervalBin),
      simpsonAverage f I = (2 / 3) * f I.midpoint + (1 / 3) * trapezoidalAverage f I) ∧
   (∀ (I : IntervalBin) (c₀ c₁ : ℝ),
      simpsonAverage (fun x => c₀ + c₁ * x) I = binAverage (fun x => c₀ + c₁ * x) I) ∧
   (∀ (I : IntervalBin) {f : ℝ → ℝ},
      ContDiffOn ℝ 4 f (Icc I.a I.b) →
      (∀ x ∈ Icc I.a I.b, iteratedDerivWithin 4 f (Icc I.a I.b) x = 0) →
      simpsonAverage f I = binAverage f I)) ∧
  ((∀ (I : IntervalBin) {f : ℝ → ℝ} {M₄ : ℝ},
      ContDiffOn ℝ 4 f (Icc I.a I.b) →
      (∀ x ∈ Icc I.a I.b, |iteratedDerivWithin 4 f (Icc I.a I.b) x| ≤ M₄) →
      |binAverage f I - simpsonAverage f I| ≤ M₄ * (I.b - I.a) ^ 4 / 720) ∧
   (∀ (P : Partition) {f : ℝ → ℝ} {M₄ : ℝ}, 0 ≤ M₄ →
      (∀ k : Fin P.N, ContDiffOn ℝ 4 f (Icc (P.bins k).a (P.bins k).b)) →
      (∀ k : Fin P.N, ∀ x ∈ Icc (P.bins k).a (P.bins k).b,
        |iteratedDerivWithin 4 f (Icc (P.bins k).a (P.bins k).b) x| ≤ M₄) →
      |∑ k : Fin P.N, (P.width k * (binAverage f (P.bins k) - simpsonAverage f (P.bins k)))| ≤
        M₄ * P.hMax ^ 4 * P.L / 720)) ∧
  ((∀ (I : IntervalBin) {M₂ M₄ : ℝ}, 0 ≤ M₂ → 0 ≤ M₄ →
      M₄ * (I.b - I.a) ^ 2 ≤ 30 * M₂ →
      M₄ * (I.b - I.a) ^ 4 / 720 ≤ M₂ * (I.b - I.a) ^ 2 / 24) ∧
   (∀ (I : IntervalBin) {M₂ M₄ : ℝ}, 0 ≤ M₂ → 0 ≤ M₄ →
      M₄ * (I.b - I.a) ^ 2 ≤ 60 * M₂ →
      M₄ * (I.b - I.a) ^ 4 / 720 ≤ M₂ * (I.b - I.a) ^ 2 / 12) ∧
   (∀ {M₄ L : ℝ}, 0 ≤ M₄ → 0 < L → ∀ {N : ℕ}, 0 < N →
      ∀ P : Partition, P.L = L → P.N = N → P.hMax ≤ L / N →
      M₄ * P.hMax ^ 4 * P.L / 720 ≤ M₄ * L ^ 5 / (720 * ↑N ^ 4))) ∧
  ((∀ (P : Partition) (f : ℝ → ℝ) (k : Fin P.N),
      (∫ x, f x ∂(simpsonKernel P k)) = simpsonAverage f (P.bins k)) ∧
   (∀ {f : ℝ → ℝ} (I : IntervalBin) {M₄ : ℝ},
      ContDiffOn ℝ 4 f (Icc I.a I.b) →
      (∀ x ∈ Icc I.a I.b, |iteratedDerivWithin 4 f (Icc I.a I.b) x| ≤ M₄) →
      ∀ (κ : Kernel Unit ℝ), (∀ _u : Unit, (∫ x, f x ∂(κ ())) = binAverage f I) →
      |lanValue (X := ℝObj) (Y := unitObj)
        (fun _x : ℝ => ()) measurable_const κ f () - simpsonAverage f I| ≤
        M₄ * (I.b - I.a) ^ 4 / 720))

/-- Weighted midpoint/trapezoidal form, affine exactness, and cubic exactness (`f⁽⁴⁾ = 0`). -/
abbrev Shadow1 : Prop :=
  (∀ (f : ℝ → ℝ) (I : IntervalBin),
    simpsonAverage f I = (2 / 3) * f I.midpoint + (1 / 3) * trapezoidalAverage f I) ∧
  (∀ (I : IntervalBin) (c₀ c₁ : ℝ),
    simpsonAverage (fun x => c₀ + c₁ * x) I = binAverage (fun x => c₀ + c₁ * x) I) ∧
  (∀ (I : IntervalBin) {f : ℝ → ℝ},
    ContDiffOn ℝ 4 f (Icc I.a I.b) →
    (∀ x ∈ Icc I.a I.b, iteratedDerivWithin 4 f (Icc I.a I.b) x = 0) →
    simpsonAverage f I = binAverage f I)

/-- Per-cell `O(h⁴)` Simpson error `M₄ (b - a)⁴ / 720` and non-uniform composite bound. -/
abbrev Shadow2 : Prop :=
  (∀ (I : IntervalBin) {f : ℝ → ℝ} {M₄ : ℝ},
    ContDiffOn ℝ 4 f (Icc I.a I.b) →
    (∀ x ∈ Icc I.a I.b, |iteratedDerivWithin 4 f (Icc I.a I.b) x| ≤ M₄) →
    |binAverage f I - simpsonAverage f I| ≤ M₄ * (I.b - I.a) ^ 4 / 720) ∧
  (∀ (P : Partition) {f : ℝ → ℝ} {M₄ : ℝ}, 0 ≤ M₄ →
    (∀ k : Fin P.N, ContDiffOn ℝ 4 f (Icc (P.bins k).a (P.bins k).b)) →
    (∀ k : Fin P.N, ∀ x ∈ Icc (P.bins k).a (P.bins k).b,
      |iteratedDerivWithin 4 f (Icc (P.bins k).a (P.bins k).b) x| ≤ M₄) →
    |∑ k : Fin P.N, (P.width k * (binAverage f (P.bins k) - simpsonAverage f (P.bins k)))| ≤
      M₄ * P.hMax ^ 4 * P.L / 720)

/-- Small-`h` superiority over midpoint/trapezoidal bounds and `O(1/N⁴)` refinement rate. -/
abbrev Shadow3 : Prop :=
  (∀ (I : IntervalBin) {M₂ M₄ : ℝ}, 0 ≤ M₂ → 0 ≤ M₄ →
    M₄ * (I.b - I.a) ^ 2 ≤ 30 * M₂ →
    M₄ * (I.b - I.a) ^ 4 / 720 ≤ M₂ * (I.b - I.a) ^ 2 / 24) ∧
  (∀ (I : IntervalBin) {M₂ M₄ : ℝ}, 0 ≤ M₂ → 0 ≤ M₄ →
    M₄ * (I.b - I.a) ^ 2 ≤ 60 * M₂ →
    M₄ * (I.b - I.a) ^ 4 / 720 ≤ M₂ * (I.b - I.a) ^ 2 / 12) ∧
  (∀ {M₄ L : ℝ}, 0 ≤ M₄ → 0 < L → ∀ {N : ℕ}, 0 < N →
    ∀ P : Partition, P.L = L → P.N = N → P.hMax ≤ L / N →
    M₄ * P.hMax ^ 4 * P.L / 720 ≤ M₄ * L ^ 5 / (720 * ↑N ^ 4))

/-- Integrating against `simpsonKernel` evaluates `simpsonAverage`. -/
abbrev Shadow4 : Prop :=
  ∀ (P : Partition) (f : ℝ → ℝ) (k : Fin P.N),
    (∫ x, f x ∂(simpsonKernel P k)) = simpsonAverage f (P.bins k)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2.1

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate := by
  intro s1 s2 s3 s4
  refine ⟨s1, s2, s3, ⟨s4, ?_⟩⟩
  intro f I M₄ hf hM κ hκ
  rw [lanValue_eq_binAverage f I κ hκ]
  exact s2.1 I hf hM

/-- SA-PASS anchor: `SimpsonRule.lean` proves `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨⟨simpsonAverage_eq_weighted, simpsonAverage_affine, ?_⟩,
    ⟨?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨simpsonKernel_integral, ?_⟩⟩
  · intro I f hf h0
    exact simpson_exact_of_fourth_deriv_zero I hf h0
  · intro I f M₄ hf hM
    exact simpson_quadrature_error I hf hM
  · intro P f M₄ hM₄ hf hM
    exact Partition.nu_simpson_composite_error P hM₄ hf hM
  · intro I M₂ M₄ h2 h4 hh
    exact simpson_error_le_midpoint_error I h2 h4 hh
  · intro I M₂ M₄ h2 h4 hh
    exact simpson_error_le_trapezoidal_error I h2 h4 hh
  · intro M₄ L hM₄ hL N hN
    exact simpson_convergence_rate hM₄ hL hN
  · intro f I M₄ hf hM κ hκ
    exact simpson_approximates_lanValue I hf hM κ hκ

end CpmProofs.Shadows.SimpsonQuadrature
