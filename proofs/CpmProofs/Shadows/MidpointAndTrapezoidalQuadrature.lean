import CpmProofs.MultiBin
import CpmProofs.TrapezoidalRule

/-!
# SA-PASS shadow module: Interval binning, midpoint and trapezoidal O(h²) quadrature

Claim `cpm.midpoint-trapezoidal`, from `BinExample.lean`, `CompositeError.lean`,
`MultiBin.lean`, and `TrapezoidalRule.lean`. Separates:
1. Single-bin kernel integration, `IsCondKernelMap`, and `IsStochKanExtension`.
2. Single-bin midpoint quadrature `O(h²)` bound `M₂ (b-a)² / 24` and `lanValue` bound.
3. Composite uniform midpoint integral error `M₂ L h² / 24` and multi-bin Kan vector bound.
4. Trapezoidal `O(h²)` bound `M₂ (b-a)² / 12` and factor-of-2 superiority of midpoint.
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.MidpointAndTrapezoidalQuadrature

open MeasureTheory ProbabilityTheory Set Finset
open CpmProofs

abbrev Candidate : Prop :=
  (∀ (I : IntervalBin) (f : ℝ → ℝ),
    (∫ x, f x ∂(binKernel I ())) = binAverage f I ∧
    IsCondKernelMap (fun (_ : ℝ) => ()) (volume.restrict (Icc I.a I.b)) (binKernel I) ∧
    (AEStronglyMeasurable f (volume.restrict (Icc I.a I.b)) →
     Integrable f (volume.restrict (Icc I.a I.b)) →
     IsStochKanExtension (fun _ => ()) (volume.restrict (Icc I.a I.b))
       (lanValue (X := ℝObj) (Y := unitObj)
         (fun _ => ()) measurable_const (binKernel I) f) f)) ∧
  (∀ (I : IntervalBin) {f : ℝ → ℝ} {M₂ : ℝ},
    ContDiffOn ℝ 2 f (Icc I.a I.b) →
    (∀ x ∈ Icc I.a I.b, |iteratedDerivWithin 2 f (Icc I.a I.b) x| ≤ M₂) →
    |binAverage f I - f I.midpoint| ≤ M₂ * (I.b - I.a) ^ 2 / 24 ∧
    ∀ (κ : Kernel Unit ℝ), (∀ _u : Unit, (∫ x, f x ∂(κ ())) = binAverage f I) →
      |lanValue (X := ℝObj) (Y := unitObj)
        (fun _x : ℝ => ()) measurable_const κ f () - f I.midpoint| ≤ M₂ * (I.b - I.a) ^ 2 / 24) ∧
  (∀ (P : UniformPartition) {f : ℝ → ℝ} {M₂ : ℝ},
    0 ≤ M₂ →
    (∀ k : Fin P.N, ContDiffOn ℝ 2 f (Icc (P.bin k).a (P.bin k).b)) →
    (∀ k : Fin P.N, ∀ x ∈ Icc (P.bin k).a (P.bin k).b,
      |iteratedDerivWithin 2 f (Icc (P.bin k).a (P.bin k).b) x| ≤ M₂) →
    |∑ k ∈ Finset.range P.N, (P.h * (binAverage f (P.bin k) - f (P.bin k).midpoint))| ≤
      M₂ * P.L * P.h ^ 2 / 24 ∧
    ∀ k : Fin P.N, |multiBinKanVector P f k - f (P.bin k).midpoint| ≤ M₂ * P.h ^ 2 / 24) ∧
  ((∀ (I : IntervalBin) {f : ℝ → ℝ} {M₂ : ℝ},
      ContDiffOn ℝ 2 f (Set.uIcc I.a I.b) →
      (∀ x, |iteratedDerivWithin 2 f (Set.uIcc I.a I.b) x| ≤ M₂) →
      |binAverage f I - trapezoidalAverage f I| ≤ M₂ * (I.b - I.a) ^ 2 / 12) ∧
   (∀ (I : IntervalBin) {M₂ : ℝ}, 0 ≤ M₂ →
      M₂ * (I.b - I.a) ^ 2 / 24 ≤ M₂ * (I.b - I.a) ^ 2 / 12))

/-- Single-bin normalised Lebesgue measure is a conditional kernel giving a bin-average stochastic Kan extension. -/
abbrev Shadow1 : Prop :=
  ∀ (I : IntervalBin) (f : ℝ → ℝ),
    (∫ x, f x ∂(binKernel I ())) = binAverage f I ∧
    IsCondKernelMap (fun (_ : ℝ) => ()) (volume.restrict (Icc I.a I.b)) (binKernel I) ∧
    (AEStronglyMeasurable f (volume.restrict (Icc I.a I.b)) →
     Integrable f (volume.restrict (Icc I.a I.b)) →
     IsStochKanExtension (fun _ => ()) (volume.restrict (Icc I.a I.b))
       (lanValue (X := ℝObj) (Y := unitObj)
         (fun _ => ()) measurable_const (binKernel I) f) f)

/-- Single-bin midpoint quadrature error bound `M₂ (b - a)² / 24`. -/
abbrev Shadow2 : Prop :=
  ∀ (I : IntervalBin) {f : ℝ → ℝ} {M₂ : ℝ},
    ContDiffOn ℝ 2 f (Icc I.a I.b) →
    (∀ x ∈ Icc I.a I.b, |iteratedDerivWithin 2 f (Icc I.a I.b) x| ≤ M₂) →
    |binAverage f I - f I.midpoint| ≤ M₂ * (I.b - I.a) ^ 2 / 24

/-- Composite uniform midpoint integral error `M₂ L h² / 24` and multi-bin Kan vector error. -/
abbrev Shadow3 : Prop :=
  ∀ (P : UniformPartition) {f : ℝ → ℝ} {M₂ : ℝ},
    0 ≤ M₂ →
    (∀ k : Fin P.N, ContDiffOn ℝ 2 f (Icc (P.bin k).a (P.bin k).b)) →
    (∀ k : Fin P.N, ∀ x ∈ Icc (P.bin k).a (P.bin k).b,
      |iteratedDerivWithin 2 f (Icc (P.bin k).a (P.bin k).b) x| ≤ M₂) →
    |∑ k ∈ Finset.range P.N, (P.h * (binAverage f (P.bin k) - f (P.bin k).midpoint))| ≤
      M₂ * P.L * P.h ^ 2 / 24 ∧
    ∀ k : Fin P.N, |multiBinKanVector P f k - f (P.bin k).midpoint| ≤ M₂ * P.h ^ 2 / 24

/-- Trapezoidal rule `O(h²)` error `M₂ (b - a)² / 12` and midpoint half-constant dominance. -/
abbrev Shadow4 : Prop :=
  (∀ (I : IntervalBin) {f : ℝ → ℝ} {M₂ : ℝ},
    ContDiffOn ℝ 2 f (Set.uIcc I.a I.b) →
    (∀ x, |iteratedDerivWithin 2 f (Set.uIcc I.a I.b) x| ≤ M₂) →
    |binAverage f I - trapezoidalAverage f I| ≤ M₂ * (I.b - I.a) ^ 2 / 12) ∧
  (∀ (I : IntervalBin) {M₂ : ℝ}, 0 ≤ M₂ →
    M₂ * (I.b - I.a) ^ 2 / 24 ≤ M₂ * (I.b - I.a) ^ 2 / 12)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := by
  intro hc I f M₂ hf hM
  exact (hc.2.1 I hf hM).1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate := by
  intro s1 s2 s3 s4
  refine ⟨s1, ?_, s3, s4⟩
  intro I f M₂ hf hM
  refine ⟨s2 I hf hM, ?_⟩
  intro κ hκ
  rw [lanValue_eq_binAverage f I κ hκ]
  exact s2 I hf hM

/-- SA-PASS anchor: `BinExample`, `CompositeError`, `MultiBin`, and `TrapezoidalRule` prove `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ⟨?_, ?_⟩⟩
  · intro I f
    exact ⟨binKernel_integral f I, binKernel_isCondKernelMap I,
      fun hm hi => isStochKanExtension_binKernel I f hm hi⟩
  · intro I f M₂ hf hM
    exact ⟨midpoint_quadrature_error I hf hM,
      fun κ hκ => midpoint_approximates_lanValue I hf hM κ hκ⟩
  · intro P f M₂ hM₂ hf hM
    exact ⟨composite_midpoint_integral_error P hM₂
        (fun k hk => hf ⟨k, hk⟩) (fun k hk => hM ⟨k, hk⟩),
      multiBinKanVector_midpoint_error P hf hM⟩
  · intro I f M₂ hf hM
    exact trapezoidal_approximates_binAverage I hf hM
  · intro I M₂ hM₂
    exact midpoint_error_le_half_trapezoidal_error I hM₂

end CpmProofs.Shadows.MidpointAndTrapezoidalQuadrature
