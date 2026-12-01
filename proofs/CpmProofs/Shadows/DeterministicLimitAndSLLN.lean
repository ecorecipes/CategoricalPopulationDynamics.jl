import CpmProofs.MeasDet
import CpmProofs.StochConvergence
import CpmProofs.SpectralConvergence

/-!
# SA-PASS shadow module: Deterministic Kan limit, demographic SLLN, and spectral reduction

Claim `cpm.det-slln-spectral`, from `MeasDet.lean`, `StochConvergence.lean`, and
`SpectralConvergence.lean`. Separates:
1. Deterministic Kan extension strict uniqueness, `det` preservation, and `IsStochKanExtension` inclusion.
2. Quadrature gap between stochastic and deterministic Kan values (midpoint `O(h²)` and Simpson `O(h⁴)`).
3. Strong Law of Large Numbers demographic convergence of finite-`N` samples to kernel integration.
4. Matrix row-sum `O(h²)` midpoint bound and inherited dominant-eigenvalue convergence bound.
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.DeterministicLimitAndSLLN

open CategoryTheory ProbabilityTheory MeasureTheory Set Finset Filter
open CpmProofs

abbrev Candidate : Prop :=
  ((∀ {X Y : MeasObj.{0}} (s : Y → X) (hs : Measurable s) (f : X → ℝ) {Lf Lg : Y → ℝ},
      Lf = lanValueDet s hs f → Lg = lanValueDet s hs f → Lf = Lg) ∧
   (∀ {X Y : MeasObj.{0}} [MeasurableSingletonClass X] (D : X → Y) (hD : Measurable D)
      (s : Y → X) (hs : Measurable s) (f : X → ℝ) (y : Y),
      lanValue D hD (MeasObj.det s hs) f y = lanValueDet s hs f y) ∧
   (∀ {X Y : MeasObj.{0}} [MeasurableSingletonClass X] (D : X → Y), Measurable D →
      ∀ (s : Y → X) (hs : Measurable s) (μ : Measure X) (f : X → ℝ),
      Measurable f → Integrable f μ → D ∘ s = _root_.id → (∀ᵐ x ∂μ, s (D x) = x) →
      IsStochKanExtension D μ (lanValueDet s hs f) f)) ∧
  ((∀ (I : IntervalBin) {f : ℝ → ℝ} {M₂ : ℝ},
      ContDiffOn ℝ 2 f (Icc I.a I.b) →
      (∀ x ∈ Icc I.a I.b, |iteratedDerivWithin 2 f (Icc I.a I.b) x| ≤ M₂) →
      ∀ (κ : Kernel Unit ℝ), (∀ _u : Unit, (∫ x, f x ∂(κ ())) = binAverage f I) →
      |lanValue (X := ℝObj) (Y := unitObj) (fun _x : ℝ => ()) measurable_const κ f () -
        lanValueDet (X := ℝObj) (Y := unitObj) (fun _ => I.midpoint) measurable_const f ()| ≤
        M₂ * (I.b - I.a) ^ 2 / 24) ∧
   (∀ (I : IntervalBin) {f : ℝ → ℝ} {M₄ : ℝ},
      ContDiffOn ℝ 4 f (Icc I.a I.b) →
      (∀ x ∈ Icc I.a I.b, |iteratedDerivWithin 4 f (Icc I.a I.b) x| ≤ M₄) →
      |binAverage f I - simpsonAverage f I| ≤ M₄ * (I.b - I.a) ^ 4 / 720)) ∧
  (∀ {Ω : Type} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
      {A B : MeasObj.{0}} (κ : A ⟶ B) (f : B → ℝ) (x : A) (samples : ℕ → Ω → B),
    Integrable (fun ω => f (samples 0 ω)) P →
    Pairwise (fun i j : ℕ => IndepFun (fun ω => f (samples i ω)) (fun ω => f (samples j ω)) P) →
    (∀ i, IdentDistrib (fun ω => f (samples i ω)) (fun ω => f (samples 0 ω)) P P) →
    P[fun ω => f (samples 0 ω)] = integrateAlong κ f x →
    ∀ᵐ ω ∂P, Tendsto (fun n => (∑ i ∈ range n, f (samples i ω)) / ↑n)
      atTop (nhds (integrateAlong κ f x))) ∧
  (∀ (P : UniformPartition) {K : Fin P.N → ℝ → ℝ} {M₂ : ℝ},
    (∀ i k : Fin P.N, ContDiffOn ℝ 2 (K i) (Icc (P.bin k).a (P.bin k).b)) →
    (∀ i k : Fin P.N, ∀ x ∈ Icc (P.bin k).a (P.bin k).b,
      |iteratedDerivWithin 2 (K i) (Icc (P.bin k).a (P.bin k).b) x| ≤ M₂) →
    rowSumNormDist P (exactDiscretizationMatrix P K) (midpointDiscretizationMatrix P K) ≤
      M₂ * P.L * P.h ^ 2 / 24 ∧
    ∀ (dominantEigenvalue : Matrix (Fin P.N) (Fin P.N) ℝ → ℝ),
      (∀ A B, |dominantEigenvalue A - dominantEigenvalue B| ≤ rowSumNormDist P A B) →
      |dominantEigenvalue (exactDiscretizationMatrix P K) -
        dominantEigenvalue (midpointDiscretizationMatrix P K)| ≤ M₂ * P.L * P.h ^ 2 / 24)

/-- Deterministic Kan extensions are strictly unique, preserved by `det`, and satisfy `IsStochKanExtension`. -/
abbrev Shadow1 : Prop :=
  (∀ {X Y : MeasObj.{0}} (s : Y → X) (hs : Measurable s) (f : X → ℝ) {Lf Lg : Y → ℝ},
    Lf = lanValueDet s hs f → Lg = lanValueDet s hs f → Lf = Lg) ∧
  (∀ {X Y : MeasObj.{0}} [MeasurableSingletonClass X] (D : X → Y) (hD : Measurable D)
      (s : Y → X) (hs : Measurable s) (f : X → ℝ) (y : Y),
    lanValue D hD (MeasObj.det s hs) f y = lanValueDet s hs f y) ∧
  (∀ {X Y : MeasObj.{0}} [MeasurableSingletonClass X] (D : X → Y), Measurable D →
      ∀ (s : Y → X) (hs : Measurable s) (μ : Measure X) (f : X → ℝ),
    Measurable f → Integrable f μ → D ∘ s = _root_.id → (∀ᵐ x ∂μ, s (D x) = x) →
    IsStochKanExtension D μ (lanValueDet s hs f) f)

/-- Stochastic-vs-deterministic Kan discrepancy equals midpoint `O(h²)` or Simpson `O(h⁴)` quadrature error. -/
abbrev Shadow2 : Prop :=
  (∀ (I : IntervalBin) {f : ℝ → ℝ} {M₂ : ℝ},
    ContDiffOn ℝ 2 f (Icc I.a I.b) →
    (∀ x ∈ Icc I.a I.b, |iteratedDerivWithin 2 f (Icc I.a I.b) x| ≤ M₂) →
    ∀ (κ : Kernel Unit ℝ), (∀ _u : Unit, (∫ x, f x ∂(κ ())) = binAverage f I) →
    |lanValue (X := ℝObj) (Y := unitObj) (fun _x : ℝ => ()) measurable_const κ f () -
      lanValueDet (X := ℝObj) (Y := unitObj) (fun _ => I.midpoint) measurable_const f ()| ≤
      M₂ * (I.b - I.a) ^ 2 / 24) ∧
  (∀ (I : IntervalBin) {f : ℝ → ℝ} {M₄ : ℝ},
    ContDiffOn ℝ 4 f (Icc I.a I.b) →
    (∀ x ∈ Icc I.a I.b, |iteratedDerivWithin 4 f (Icc I.a I.b) x| ≤ M₄) →
    |binAverage f I - simpsonAverage f I| ≤ M₄ * (I.b - I.a) ^ 4 / 720)

/-- Demographic convergence via SLLN: empirical means of pairwise-independent samples converge a.s. to `integrateAlong`. -/
abbrev Shadow3 : Prop :=
  ∀ {Ω : Type} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
      {A B : MeasObj.{0}} (κ : A ⟶ B) (f : B → ℝ) (x : A) (samples : ℕ → Ω → B),
    Integrable (fun ω => f (samples 0 ω)) P →
    Pairwise (fun i j : ℕ => IndepFun (fun ω => f (samples i ω)) (fun ω => f (samples j ω)) P) →
    (∀ i, IdentDistrib (fun ω => f (samples i ω)) (fun ω => f (samples 0 ω)) P P) →
    P[fun ω => f (samples 0 ω)] = integrateAlong κ f x →
    ∀ᵐ ω ∂P, Tendsto (fun n => (∑ i ∈ range n, f (samples i ω)) / ↑n)
      atTop (nhds (integrateAlong κ f x))

/-- Exact and midpoint IPM matrices are `O(h²)` apart in row-sum norm. -/
abbrev Shadow4 : Prop :=
  ∀ (P : UniformPartition) {K : Fin P.N → ℝ → ℝ} {M₂ : ℝ},
    (∀ i k : Fin P.N, ContDiffOn ℝ 2 (K i) (Icc (P.bin k).a (P.bin k).b)) →
    (∀ i k : Fin P.N, ∀ x ∈ Icc (P.bin k).a (P.bin k).b,
      |iteratedDerivWithin 2 (K i) (Icc (P.bin k).a (P.bin k).b) x| ≤ M₂) →
    rowSumNormDist P (exactDiscretizationMatrix P K) (midpointDiscretizationMatrix P K) ≤
      M₂ * P.L * P.h ^ 2 / 24

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := by
  intro hc P K M₂ hf hM
  exact (hc.2.2.2 P hf hM).1

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate := by
  intro s1 s2 s3 s4
  refine ⟨s1, s2, s3, ?_⟩
  intro P K M₂ hf hM
  refine ⟨s4 P hf hM, ?_⟩
  intro dom hLip
  exact le_trans (hLip _ _) (s4 P hf hM)

/-- SA-PASS anchor: `MeasDet`, `StochConvergence`, and `SpectralConvergence` prove `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩
  · intro X Y s hs f Lf Lg h1 h2
    exact lanValueDet_unique s hs f h1 h2
  · intro X Y _ D hD s hs f y
    exact det_preserves_lanValue D hD s hs f y
  · intro X Y _ D hD s hs μ f hf hi hsec hret
    exact lanValue_det_isStochKanExtension D hD s hs μ f hf hi hsec hret
  · intro I f M₂ hf hM κ hκ
    exact det_vs_stoch_summary I hf hM κ hκ
  · intro I f M₄ hf hM
    exact stoch_vs_det_simpson I hf hM
  · intro Ω _ P _ A B κ f x samples hint hind hident hexp
    exact stoch_to_det_convergence κ f x samples hint hind hident hexp
  · intro P K M₂ hf hM
    exact ⟨rowSumNormDist_midpoint_le P hf hM,
      fun dom hLip => dominantEigenvalue_error_of_rowSumNorm_control P dom hLip hf hM⟩

end CpmProofs.Shadows.DeterministicLimitAndSLLN
