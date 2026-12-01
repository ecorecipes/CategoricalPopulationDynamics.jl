import CpmProofs.KanBridge

/-!
# SA-PASS shadow module: Conditional kernel disintegration and stochastic Kan bridge

Claim `cpm.kan-bridge`, from `CondKernel.lean` and `KanBridge.lean`. Separates:
1. Mathlib's `Measure.condKernel` on the graph pushforward yields `IsCondKernelMap`.
2. Any `IsCondKernelMap` yields set-integral and global integral factorisation.
3. `lanValue` from a conditional kernel satisfies `IsStochKanExtension` and global bridge factorisation.
4. Universal property: any two integrable stochastic Kan extensions agree `(D_*μ)`-almost everywhere.
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.ConditionalKernelKanBridge

open CategoryTheory ProbabilityTheory MeasureTheory
open CpmProofs

abbrev Candidate : Prop :=
  (∀ {X Y : Type} [MeasurableSpace X] [StandardBorelSpace X] [Nonempty X]
      [MeasurableSpace Y] [MeasurableEq Y]
      (D : X → Y), Measurable D → ∀ (μ : Measure X) [IsFiniteMeasure μ],
    IsCondKernelMap D μ ((μ.map (fun x => (D x, x))).condKernel)) ∧
  (∀ {X Y : Type} [MeasurableSpace X] [MeasurableSpace Y]
      {D : X → Y} {μ : Measure X} {κ : Kernel Y X},
    IsCondKernelMap D μ κ →
    ∀ {f : X → ℝ}, AEStronglyMeasurable f μ → Integrable f μ →
      (∀ {B : Set Y}, MeasurableSet B →
        ∫ x in D ⁻¹' B, f x ∂μ = ∫ y in B, (∫ x, f x ∂(κ y)) ∂(Measure.map D μ)) ∧
      (∫ x, f x ∂μ) = ∫ y, (∫ x, f x ∂(κ y)) ∂(Measure.map D μ)) ∧
  (∀ {X Y : MeasObj.{0}} (D : X → Y) (hD : Measurable D) (μ : Measure X) (κ : Kernel Y X),
    IsCondKernelMap D μ κ →
    ∀ (f : X → ℝ), AEStronglyMeasurable f μ → Integrable f μ →
      IsStochKanExtension D μ (lanValue D hD κ f) f ∧
      (∫ x, f x ∂μ) = ∫ y, lanValue D hD κ f y ∂(Measure.map D μ)) ∧
  (∀ {X Y : Type} [MeasurableSpace X] [MeasurableSpace Y]
      {D : X → Y} {μ : Measure X} {f Lf Lg : _},
    IsStochKanExtension D μ Lf f →
    IsStochKanExtension D μ Lg f →
    Integrable Lf (Measure.map D μ) →
    Integrable Lg (Measure.map D μ) →
    Lf =ᵐ[Measure.map D μ] Lg)

/-- `Measure.condKernel` on the graph pushforward satisfies one-variable disintegration. -/
abbrev Shadow1 : Prop :=
  ∀ {X Y : Type} [MeasurableSpace X] [StandardBorelSpace X] [Nonempty X]
      [MeasurableSpace Y] [MeasurableEq Y]
      (D : X → Y), Measurable D → ∀ (μ : Measure X) [IsFiniteMeasure μ],
    IsCondKernelMap D μ ((μ.map (fun x => (D x, x))).condKernel)

/-- Every conditional kernel satisfies set-integral and global integral factorisation. -/
abbrev Shadow2 : Prop :=
  ∀ {X Y : Type} [MeasurableSpace X] [MeasurableSpace Y]
      {D : X → Y} {μ : Measure X} {κ : Kernel Y X},
    IsCondKernelMap D μ κ →
    ∀ {f : X → ℝ}, AEStronglyMeasurable f μ → Integrable f μ →
      (∀ {B : Set Y}, MeasurableSet B →
        ∫ x in D ⁻¹' B, f x ∂μ = ∫ y in B, (∫ x, f x ∂(κ y)) ∂(Measure.map D μ)) ∧
      (∫ x, f x ∂μ) = ∫ y, (∫ x, f x ∂(κ y)) ∂(Measure.map D μ)

/-- `lanValue` from any conditional kernel satisfies `IsStochKanExtension`. -/
abbrev Shadow3 : Prop :=
  ∀ {X Y : MeasObj.{0}} (D : X → Y) (hD : Measurable D) (μ : Measure X) (κ : Kernel Y X),
    IsCondKernelMap D μ κ →
    ∀ (f : X → ℝ), AEStronglyMeasurable f μ → Integrable f μ →
      IsStochKanExtension D μ (lanValue D hD κ f) f

/-- Universal property: integrable stochastic Kan extensions are unique `(D_*μ)`-almost everywhere. -/
abbrev Shadow4 : Prop :=
  ∀ {X Y : Type} [MeasurableSpace X] [MeasurableSpace Y]
      {D : X → Y} {μ : Measure X} {f : X → ℝ} {Lf Lg : Y → ℝ},
    IsStochKanExtension D μ Lf f →
    IsStochKanExtension D μ Lg f →
    Integrable Lf (Measure.map D μ) →
    Integrable Lg (Measure.map D μ) →
    Lf =ᵐ[Measure.map D μ] Lg

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := by
  intro hc X Y D hD μ κ hκ f hf_m hf_i
  exact (hc.2.2.1 D hD μ κ hκ f hf_m hf_i).1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate := by
  intro s1 s2 s3 s4
  refine ⟨s1, s2, ?_, s4⟩
  intro X Y D hD μ κ hκ f hf_m hf_i
  refine ⟨s3 D hD μ κ hκ f hf_m hf_i, (s2 hκ hf_m hf_i).2⟩

/-- SA-PASS anchor: `CondKernel.lean` and `KanBridge.lean` prove `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨fun D hD μ => condKernel_isCondKernelMap D hD μ, ?_, ?_, ?_⟩
  · intro X Y _ _ D μ κ hκ f hf_m hf_i
    exact ⟨fun hB => hκ.setIntegral_factorization hf_m hf_i hB,
      hκ.integral_factorization hf_m hf_i⟩
  · intro X Y D hD μ κ hκ f hf_m hf_i
    exact ⟨lanValue_isStochKanExtension D hD μ κ hκ f hf_m hf_i,
      lan_eq_integral_of_condKernel D hD μ κ hκ f hf_m hf_i⟩
  · intro X Y _ _ D μ f Lf Lg hLf hLg hLf_i hLg_i
    exact IsStochKanExtension.ae_unique hLf hLg hLf_i hLg_i

end CpmProofs.Shadows.ConditionalKernelKanBridge
