import CpmProofs.Integration

/-!
# SA-PASS shadow module: Stochastic category composition and kernel integration

Claim `cpm.stoch-integration`, from `StochCat.lean` and `Integration.lean`. Separates:
1. Associativity of kernel composition in `MeasObj` and functoriality of `MeasObj.det`.
2. Integration along deterministic kernels recovers function composition (`integrateAlong_det`).
3. Integration along composite kernels equals iterated integration (`integrateAlong_comp`).
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.StochCategoryAndIntegration

open CategoryTheory ProbabilityTheory MeasureTheory
open CpmProofs

abbrev Candidate : Prop :=
  ((∀ {W X Y Z : MeasObj.{0}} (κ : W ⟶ X) (η : X ⟶ Y) (θ : Y ⟶ Z),
      (κ ≫ η) ≫ θ = κ ≫ (η ≫ θ)) ∧
   (∀ {X Y Z : MeasObj.{0}} (f : X → Y) (g : Y → Z) (hf : Measurable f) (hg : Measurable g),
      MeasObj.det (g ∘ f) (hg.comp hf) = MeasObj.det f hf ≫ MeasObj.det g hg)) ∧
  (∀ {X Y : MeasObj.{0}} [MeasurableSingletonClass Y]
      (f : X → Y) (hf : Measurable f) (g : Y → ℝ),
    integrateAlong (MeasObj.det f hf) g = g ∘ f) ∧
  (∀ {X Y Z : MeasObj.{0}} (κ : X ⟶ Y) (η : Y ⟶ Z) (f : Z → ℝ),
    (∀ x, Integrable f ((η ∘ₖ κ) x)) →
    integrateAlong (κ ≫ η) f = fun x => ∫ y, integrateAlong η f y ∂(κ x))

/-- Kernel composition is associative and `det` preserves composition of measurable maps. -/
abbrev Shadow1 : Prop :=
  (∀ {W X Y Z : MeasObj.{0}} (κ : W ⟶ X) (η : X ⟶ Y) (θ : Y ⟶ Z),
    (κ ≫ η) ≫ θ = κ ≫ (η ≫ θ)) ∧
  (∀ {X Y Z : MeasObj.{0}} (f : X → Y) (g : Y → Z) (hf : Measurable f) (hg : Measurable g),
    MeasObj.det (g ∘ f) (hg.comp hf) = MeasObj.det f hf ≫ MeasObj.det g hg)

/-- Integrating an observable against a deterministic Dirac kernel evaluates `g ∘ f`. -/
abbrev Shadow2 : Prop :=
  ∀ {X Y : MeasObj.{0}} [MeasurableSingletonClass Y]
      (f : X → Y) (hf : Measurable f) (g : Y → ℝ),
    (fun x => ∫ y, g y ∂(MeasObj.det f hf x)) = g ∘ f

/-- Integrating along a composite kernel `κ ≫ η` equals iterated integration. -/
abbrev Shadow3 : Prop :=
  ∀ {X Y Z : MeasObj.{0}} (κ : X ⟶ Y) (η : Y ⟶ Z) (f : Z → ℝ),
    (∀ x, Integrable f ((η ∘ₖ κ) x)) →
    integrateAlong (κ ≫ η) f = fun x => ∫ y, integrateAlong η f y ∂(κ x)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Candidate := by
  intro s1 s2 s3
  exact ⟨s1, s2, s3⟩

/-- SA-PASS anchor: `StochCat.lean` and `Integration.lean` prove `Candidate`. -/
theorem anchor : Candidate :=
  ⟨⟨fun κ η θ => MeasObj.comp_assoc_placeholder κ η θ,
    fun f g hf hg => MeasObj.det_comp_placeholder f g hf hg⟩,
   fun f hf g => integrateAlong_det f hf g,
   fun κ η f hint => integrateAlong_comp κ η f hint⟩

end CpmProofs.Shadows.StochCategoryAndIntegration
