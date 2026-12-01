import CpmProofs.Enriched

/-!
# SA-PASS shadow module: Enriched weighted colimits and canonical stochastic bridge

Claim `cpm.enriched-bridge`, from `StochSelfEnrichment.lean`, `WeightedColimit.lean`,
`EnrichedKanExtension.lean`, `EnrichedBridge.lean`, and `Enriched.lean`. Separates:
1. Pointwise measurability of `kernelHomObj` evaluation and set-evaluation maps.
2. Weighted-colimit naturality and canonical kernel / weighted-cocone point roundtrip.
3. Canonical abstract enriched Kan value collapses to `lanValue`, inherits global disintegration, and satisfies `IsStochKanExtension`.
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.EnrichedWeightedColimitBridge

open CategoryTheory Opposite ProbabilityTheory MeasureTheory
open scoped MonoidalCategory MonoidalClosed
open CpmProofs

abbrev Candidate : Prop :=
  (∀ (X Y : MeasObj.{0}) (x : X),
    Measurable (fun κ : kernelHomObj X Y => ((show Kernel X Y from κ) : X → Measure Y)) ∧
    Measurable (fun κ : kernelHomObj X Y => ((show Kernel X Y from κ) : X → Measure Y) x) ∧
    ∀ {s : Set Y}, MeasurableSet s →
      Measurable (fun κ : kernelHomObj X Y => (show Kernel X Y from κ) x s)) ∧
  ((∀ (V : Type) [Category.{0} V] [MonoidalCategory V] [MonoidalClosed V]
      {J : Type} [Category.{0} J]
      {C : Type} [Category.{0} C] [EnrichedOrdinaryCategory V C]
      (W : Jᵒᵖ ⥤ V) (F : J ⥤ C)
      [∀ X : C, HasWeightedCoconeObj (V := V) W F X]
      [∀ F₁ F₂ : Jᵒᵖ ⥤ V, CategoryTheory.Enriched.FunctorCategory.HasEnrichedHom V F₁ F₂]
      (colim : WeightedColimit (V := V) W F) {X Y : C} (f : X ⟶ Y),
      CategoryTheory.eHomWhiskerLeft V colim.obj f ≫ (colim.descIso (X := Y)).hom =
        (colim.descIso (X := X)).hom ≫ weightedCoconeMap (V := V) W F f) ∧
   (∀ [MonoidalCategory MeasObj.{0}] [MonoidalClosed MeasObj.{0}]
      {A : Type} [Category.{0} A] (F G : A ⥤ MeasObj.{0})
      (hHom : ∀ F₁ F₂ : Aᵒᵖ ⥤ MeasObj.{0},
        CategoryTheory.Enriched.FunctorCategory.HasEnrichedHom MeasObj.{0} F₁ F₂)
      [∀ (b X : MeasObj.{0}), HasPointwiseEnrichedLeftKanExtensionObj (V := MeasObj.{0}) F G b X]
      (lan : PointwiseEnrichedLeftKanExtension (V := MeasObj.{0}) F G)
      {b X : MeasObj.{0}} (e : lan.obj b ≅ b) (κ : b ⟶ X),
      PointwiseEnrichedLeftKanExtension.kernelFromWeightedPoint (F := F) (G := G) hHom lan b X
        (PointwiseEnrichedLeftKanExtension.weightedPointOfKernel (F := F) (G := G) hHom lan e κ) =
        e.hom ≫ κ ∧
      e.inv ≫ PointwiseEnrichedLeftKanExtension.kernelFromWeightedPoint (F := F) (G := G) hHom lan b X
        (PointwiseEnrichedLeftKanExtension.weightedPointOfKernel (F := F) (G := G) hHom lan e κ) = κ)) ∧
  (∀ [MonoidalCategory MeasObj.{0}] [MonoidalClosed MeasObj.{0}]
      {A : Type} [Category.{0} A] (F G : A ⥤ MeasObj.{0})
      {X Y : MeasObj.{0}}
      (hHom : ∀ F₁ F₂ : Aᵒᵖ ⥤ MeasObj.{0},
        CategoryTheory.Enriched.FunctorCategory.HasEnrichedHom MeasObj.{0} F₁ F₂)
      [∀ (b X' : MeasObj.{0}), HasPointwiseEnrichedLeftKanExtensionObj (V := MeasObj.{0}) F G b X']
      (D : X → Y) (hD : Measurable D) (μ : Measure X) (κ : Kernel Y X),
      IsCondKernelMap D μ κ →
      ∀ (f : X → ℝ), AEStronglyMeasurable f μ → Integrable f μ →
      ∀ (lan : PointwiseEnrichedLeftKanExtension (V := MeasObj.{0}) F G) (e : lan.obj Y ≅ Y),
    abstractLanValueOfKernelFromEnriched (F := F) (G := G) hHom lan e κ f = lanValue D hD κ f ∧
    (∫ x, f x ∂μ) =
      ∫ y, abstractLanValueOfKernelFromEnriched (F := F) (G := G) hHom lan e κ f y
        ∂(Measure.map D μ) ∧
    IsStochKanExtension D μ
      (abstractLanValueOfKernelFromEnriched (F := F) (G := G) hHom lan e κ f) f)

/-- Pointwise measurability of kernel-hom coercion, evaluation at `x`, and set evaluation on `s`. -/
abbrev Shadow1 : Prop :=
  ∀ (X Y : MeasObj.{0}) (x : X),
    Measurable (fun κ : kernelHomObj X Y => ((show Kernel X Y from κ) : X → Measure Y)) ∧
    Measurable (fun κ : kernelHomObj X Y => ((show Kernel X Y from κ) : X → Measure Y) x) ∧
    ∀ {s : Set Y}, MeasurableSet s →
      Measurable (fun κ : kernelHomObj X Y => (show Kernel X Y from κ) x s)

/-- Weighted-colimit naturality and canonical roundtrip between kernels and weighted-cocone points. -/
abbrev Shadow2 : Prop :=
  (∀ (V : Type) [Category.{0} V] [MonoidalCategory V] [MonoidalClosed V]
      {J : Type} [Category.{0} J]
      {C : Type} [Category.{0} C] [EnrichedOrdinaryCategory V C]
      (W : Jᵒᵖ ⥤ V) (F : J ⥤ C)
      [∀ X : C, HasWeightedCoconeObj (V := V) W F X]
      [∀ F₁ F₂ : Jᵒᵖ ⥤ V, CategoryTheory.Enriched.FunctorCategory.HasEnrichedHom V F₁ F₂]
      (colim : WeightedColimit (V := V) W F) {X Y : C} (f : X ⟶ Y),
    CategoryTheory.eHomWhiskerLeft V colim.obj f ≫ (colim.descIso (X := Y)).hom =
      (colim.descIso (X := X)).hom ≫ weightedCoconeMap (V := V) W F f) ∧
  (∀ [MonoidalCategory MeasObj.{0}] [MonoidalClosed MeasObj.{0}]
      {A : Type} [Category.{0} A] (F G : A ⥤ MeasObj.{0})
      (hHom : ∀ F₁ F₂ : Aᵒᵖ ⥤ MeasObj.{0},
        CategoryTheory.Enriched.FunctorCategory.HasEnrichedHom MeasObj.{0} F₁ F₂)
      [∀ (b X : MeasObj.{0}), HasPointwiseEnrichedLeftKanExtensionObj (V := MeasObj.{0}) F G b X]
      (lan : PointwiseEnrichedLeftKanExtension (V := MeasObj.{0}) F G)
      {b X : MeasObj.{0}} (e : lan.obj b ≅ b) (κ : b ⟶ X),
    PointwiseEnrichedLeftKanExtension.kernelFromWeightedPoint (F := F) (G := G) hHom lan b X
      (PointwiseEnrichedLeftKanExtension.weightedPointOfKernel (F := F) (G := G) hHom lan e κ) =
      e.hom ≫ κ ∧
    e.inv ≫ PointwiseEnrichedLeftKanExtension.kernelFromWeightedPoint (F := F) (G := G) hHom lan b X
      (PointwiseEnrichedLeftKanExtension.weightedPointOfKernel (F := F) (G := G) hHom lan e κ) = κ)

/-- The canonical enriched Kan value reduces to concrete `lanValue` (and thus inherits disintegration and `IsStochKanExtension`). -/
abbrev Shadow3 : Prop :=
  ∀ [MonoidalCategory MeasObj.{0}] [MonoidalClosed MeasObj.{0}]
      {A : Type} [Category.{0} A] (F G : A ⥤ MeasObj.{0})
      {X Y : MeasObj.{0}}
      (hHom : ∀ F₁ F₂ : Aᵒᵖ ⥤ MeasObj.{0},
        CategoryTheory.Enriched.FunctorCategory.HasEnrichedHom MeasObj.{0} F₁ F₂)
      [∀ (b X' : MeasObj.{0}), HasPointwiseEnrichedLeftKanExtensionObj (V := MeasObj.{0}) F G b X']
      (D : X → Y) (hD : Measurable D) (κ : Kernel Y X) (f : X → ℝ)
      (lan : PointwiseEnrichedLeftKanExtension (V := MeasObj.{0}) F G) (e : lan.obj Y ≅ Y),
    abstractLanValueOfKernelFromEnriched (F := F) (G := G) hHom lan e κ f = lanValue D hD κ f

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := by
  intro hc _ _ A _ F G X Y hHom _ D hD κ f lan e
  have h0 : IsCondKernelMap D (0 : Measure X) κ :=
    ⟨hD, by simp, fun g _ _ B _ => by simp⟩
  exact (hc.2.2 F G hHom D hD 0 κ h0 f (aestronglyMeasurable_zero_measure f) integrable_zero_measure lan e).1

theorem backward : Shadow1 → Shadow2 → Shadow3 → Candidate := by
  intro s1 s2 s3
  refine ⟨s1, s2, ?_⟩
  intro _ _ A _ F G X Y hHom _ D hD μ κ hκ f hf_meas hf_int lan e
  have heq := s3 F G hHom D hD κ f lan e
  refine ⟨heq, ?_, ?_⟩
  · rw [heq]
    exact lan_eq_integral_of_condKernel D hD μ κ hκ f hf_meas hf_int
  · rw [heq]
    exact lanValue_isStochKanExtension D hD μ κ hκ f hf_meas hf_int

/-- SA-PASS anchor: `StochSelfEnrichment`, `WeightedColimit`, `EnrichedKanExtension`, and `EnrichedBridge` prove `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ⟨?_, ?_⟩, ?_⟩
  · intro X Y x
    exact ⟨measurable_kernel_toFun X Y, measurable_kernel_eval X Y x,
      fun hs => measurable_kernel_apply X Y x hs⟩
  · intro V _ _ _ J _ C _ _ W F _ _ colim X Y f
    exact WeightedColimit.desc_hom_naturality V W F colim f
  · intro _ _ A _ F G hHom _ lan b X e κ
    exact ⟨PointwiseEnrichedLeftKanExtension.kernelFromWeightedPoint_weightedPointOfKernel
        (F := F) (G := G) hHom lan e κ,
      PointwiseEnrichedLeftKanExtension.inv_kernelFromWeightedPoint_weightedPointOfKernel
        (F := F) (G := G) hHom lan e κ⟩
  · intro _ _ A _ F G X Y hHom _ D hD μ κ hκ f hf_meas hf_int lan e
    exact ⟨abstractLanValueOfKernelFromEnriched_eq_lanValue (F := F) (G := G) hHom D hD κ f lan e,
      abstractLanValueOfKernelFromEnriched_integral_factorization
        (F := F) (G := G) hHom D hD μ κ hκ f hf_meas hf_int lan e,
      abstractLanValueOfKernelFromEnriched_isStochKanExtension
        (F := F) (G := G) hHom D hD μ κ hκ f hf_meas hf_int lan e⟩

end CpmProofs.Shadows.EnrichedWeightedColimitBridge
