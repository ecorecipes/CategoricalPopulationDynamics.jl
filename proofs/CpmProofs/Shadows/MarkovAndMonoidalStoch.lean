import CpmProofs.MonoidalStoch
import CpmProofs.StochMarkov

/-!
# SA-PASS shadow module: Markov category axioms and monoidal category StochMarkov

Claim `cpm.markov-monoidal`, from `MarkovCat.lean`, `MonoidalStoch.lean`, and
`StochMarkov.lean`. Separates:
1. Markov category identities: involutive braiding, copy counit/cocommutativity, Markov discard naturality, parallel identity.
2. Structural isomorphisms in `MeasObj` and pointwise eval-curry roundtrip.
3. Naturality of the associator and PUnit left/right unitors on Markov kernels.
4. Pentagon and triangle coherence identities yielding the `MonoidalCategory StochMarkov` instance.
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.MarkovAndMonoidalStoch

open CategoryTheory ProbabilityTheory MeasureTheory
open CpmProofs

abbrev Candidate : Prop :=
  ((∀ (α β : Type) [MeasurableSpace α] [MeasurableSpace β],
      braidingKernel β α ∘ₖ braidingKernel α β = Kernel.id ∧
      (Kernel.id : Kernel α α) ∥ₖ (Kernel.id : Kernel β β) = Kernel.id) ∧
   (∀ (α : Type) [MeasurableSpace α],
      Kernel.map (Kernel.copy α) Prod.fst = Kernel.id ∧
      Kernel.map (Kernel.copy α) Prod.snd = Kernel.id ∧
      Kernel.swapRight (Kernel.copy α) = Kernel.copy α) ∧
   (∀ {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
      (κ : Kernel α β) [IsMarkovKernel κ],
      Kernel.discard.{0, 0} β ∘ₖ κ = Kernel.discard.{0, 0} α)) ∧
  ((∀ (X Y Z : MeasObj.{0}),
      Nonempty ((X.tensor Y).tensor Z ≅ X.tensor (Y.tensor Z)) ∧
      Nonempty (MeasObj.unit.tensor X ≅ X) ∧
      Nonempty (X.tensor MeasObj.unit ≅ X) ∧
      Nonempty (X.tensor Y ≅ Y.tensor X)) ∧
   (∀ {X Y Z : MeasObj.{0}} (κ : Kernel (X.tensor Y) Z)
      (h_joint : Measurable (fun p : (X.tensor (kernelHomObj X Z)) =>
        ((show Kernel X Z from p.2) : X → Measure Z) p.1))
      (x : X) (y : Y),
      evalKernel X Z h_joint (x, fiberKernel κ y) = κ (x, y))) ∧
  ((∀ {X₁ X₂ X₃ Y₁ Y₂ Y₃ : Type}
      [MeasurableSpace X₁] [MeasurableSpace X₂] [MeasurableSpace X₃]
      [MeasurableSpace Y₁] [MeasurableSpace Y₂] [MeasurableSpace Y₃]
      (f₁ : Kernel X₁ Y₁) (f₂ : Kernel X₂ Y₂) (f₃ : Kernel X₃ Y₃)
      [IsMarkovKernel f₁] [IsMarkovKernel f₂] [IsMarkovKernel f₃],
      assocKernel Y₁ Y₂ Y₃ ∘ₖ ((f₁ ∥ₖ f₂) ∥ₖ f₃) =
        (f₁ ∥ₖ (f₂ ∥ₖ f₃)) ∘ₖ assocKernel X₁ X₂ X₃) ∧
   (∀ {X Y : Type} [MeasurableSpace X] [MeasurableSpace Y]
      (f : Kernel X Y) [IsMarkovKernel f],
      punitLeftUnitorKernel.{0} Y ∘ₖ ((Kernel.id : Kernel PUnit.{1} PUnit.{1}) ∥ₖ f) =
        f ∘ₖ punitLeftUnitorKernel.{0} X ∧
      punitRightUnitorKernel.{0} Y ∘ₖ (f ∥ₖ (Kernel.id : Kernel PUnit.{1} PUnit.{1})) =
        f ∘ₖ punitRightUnitorKernel.{0} X)) ∧
  ((∀ {W X Y Z : Type}
      [MeasurableSpace W] [MeasurableSpace X] [MeasurableSpace Y] [MeasurableSpace Z],
      ((Kernel.id : Kernel W W) ∥ₖ assocKernel X Y Z) ∘ₖ assocKernel W (X × Y) Z ∘ₖ
        (assocKernel W X Y ∥ₖ (Kernel.id : Kernel Z Z)) =
          assocKernel W X (Y × Z) ∘ₖ assocKernel (W × X) Y Z) ∧
   (∀ {X Y : Type} [MeasurableSpace X] [MeasurableSpace Y],
      ((Kernel.id : Kernel X X) ∥ₖ punitLeftUnitorKernel.{0} Y) ∘ₖ assocKernel X PUnit.{1} Y =
        punitRightUnitorKernel.{0} X ∥ₖ (Kernel.id : Kernel Y Y)) ∧
   Nonempty (MonoidalCategory StochMarkov.{0}))

/-- Markov category identities: involutive braiding, copy counit/cocommutativity, Markov discard naturality, parallel identity. -/
abbrev Shadow1 : Prop :=
  (∀ (α β : Type) [MeasurableSpace α] [MeasurableSpace β],
    braidingKernel β α ∘ₖ braidingKernel α β = Kernel.id ∧
    (Kernel.id : Kernel α α) ∥ₖ (Kernel.id : Kernel β β) = Kernel.id) ∧
  (∀ (α : Type) [MeasurableSpace α],
    Kernel.map (Kernel.copy α) Prod.fst = Kernel.id ∧
    Kernel.map (Kernel.copy α) Prod.snd = Kernel.id ∧
    Kernel.swapRight (Kernel.copy α) = Kernel.copy α) ∧
  (∀ {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
      (κ : Kernel α β) [IsMarkovKernel κ],
    Kernel.discard.{0, 0} β ∘ₖ κ = Kernel.discard.{0, 0} α)

/-- Structural monoidal isomorphisms in `MeasObj` and pointwise eval-curry roundtrip. -/
abbrev Shadow2 : Prop :=
  (∀ (X Y Z : MeasObj.{0}),
    Nonempty ((X.tensor Y).tensor Z ≅ X.tensor (Y.tensor Z)) ∧
    Nonempty (MeasObj.unit.tensor X ≅ X) ∧
    Nonempty (X.tensor MeasObj.unit ≅ X) ∧
    Nonempty (X.tensor Y ≅ Y.tensor X)) ∧
  (∀ {X Y Z : MeasObj.{0}} (κ : Kernel (X.tensor Y) Z)
      (h_joint : Measurable (fun p : (X.tensor (kernelHomObj X Z)) =>
        ((show Kernel X Z from p.2) : X → Measure Z) p.1))
      (x : X) (y : Y),
    evalKernel X Z h_joint (x, fiberKernel κ y) = κ (x, y))

/-- Naturality of the associator and left/right PUnit unitors for Markov kernels. -/
abbrev Shadow3 : Prop :=
  (∀ {X₁ X₂ X₃ Y₁ Y₂ Y₃ : Type}
      [MeasurableSpace X₁] [MeasurableSpace X₂] [MeasurableSpace X₃]
      [MeasurableSpace Y₁] [MeasurableSpace Y₂] [MeasurableSpace Y₃]
      (f₁ : Kernel X₁ Y₁) (f₂ : Kernel X₂ Y₂) (f₃ : Kernel X₃ Y₃)
      [IsMarkovKernel f₁] [IsMarkovKernel f₂] [IsMarkovKernel f₃],
    assocKernel Y₁ Y₂ Y₃ ∘ₖ ((f₁ ∥ₖ f₂) ∥ₖ f₃) =
      (f₁ ∥ₖ (f₂ ∥ₖ f₃)) ∘ₖ assocKernel X₁ X₂ X₃) ∧
  (∀ {X Y : Type} [MeasurableSpace X] [MeasurableSpace Y]
      (f : Kernel X Y) [IsMarkovKernel f],
    punitLeftUnitorKernel.{0} Y ∘ₖ ((Kernel.id : Kernel PUnit.{1} PUnit.{1}) ∥ₖ f) =
      f ∘ₖ punitLeftUnitorKernel.{0} X ∧
    punitRightUnitorKernel.{0} Y ∘ₖ (f ∥ₖ (Kernel.id : Kernel PUnit.{1} PUnit.{1})) =
      f ∘ₖ punitRightUnitorKernel.{0} X)

/-- Pentagon and triangle coherence equations and `MonoidalCategory StochMarkov`. -/
abbrev Shadow4 : Prop :=
  (∀ {W X Y Z : Type}
      [MeasurableSpace W] [MeasurableSpace X] [MeasurableSpace Y] [MeasurableSpace Z],
    ((Kernel.id : Kernel W W) ∥ₖ assocKernel X Y Z) ∘ₖ assocKernel W (X × Y) Z ∘ₖ
      (assocKernel W X Y ∥ₖ (Kernel.id : Kernel Z Z)) =
        assocKernel W X (Y × Z) ∘ₖ assocKernel (W × X) Y Z) ∧
  (∀ {X Y : Type} [MeasurableSpace X] [MeasurableSpace Y],
    ((Kernel.id : Kernel X X) ∥ₖ punitLeftUnitorKernel.{0} Y) ∘ₖ assocKernel X PUnit.{1} Y =
      punitRightUnitorKernel.{0} X ∥ₖ (Kernel.id : Kernel Y Y)) ∧
  Nonempty (MonoidalCategory StochMarkov.{0})

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate := by
  intro s1 s2 s3 s4
  exact ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `MarkovCat`, `MonoidalStoch`, and `StochMarkov` prove `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_, ⟨StochMarkov.monoidalCategory⟩⟩⟩
  · intro α β _ _
    exact ⟨braiding_comp_braiding α β, parallelComp_id_id α β⟩
  · intro α _
    exact ⟨copy_map_fst α, copy_map_snd α, copy_swap α⟩
  · intro α β _ _ κ _
    exact comp_discard_of_markov κ
  · intro X Y Z
    exact ⟨⟨assocIso X Y Z⟩, ⟨leftUnitorIso X⟩, ⟨rightUnitorIso X⟩, ⟨braidingIso X Y⟩⟩
  · intro X Y Z κ hj x y
    exact eval_curry_roundtrip κ hj x y
  · intro X₁ X₂ X₃ Y₁ Y₂ Y₃ _ _ _ _ _ _ f₁ f₂ f₃ _ _ _
    exact assocKernel_naturality_type f₁ f₂ f₃
  · intro X Y _ _ f _
    exact ⟨punitLeftUnitor_naturality_type f, punitRightUnitor_naturality_type f⟩
  · intro W X Y Z _ _ _ _
    exact pentagon_type
  · intro X Y _ _
    exact triangle_type

end CpmProofs.Shadows.MarkovAndMonoidalStoch
