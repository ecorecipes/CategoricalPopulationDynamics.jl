import CpmProofs.Adjunction

/-!
# SA-PASS shadow module: Categorical adjunction chain, naturality, and flatness

Claim `cpm.adjunction-flatness`, from `Adjunction.lean`. Separates:
1. Unit factorisation of `homEquiv` and left/right triangle (round-trip) identities.
2. Naturality of unit and counit across morphisms.
3. Full faithfulness implies unit/counit natural isomorphisms.
4. Adjointness, representable flatness of right adjoints, and preservation of finite limits.
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.AdjunctionAndFlatness

open CategoryTheory Limits

abbrev Candidate : Prop :=
  (∀ {C E : Type} [Category.{0} C] [Category.{0} E] {F : C ⥤ E} {G : E ⥤ C}
      (adj : F ⊣ G),
    (∀ {X : C} {Y : E} (f : F.obj X ⟶ Y), adj.homEquiv X Y f = adj.unit.app X ≫ G.map f) ∧
    (∀ X : C, F.map (adj.unit.app X) ≫ adj.counit.app (F.obj X) = 𝟙 (F.obj X)) ∧
    (∀ Y : E, adj.unit.app (G.obj Y) ≫ G.map (adj.counit.app Y) = 𝟙 (G.obj Y))) ∧
  (∀ {C E : Type} [Category.{0} C] [Category.{0} E] {F : C ⥤ E} {G : E ⥤ C}
      (adj : F ⊣ G),
    (∀ {X Y : C} (f : X ⟶ Y), (𝟭 C).map f ≫ adj.unit.app Y = adj.unit.app X ≫ (F ⋙ G).map f) ∧
    (∀ {X Y : E} (f : X ⟶ Y), (G ⋙ F).map f ≫ adj.counit.app Y = adj.counit.app X ≫ f)) ∧
  (∀ {C E : Type} [Category.{0} C] [Category.{0} E] (F : C ⥤ E) (G : E ⥤ C)
      (adj : F ⊣ G),
    ([G.Full] → [G.Faithful] → IsIso adj.counit) ∧
    ([F.Full] → [F.Faithful] → IsIso adj.unit)) ∧
  ((∀ {C E : Type} [Category.{0} C] [Category.{0} E] (F : C ⥤ E) (G : E ⥤ C),
      (F ⊣ G) → F.IsLeftAdjoint ∧ G.IsRightAdjoint) ∧
   (∀ {C D : Type} [Category.{0} C] [Category.{0} D] (F : C ⥤ D),
      [F.IsRightAdjoint] → RepresentablyFlat F ∧ Nonempty (PreservesFiniteLimits F)))

/-- Unit factorisation and left/right triangle (round-trip) identities. -/
abbrev Shadow1 : Prop :=
  ∀ {C E : Type} [Category.{0} C] [Category.{0} E] {F : C ⥤ E} {G : E ⥤ C}
      (adj : F ⊣ G),
    (∀ {X : C} {Y : E} (f : F.obj X ⟶ Y), adj.homEquiv X Y f = adj.unit.app X ≫ G.map f) ∧
    (∀ X : C, F.map (adj.unit.app X) ≫ adj.counit.app (F.obj X) = 𝟙 (F.obj X)) ∧
    (∀ Y : E, adj.unit.app (G.obj Y) ≫ G.map (adj.counit.app Y) = 𝟙 (G.obj Y))

/-- Naturality of the adjunction unit and counit transformations. -/
abbrev Shadow2 : Prop :=
  ∀ {C E : Type} [Category.{0} C] [Category.{0} E] {F : C ⥤ E} {G : E ⥤ C}
      (adj : F ⊣ G),
    (∀ {X Y : C} (f : X ⟶ Y), (𝟭 C).map f ≫ adj.unit.app Y = adj.unit.app X ≫ (F ⋙ G).map f) ∧
    (∀ {X Y : E} (f : X ⟶ Y), (G ⋙ F).map f ≫ adj.counit.app Y = adj.counit.app X ≫ f)

/-- Full faithfulness of `G` (resp. `F`) forces the counit (resp. unit) to be an isomorphism. -/
abbrev Shadow3 : Prop :=
  ∀ {C E : Type} [Category.{0} C] [Category.{0} E] (F : C ⥤ E) (G : E ⥤ C)
      (adj : F ⊣ G),
    ([G.Full] → [G.Faithful] → IsIso adj.counit) ∧
    ([F.Full] → [F.Faithful] → IsIso adj.unit)

/-- Adjoint functors satisfy `IsLeftAdjoint`/`IsRightAdjoint`; right adjoints are representably flat and preserve finite limits. -/
abbrev Shadow4 : Prop :=
  (∀ {C E : Type} [Category.{0} C] [Category.{0} E] (F : C ⥤ E) (G : E ⥤ C),
    (F ⊣ G) → F.IsLeftAdjoint ∧ G.IsRightAdjoint) ∧
  (∀ {C D : Type} [Category.{0} C] [Category.{0} D] (F : C ⥤ D),
    [F.IsRightAdjoint] → RepresentablyFlat F ∧ Nonempty (PreservesFiniteLimits F))

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate := by
  intro s1 s2 s3 s4
  exact ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `Adjunction.lean` proves `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ⟨?_, ?_⟩⟩
  · intro C E _ _ F G adj
    exact ⟨fun f => homEquiv_eq_unit_comp_map adj f,
      fun X => left_triangle_identity adj X,
      fun Y => right_triangle_identity adj Y⟩
  · intro C E _ _ F G adj
    exact ⟨fun f => unit_naturality adj f, fun f => counit_naturality adj f⟩
  · intro C E _ _ F G adj
    exact ⟨counit_iso_when_G_fully_faithful F G adj,
      unit_iso_when_F_fully_faithful F G adj⟩
  · intro C E _ _ F G adj
    exact ⟨is_left_adjoint_of_adjunction F G adj, is_right_adjoint_of_adjunction F G adj⟩
  · intro C D _ _ F _
    haveI : RepresentablyFlat F := flat_of_right_adjoint F
    exact ⟨this, ⟨flat_preserves_finite_limits F⟩⟩

end CpmProofs.Shadows.AdjunctionAndFlatness
