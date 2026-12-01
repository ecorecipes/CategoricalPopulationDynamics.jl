import CpmProofs.Dispersal
import CpmProofs.KernelAlgebra

/-!
# SA-PASS shadow module: Symmetric dispersal Kronecker laws and kernel algebra

Claim `cpm.dispersal-algebra`, from `Dispersal.lean` and `KernelAlgebra.lean`. Separates:
1. Kronecker mixed-product law and eigenvector/eigenvalue factorisation.
2. Additive commutative monoid laws and linearity of stratification over local kernels.
3. Commutativity of stratification and coarsening under both re-indexing and fibre aggregation.
4. Non-recoverability of additive sub-kernel decompositions.
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.DispersalAndKernelAlgebra

open Matrix Finset

abbrev Candidate : Prop :=
  ((∀ {l m n o p q α : Type} [Fintype m] [DecidableEq m] [Fintype p] [DecidableEq p]
      [CommSemiring α] (A : Matrix l m α) (B : Matrix m n α)
      (C : Matrix o p α) (D' : Matrix p q α),
      kroneckerMap (· * ·) (A * B) (C * D') =
        kroneckerMap (· * ·) A C * kroneckerMap (· * ·) B D') ∧
   (∀ {n p α : Type} [Fintype n] [DecidableEq n] [Fintype p] [DecidableEq p] [CommSemiring α]
      (D_mat : Matrix n n α) (A_mat : Matrix p p α)
      (v : Matrix n (Fin 1) α) (w : Matrix p (Fin 1) α) (d a : α),
      D_mat * v = v.map (d * ·) → A_mat * w = w.map (a * ·) →
      kroneckerMap (· * ·) D_mat A_mat * kroneckerMap (· * ·) v w =
        (kroneckerMap (· * ·) v w).map (d * a * ·))) ∧
  ((∀ {M : Type} [AddCommMonoid M] (K₁ K₂ K₃ : M),
      K₁ + K₂ = K₂ + K₁ ∧ K₁ + K₂ + K₃ = K₁ + (K₂ + K₃) ∧ K₁ + 0 = K₁ ∧ 0 + K₁ = K₁) ∧
   (∀ {α P S : Type} [CommSemiring α] (D : P → P → α) (c : α) (A₁ A₂ : S → S → α),
      stratified D (fun s₁ s₂ => A₁ s₁ s₂ + A₂ s₁ s₂) =
        (fun ps₁ ps₂ => stratified D A₁ ps₁ ps₂ + stratified D A₂ ps₁ ps₂) ∧
      stratified D (fun (_ _ : S) => (0 : α)) = (fun (_ _ : P × S) => (0 : α)) ∧
      stratified D (fun s₁ s₂ => c * A₁ s₁ s₂) = (fun ps₁ ps₂ => c * stratified D A₁ ps₁ ps₂))) ∧
  ((∀ {α P S S' : Type} [CommSemiring α] (D : P → P → α) (A : S → S → α) (f : S' → S),
      (fun (ps₁ : P × S') (ps₂ : P × S') => stratified D A (ps₁.1, f ps₁.2) (ps₂.1, f ps₂.2)) =
        stratified D (fun s₁ s₂ => A (f s₁) (f s₂))) ∧
   (∀ {α P S T : Type} [CommSemiring α] [Fintype S] [DecidableEq T]
      (D : P → P → α) (A : S → S → α) (f : S → T),
      (fun (pt₁ : P × T) (pt₂ : P × T) =>
        ∑ s₁ ∈ Finset.univ.filter (fun s => f s = pt₁.2),
        ∑ s₂ ∈ Finset.univ.filter (fun s => f s = pt₂.2),
          stratified D A (pt₁.1, s₁) (pt₂.1, s₂)) =
        stratified D (aggregate A f))) ∧
  (∀ {M : Type} [AddCommMonoid M] (A B C D_val : M),
    (A + B = C + D_val → A ≠ C → ∃ X Y : M, X + Y = A + B ∧ X ≠ A) ∧
    (A ≠ 0 → A + 0 = 0 + A ∧ A ≠ 0))

/-- Kronecker mixed-product identity and tensor-product eigenvector/eigenvalue factorisation. -/
abbrev Shadow1 : Prop :=
  (∀ {l m n o p q α : Type} [Fintype m] [DecidableEq m] [Fintype p] [DecidableEq p]
      [CommSemiring α] (A : Matrix l m α) (B : Matrix m n α)
      (C : Matrix o p α) (D' : Matrix p q α),
    kroneckerMap (· * ·) (A * B) (C * D') =
      kroneckerMap (· * ·) A C * kroneckerMap (· * ·) B D') ∧
  (∀ {n p α : Type} [Fintype n] [DecidableEq n] [Fintype p] [DecidableEq p] [CommSemiring α]
      (D_mat : Matrix n n α) (A_mat : Matrix p p α)
      (v : Matrix n (Fin 1) α) (w : Matrix p (Fin 1) α) (d a : α),
    D_mat * v = v.map (d * ·) → A_mat * w = w.map (a * ·) →
    kroneckerMap (· * ·) D_mat A_mat * kroneckerMap (· * ·) v w =
      (kroneckerMap (· * ·) v w).map (d * a * ·))

/-- Additive commutative monoid laws for kernels and linearity of `stratified` in local dynamics. -/
abbrev Shadow2 : Prop :=
  (∀ {M : Type} [AddCommMonoid M] (K₁ K₂ K₃ : M),
    K₁ + K₂ = K₂ + K₁ ∧ K₁ + K₂ + K₃ = K₁ + (K₂ + K₃) ∧ K₁ + 0 = K₁ ∧ 0 + K₁ = K₁) ∧
  (∀ {α P S : Type} [CommSemiring α] (D : P → P → α) (c : α) (A₁ A₂ : S → S → α),
    stratified D (fun s₁ s₂ => A₁ s₁ s₂ + A₂ s₁ s₂) =
      (fun ps₁ ps₂ => stratified D A₁ ps₁ ps₂ + stratified D A₂ ps₁ ps₂) ∧
    stratified D (fun (_ _ : S) => (0 : α)) = (fun (_ _ : P × S) => (0 : α)) ∧
    stratified D (fun s₁ s₂ => c * A₁ s₁ s₂) = (fun ps₁ ps₂ => c * stratified D A₁ ps₁ ps₂))

/-- Stratification commutes with both pullback re-indexing and pushforward fibre aggregation. -/
abbrev Shadow3 : Prop :=
  (∀ {α P S S' : Type} [CommSemiring α] (D : P → P → α) (A : S → S → α) (f : S' → S),
    (fun (ps₁ : P × S') (ps₂ : P × S') => stratified D A (ps₁.1, f ps₁.2) (ps₂.1, f ps₂.2)) =
      stratified D (fun s₁ s₂ => A (f s₁) (f s₂))) ∧
  (∀ {α P S T : Type} [CommSemiring α] [Fintype S] [DecidableEq T]
      (D : P → P → α) (A : S → S → α) (f : S → T),
    (fun (pt₁ : P × T) (pt₂ : P × T) =>
      ∑ s₁ ∈ Finset.univ.filter (fun s => f s = pt₁.2),
      ∑ s₂ ∈ Finset.univ.filter (fun s => f s = pt₂.2),
        stratified D A (pt₁.1, s₁) (pt₂.1, s₂)) =
      stratified D (aggregate A f))

/-- Additive sub-decompositions are not recoverable from an aggregated kernel alone. -/
abbrev Shadow4 : Prop :=
  ∀ {M : Type} [AddCommMonoid M] (A B C D_val : M),
    (A + B = C + D_val → A ≠ C → ∃ X Y : M, X + Y = A + B ∧ X ≠ A) ∧
    (A ≠ 0 → A + 0 = 0 + A ∧ A ≠ 0)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate := by
  intro s1 s2 s3 s4
  exact ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `Dispersal.lean` and `KernelAlgebra.lean` prove `Candidate`. -/
theorem anchor : Candidate :=
  ⟨⟨fun A B C D' => kronecker_mixed_product A B C D',
    fun Dm Am v w d a hv hw => kronecker_eigenvector_eigenvalue Dm Am v w d a hv hw⟩,
   ⟨fun K₁ K₂ K₃ => ⟨kernel_addition_comm K₁ K₂, kernel_addition_assoc K₁ K₂ K₃,
      kernel_addition_zero_right K₁, kernel_addition_zero_left K₁⟩,
    fun D c A₁ A₂ => ⟨stratify_distributes_add D A₁ A₂, stratify_zero D, stratify_smul D c A₁⟩⟩,
   ⟨fun D A f => stratify_coarsen_comm_reindex D A f,
    fun D A f => stratify_coarsen_comm_aggregate D A f⟩,
   fun A B C D_val => ⟨fun hs hn => decomposition_not_recoverable A B C D_val hs hn,
     fun h => trivial_alternative_decomposition A h⟩⟩

end CpmProofs.Shadows.DispersalAndKernelAlgebra
