import CpmProofs.EnvStochastic
import Mathlib.Logic.Equiv.Fin.Basic

/-!

*Source: `RandCategory.lean`*

## Part 19: The Rand Construction — Random Dynamical Systems over a Category

Given a category **C**, **Rand(C)** has the same objects as **C**, morphisms given by
probability distributions over `Hom_C(X, Y)`, independent-draw composition, and Dirac
identities.

This module formalises `Rand(Mat)` over finite real matrices:

| # | Result | Status |
|---|--------|--------|
| 103 | `RandMorph` — morphism in Rand(Mat): probability distribution over matrices | Proved |
| 104 | `diracEmbed` & `diracEmbed_injective` — faithful Dirac embedding `δ : Mat → Rand(Mat)` | Proved |
| 105 | `randExpect` — expectation functor `E : Rand(Mat) → Mat` | Proved |
| 106 | `dirac_expect_roundtrip` — `E[δ(A)] = A` (retraction / left inverse) | Proved |
| 107 | `rand_identity_expect` — `E[δ(I)] = I` | Proved |
| 108 | `randComp` & `randExpect_comp` — expectation preserves independent composition | Proved |
| 109 | `tuljapurkar_spectral_contraction` & `tuljapurkar_dirac_eq` — Jensen contraction under `Rand` | Proved |
| 110 | `randExpect_linear_comm` — linear discretisation operators commute with `Rand` | Proved |
-/

set_option autoImplicit false

open CategoryTheory
open MeasureTheory
open Finset

namespace CpmProofs

/-- **Result 103.** A morphism in `Rand(Mat_n)`: a finite probability distribution over
`n × n` real matrices. -/
structure RandMorph (n : ℕ) (n_env : ℕ) where
  /-- The `n_env` possible morphisms (matrices) in the base category. -/
  morphisms : Fin n_env → Matrix (Fin n) (Fin n) ℝ
  /-- Probability weights on the morphisms. -/
  weights : Fin n_env → ℝ
  /-- Weights are nonnegative. -/
  weights_nonneg : ∀ i : Fin n_env, 0 ≤ weights i
  /-- Weights form a proper probability distribution (sum to 1). -/
  weights_sum : ∑ i : Fin n_env, weights i = 1

/-- **Result 104.** Dirac embedding `δ : Mat → Rand(Mat)`. -/
def diracEmbed {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : RandMorph n 1 where
  morphisms := fun _ => A
  weights := fun _ => 1
  weights_nonneg := fun _ => zero_le_one
  weights_sum := by simp

/-- **Result 104b.** Faithfulness of `diracEmbed`: distinct matrices map to distinct
point-mass `RandMorph`s. -/
theorem diracEmbed_injective {n : ℕ} :
    Function.Injective (diracEmbed (n := n)) := by
  intro A B h
  have hm := congrArg RandMorph.morphisms h
  exact congrFun hm ⟨0, Nat.zero_lt_one⟩

/-- **Result 105.** Expectation (marginalisation) functor `E[·] : Rand(Mat) → Mat`. -/
noncomputable def randExpect {n : ℕ} {n_env : ℕ} (rm : RandMorph n n_env) :
    Matrix (Fin n) (Fin n) ℝ :=
  envMeanKernel n_env rm.morphisms rm.weights

/-- **Result 106.** Left inverse: `E[δ(A)] = A`. -/
theorem dirac_expect_roundtrip {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) :
    randExpect (diracEmbed A) = A := by
  ext i j
  simp [randExpect, envMeanKernel, diracEmbed]

/-- **Result 107.** The identity Rand-morphism marginalises to the identity matrix. -/
theorem rand_identity_expect {n : ℕ} :
    randExpect (diracEmbed (1 : Matrix (Fin n) (Fin n) ℝ)) = 1 :=
  dirac_expect_roundtrip 1

/-- **Result 108a.** Independent composition of two `RandMorph`s in `Rand(Mat_n)`:
draws `e₁ ~ rm₁` and `e₂ ~ rm₂` independently and multiplies `rm₁.morphisms e₁ * rm₂.morphisms e₂`. -/
noncomputable def randComp {n m₁ m₂ : ℕ}
    (rm₁ : RandMorph n m₁) (rm₂ : RandMorph n m₂) : RandMorph n (m₁ * m₂) where
  morphisms k :=
    let p := finProdFinEquiv.symm k
    rm₁.morphisms p.1 * rm₂.morphisms p.2
  weights k :=
    let p := finProdFinEquiv.symm k
    rm₁.weights p.1 * rm₂.weights p.2
  weights_nonneg k :=
    mul_nonneg (rm₁.weights_nonneg _) (rm₂.weights_nonneg _)
  weights_sum := by
    have hsum :
        ∑ k : Fin (m₁ * m₂),
            rm₁.weights (finProdFinEquiv.symm k).1 *
              rm₂.weights (finProdFinEquiv.symm k).2 =
          ∑ p : Fin m₁ × Fin m₂, rm₁.weights p.1 * rm₂.weights p.2 :=
      Equiv.sum_comp finProdFinEquiv.symm (fun p : Fin m₁ × Fin m₂ => rm₁.weights p.1 * rm₂.weights p.2)
    rw [hsum, Fintype.sum_prod_type]
    simp_rw [← Finset.mul_sum, rm₂.weights_sum, mul_one]
    exact rm₁.weights_sum

/-- **Result 108b.** Functoriality of expectation on independent draws:
`E[rm₁ ∘ rm₂] = E[rm₁] * E[rm₂]`. -/
theorem randExpect_comp {n m₁ m₂ : ℕ}
    (rm₁ : RandMorph n m₁) (rm₂ : RandMorph n m₂) :
    randExpect (randComp rm₁ rm₂) = randExpect rm₁ * randExpect rm₂ := by
  ext i j
  simp only [randExpect, envMeanKernel, randComp, Matrix.mul_apply]
  have hsum :
      ∑ k : Fin (m₁ * m₂),
          (rm₁.weights (finProdFinEquiv.symm k).1 * rm₂.weights (finProdFinEquiv.symm k).2) *
            ∑ r : Fin n,
              rm₁.morphisms (finProdFinEquiv.symm k).1 i r *
                rm₂.morphisms (finProdFinEquiv.symm k).2 r j =
        ∑ p : Fin m₁ × Fin m₂,
          (rm₁.weights p.1 * rm₂.weights p.2) *
            ∑ r : Fin n, rm₁.morphisms p.1 i r * rm₂.morphisms p.2 r j :=
    Equiv.sum_comp finProdFinEquiv.symm
      (fun p : Fin m₁ × Fin m₂ =>
        (rm₁.weights p.1 * rm₂.weights p.2) *
          ∑ r : Fin n, rm₁.morphisms p.1 i r * rm₂.morphisms p.2 r j)
  rw [hsum, Fintype.sum_prod_type]
  calc ∑ e₁ : Fin m₁, ∑ e₂ : Fin m₂,
          (rm₁.weights e₁ * rm₂.weights e₂) *
            ∑ r : Fin n, rm₁.morphisms e₁ i r * rm₂.morphisms e₂ r j
      = ∑ e₁ : Fin m₁, ∑ e₂ : Fin m₂, ∑ r : Fin n,
          (rm₁.weights e₁ * rm₁.morphisms e₁ i r) *
            (rm₂.weights e₂ * rm₂.morphisms e₂ r j) := by
        refine Finset.sum_congr rfl fun e₁ _ => Finset.sum_congr rfl fun e₂ _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun r _ => by ring
    _ = ∑ r : Fin n, ∑ e₁ : Fin m₁, ∑ e₂ : Fin m₂,
          (rm₁.weights e₁ * rm₁.morphisms e₁ i r) *
            (rm₂.weights e₂ * rm₂.morphisms e₂ r j) := by
        have hswap :
            ∑ e₁ : Fin m₁, ∑ e₂ : Fin m₂, ∑ r : Fin n,
                (rm₁.weights e₁ * rm₁.morphisms e₁ i r) *
                  (rm₂.weights e₂ * rm₂.morphisms e₂ r j) =
              ∑ e₁ : Fin m₁, ∑ r : Fin n, ∑ e₂ : Fin m₂,
                (rm₁.weights e₁ * rm₁.morphisms e₁ i r) *
                  (rm₂.weights e₂ * rm₂.morphisms e₂ r j) :=
          Finset.sum_congr rfl fun e₁ _ => Finset.sum_comm
        rw [hswap, Finset.sum_comm]
    _ = ∑ r : Fin n,
          (∑ e₁ : Fin m₁, rm₁.weights e₁ * rm₁.morphisms e₁ i r) *
            (∑ e₂ : Fin m₂, rm₂.weights e₂ * rm₂.morphisms e₂ r j) := by
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun e₁ _ => (Finset.mul_sum _ _ _).symm

/-- **Result 109a.** Tuljapurkar Jensen contraction under `Rand`:
for any `RandMorph` and positive per-environment growth rates `ρ`,
the geometric-mean growth rate is bounded above by the arithmetic mean. -/
theorem tuljapurkar_spectral_contraction {n n_env : ℕ}
    (rm : RandMorph n n_env) (ρ : Fin n_env → ℝ) (hρ : ∀ e, 0 < ρ e) :
    Real.exp (∑ e : Fin n_env, rm.weights e * Real.log (ρ e)) ≤
      ∑ e : Fin n_env, rm.weights e * ρ e :=
  tuljapurkar_scalar_inequality rm.weights ρ rm.weights_nonneg rm.weights_sum hρ

/-- **Result 109b.** For a point-mass Dirac embedding, the Tuljapurkar inequality is tight. -/
theorem tuljapurkar_dirac_eq {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ)
    {r : ℝ} (hr : 0 < r) :
    Real.exp (∑ e : Fin 1, (diracEmbed A).weights e * Real.log r) = r := by
  simp [diracEmbed, Real.exp_log hr]

/-- Fibrewise application of a linear matrix operator `L` to a `RandMorph`. -/
def RandMorph.mapLinear {n m n_env : ℕ}
    (L : Matrix (Fin n) (Fin n) ℝ →ₗ[ℝ] Matrix (Fin m) (Fin m) ℝ)
    (rm : RandMorph n n_env) : RandMorph m n_env where
  morphisms e := L (rm.morphisms e)
  weights := rm.weights
  weights_nonneg := rm.weights_nonneg
  weights_sum := rm.weights_sum

/-- **Result 110.** Linear operators commute with `randExpect`:
applying a linear map (such as coarsening, stratification, or projection) fibrewise
inside `Rand` and taking expectation equals applying the linear map to the expected matrix. -/
theorem randExpect_linear_comm {n m n_env : ℕ}
    (L : Matrix (Fin n) (Fin n) ℝ →ₗ[ℝ] Matrix (Fin m) (Fin m) ℝ)
    (rm : RandMorph n n_env) :
    L (randExpect rm) = randExpect (rm.mapLinear L) := by
  have hlin : randExpect rm = ∑ e : Fin n_env, rm.weights e • rm.morphisms e := by
    ext i j
    simp [randExpect, envMeanKernel, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
  have hlin2 : randExpect (rm.mapLinear L) = ∑ e : Fin n_env, rm.weights e • L (rm.morphisms e) := by
    ext i j
    simp [randExpect, RandMorph.mapLinear, envMeanKernel, Matrix.sum_apply, Matrix.smul_apply,
      smul_eq_mul]
  rw [hlin, hlin2, map_sum]
  refine Finset.sum_congr rfl fun e _ => map_smul L (rm.weights e) (rm.morphisms e)

end CpmProofs
