import CpmProofs.RandCategory

/-!
# SA-PASS shadow module: Environmental stochasticity, Law of Total Variance, and Rand(Mat)

Claim `cpm.env-rand`, from `EnvStochastic.lean` and `RandCategory.lean`. Separates:
1. Weighted Jensen / Tuljapurkar inequality for scalar, finite-horizon, and `RandMorph` growth rates, with tightness on Dirac masses.
2. Exact algebraic Law of Total Variance and three-axis triangle-inequality error decomposition.
3. Faithful Dirac embedding `δ : Mat → Rand(Mat)` with left-inverse retraction `randExpect`.
4. Functoriality of `randExpect` on independent composition `randComp` and commutation with linear operators.
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.EnvironmentalStochasticityAndRand

open Finset
open CpmProofs

abbrev Candidate : Prop :=
  ((∀ {n_env : ℕ} (w lam : Fin n_env → ℝ),
      (∀ e, 0 ≤ w e) → ∑ e : Fin n_env, w e = 1 → (∀ e, 0 < lam e) →
      Real.exp (∑ e : Fin n_env, w e * Real.log (lam e)) ≤ ∑ e : Fin n_env, w e * lam e) ∧
   (∀ {T : ℕ}, 0 < T → ∀ (lam : Fin T → ℝ), (∀ t, 0 < lam t) →
      stochGrowthRate T (fun t => Real.log (lam t)) ≤ (1 / (T : ℝ)) * ∑ t : Fin T, lam t) ∧
   (∀ {n n_env : ℕ} (rm : RandMorph n n_env) (ρ : Fin n_env → ℝ), (∀ e, 0 < ρ e) →
      Real.exp (∑ e : Fin n_env, rm.weights e * Real.log (ρ e)) ≤ ∑ e : Fin n_env, rm.weights e * ρ e) ∧
   (∀ {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) {r : ℝ}, 0 < r →
      Real.exp (∑ e : Fin 1, (diracEmbed A).weights e * Real.log r) = r)) ∧
  ((∀ {n_env n_samp : ℕ} (w : Fin n_env → ℝ) (p X : Fin n_env → Fin n_samp → ℝ),
      (∀ e : Fin n_env, ∑ s : Fin n_samp, p e s = 1) →
      let condMean : Fin n_env → ℝ := fun e => ∑ s : Fin n_samp, p e s * X e s
      let grandMean : ℝ := ∑ e : Fin n_env, w e * condMean e
      ∑ e : Fin n_env, w e * ∑ s : Fin n_samp, p e s * (X e s - grandMean) ^ 2 =
        (∑ e : Fin n_env, w e * (condMean e - grandMean) ^ 2) +
        (∑ e : Fin n_env, w e * ∑ s : Fin n_samp, p e s * (X e s - condMean e) ^ 2)) ∧
   (∀ (x_true x_disc x_env x_demo err_disc err_env err_demo : ℝ),
      |x_disc - x_true| ≤ err_disc → |x_env - x_disc| ≤ err_env → |x_demo - x_env| ≤ err_demo →
      |x_demo - x_true| ≤ err_disc + err_env + err_demo)) ∧
  ((∀ (n : ℕ), Function.Injective (diracEmbed (n := n))) ∧
   (∀ {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ), randExpect (diracEmbed A) = A) ∧
   (∀ {n : ℕ}, randExpect (diracEmbed (1 : Matrix (Fin n) (Fin n) ℝ)) = 1)) ∧
  ((∀ {n m₁ m₂ : ℕ} (rm₁ : RandMorph n m₁) (rm₂ : RandMorph n m₂),
      randExpect (randComp rm₁ rm₂) = randExpect rm₁ * randExpect rm₂) ∧
   (∀ {n m n_env : ℕ} (L : Matrix (Fin n) (Fin n) ℝ →ₗ[ℝ] Matrix (Fin m) (Fin m) ℝ)
      (rm : RandMorph n n_env),
      L (randExpect rm) = randExpect (rm.mapLinear L)))

/-- Weighted Jensen / Tuljapurkar inequality for arbitrary probability weights, finite horizons, and tightness on Dirac masses. -/
abbrev Shadow1 : Prop :=
  (∀ {n_env : ℕ} (w lam : Fin n_env → ℝ),
    (∀ e, 0 ≤ w e) → ∑ e : Fin n_env, w e = 1 → (∀ e, 0 < lam e) →
    Real.exp (∑ e : Fin n_env, w e * Real.log (lam e)) ≤ ∑ e : Fin n_env, w e * lam e) ∧
  (∀ {T : ℕ}, 0 < T → ∀ (lam : Fin T → ℝ), (∀ t, 0 < lam t) →
    stochGrowthRate T (fun t => Real.log (lam t)) ≤ (1 / (T : ℝ)) * ∑ t : Fin T, lam t) ∧
  (∀ {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) {r : ℝ}, 0 < r →
    Real.exp (∑ e : Fin 1, (diracEmbed A).weights e * Real.log r) = r)

/-- Exact Law of Total Variance decomposition and three-axis triangle-inequality error bound. -/
abbrev Shadow2 : Prop :=
  (∀ {n_env n_samp : ℕ} (w : Fin n_env → ℝ) (p X : Fin n_env → Fin n_samp → ℝ),
    (∀ e : Fin n_env, ∑ s : Fin n_samp, p e s = 1) →
    let condMean : Fin n_env → ℝ := fun e => ∑ s : Fin n_samp, p e s * X e s
    let grandMean : ℝ := ∑ e : Fin n_env, w e * condMean e
    ∑ e : Fin n_env, w e * ∑ s : Fin n_samp, p e s * (X e s - grandMean) ^ 2 =
      (∑ e : Fin n_env, w e * (condMean e - grandMean) ^ 2) +
      (∑ e : Fin n_env, w e * ∑ s : Fin n_samp, p e s * (X e s - condMean e) ^ 2)) ∧
  (∀ (x_true x_disc x_env x_demo err_disc err_env err_demo : ℝ),
    |x_disc - x_true| ≤ err_disc → |x_env - x_disc| ≤ err_env → |x_demo - x_env| ≤ err_demo →
    |x_demo - x_true| ≤ err_disc + err_env + err_demo)

/-- Faithful Dirac embedding `δ` with left-inverse marginalisation `E[δ(A)] = A`. -/
abbrev Shadow3 : Prop :=
  (∀ (n : ℕ), Function.Injective (diracEmbed (n := n))) ∧
  (∀ {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ), randExpect (diracEmbed A) = A)

/-- Expectation functor preserves independent composition `randComp` and commutes with linear matrix maps. -/
abbrev Shadow4 : Prop :=
  (∀ {n m₁ m₂ : ℕ} (rm₁ : RandMorph n m₁) (rm₂ : RandMorph n m₂),
    randExpect (randComp rm₁ rm₂) = randExpect rm₁ * randExpect rm₂) ∧
  (∀ {n m n_env : ℕ} (L : Matrix (Fin n) (Fin n) ℝ →ₗ[ℝ] Matrix (Fin m) (Fin m) ℝ)
      (rm : RandMorph n n_env),
    L (randExpect rm) = randExpect (rm.mapLinear L))

theorem forward1 : Candidate → Shadow1 := fun hc => ⟨hc.1.1, hc.1.2.1, hc.1.2.2.2⟩
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => ⟨hc.2.2.1.1, hc.2.2.1.2.1⟩
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate := by
  intro s1 s2 s3 s4
  refine ⟨⟨s1.1, s1.2.1, ?_, s1.2.2⟩, s2, ⟨s3.1, s3.2, ?_⟩, s4⟩
  · intro n n_env rm ρ hρ
    exact s1.1 rm.weights ρ rm.weights_nonneg rm.weights_sum hρ
  · intro n
    exact s3.2 1

/-- SA-PASS anchor: `EnvStochastic.lean` and `RandCategory.lean` prove `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, orthogonal_error_decomposition⟩,
    ⟨fun _ => diracEmbed_injective, fun A => dirac_expect_roundtrip A, fun {_} => rand_identity_expect⟩,
    ⟨fun rm₁ rm₂ => randExpect_comp rm₁ rm₂, fun L rm => randExpect_linear_comm L rm⟩⟩
  · intro n_env w lam hnn hs hl
    exact tuljapurkar_scalar_inequality w lam hnn hs hl
  · intro T hT lam hl
    exact stochGrowthRate_le_arithMean hT lam hl
  · intro n n_env rm ρ hρ
    exact tuljapurkar_spectral_contraction rm ρ hρ
  · intro n A r hr
    exact tuljapurkar_dirac_eq A hr
  · intro n_env n_samp w p X hp
    exact env_stoch_variance_decomposition w p X hp

end CpmProofs.Shadows.EnvironmentalStochasticityAndRand
