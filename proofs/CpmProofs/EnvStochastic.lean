import CpmProofs.SpectralConvergence
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!

*Source: `EnvStochastic.lean`*

## Part 18: Environmental vs Demographic Stochasticity

Population models face two fundamentally different sources of randomness:

- **Environmental stochasticity** (Rees & Ellner 2009, Metcalf et al. 2015):
  Vital rates/kernels vary year-to-year, affecting *all* individuals equally.
  Present even with infinite population size. The stochastic growth rate is a
  geometric mean / Lyapunov exponent bounded above by the arithmetic mean
  growth rate (Jensen / Tuljapurkar inequality).

- **Demographic stochasticity** (Vindenes et al. 2011): Finite population
  sampling noise. Individual fates are drawn independently from the kernel
  (Binomial survival, Poisson fecundity, Multinomial transitions). Vanishes
  as `N → ∞` by the SLLN. Variance scales as `1/N`.

These are **categorically orthogonal**:
- Environmental stochasticity is a *distribution over morphisms* in **Stoch**.
- Demographic stochasticity is the *N-fold product* of a single morphism.

| # | Result | Status |
|---|--------|--------|
| 96 | `StochEnv` — environment-indexed kernel family | Proved |
| 97 | `envMeanKernel` — mean kernel (entrywise expectation) | Proved |
| 98 | `stochGrowthRate` — finite-horizon geometric mean growth rate | Proved |
| 99 | `tuljapurkar_scalar_inequality` & `stochGrowthRate_le_arithMean` | Proved |
| 100 | `envMeanKernel_nonneg` & `envMeanKernel_add` | Proved |
| 101 | `env_stoch_variance_decomposition` — Law of Total Variance | Proved |
| 102 | `orthogonal_error_decomposition` — three-axis triangle inequality | Proved |
-/

set_option autoImplicit false

open CategoryTheory
open MeasureTheory
open Finset

namespace CpmProofs

/-- **Result 96.** An environment-indexed kernel family. -/
structure StochEnv (n : ℕ) (n_env : ℕ) where
  /-- Environment-indexed kernel matrices. -/
  env_kernels : Fin n_env → Matrix (Fin n) (Fin n) ℝ
  /-- Probability weights on environments (nonnegative). -/
  weights : Fin n_env → ℝ
  /-- Environment weights are nonnegative. -/
  weights_nonneg : ∀ i : Fin n_env, 0 ≤ weights i

/-- **Result 97.** The mean kernel (entrywise expectation over environments). -/
noncomputable def envMeanKernel {n : ℕ} (n_env : ℕ)
    (env_kernels : Fin n_env → Matrix (Fin n) (Fin n) ℝ)
    (weights : Fin n_env → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  fun i j => ∑ e : Fin n_env, weights e * (env_kernels e) i j

/-- **Result 98.** Finite-horizon stochastic growth rate:
`λ_s = exp((1/T) ∑_{t=0}^{T-1} log λ_t)`. -/
noncomputable def stochGrowthRate (T : ℕ) (log_lambdas : Fin T → ℝ) : ℝ :=
  Real.exp ((1 / (T : ℝ)) * ∑ t : Fin T, log_lambdas t)

/-- **Result 99a.** Weighted Jensen / Tuljapurkar inequality for scalar growth rates:
for any probability weights `w` (`w_e ≥ 0`, `∑ w_e = 1`) and positive per-environment
growth rates `lam_e > 0`, the weighted geometric mean is bounded above by the
weighted arithmetic mean:
$$\exp\!\left(\sum_e w_e \log \lambda_e\right) \le \sum_e w_e \lambda_e.$$ -/
theorem tuljapurkar_scalar_inequality {n_env : ℕ}
    (w lam : Fin n_env → ℝ)
    (hw_nn : ∀ e, 0 ≤ w e) (hw_sum : ∑ e : Fin n_env, w e = 1)
    (hlam : ∀ e, 0 < lam e) :
    Real.exp (∑ e : Fin n_env, w e * Real.log (lam e)) ≤
      ∑ e : Fin n_env, w e * lam e := by
  set μ : ℝ := ∑ e : Fin n_env, w e * lam e
  have h_exists_pos : ∃ e₀ : Fin n_env, 0 < w e₀ := by
    by_contra h
    push Not at h
    have hzero : ∀ e : Fin n_env, w e = 0 := fun e => le_antisymm (h e) (hw_nn e)
    have hsum0 : ∑ e : Fin n_env, w e = 0 := Finset.sum_eq_zero fun e _ => hzero e
    linarith
  rcases h_exists_pos with ⟨e₀, he₀⟩
  have hμ_pos : 0 < μ := by
    have hterm : 0 < w e₀ * lam e₀ := mul_pos he₀ (hlam e₀)
    have hle : w e₀ * lam e₀ ≤ μ :=
      Finset.single_le_sum (fun e _ => mul_nonneg (hw_nn e) (le_of_lt (hlam e)))
        (Finset.mem_univ e₀)
    linarith
  have hlog_step : ∀ e : Fin n_env,
      w e * (Real.log (lam e) - Real.log μ) ≤ w e * (lam e / μ - 1) := by
    intro e
    have hdiv : 0 < lam e / μ := div_pos (hlam e) hμ_pos
    have hle := Real.log_le_sub_one_of_pos hdiv
    rw [Real.log_div (ne_of_gt (hlam e)) (ne_of_gt hμ_pos)] at hle
    exact mul_le_mul_of_nonneg_left hle (hw_nn e)
  have hsum_le :
      ∑ e : Fin n_env, w e * (Real.log (lam e) - Real.log μ) ≤
        ∑ e : Fin n_env, w e * (lam e / μ - 1) :=
    Finset.sum_le_sum fun e _ => hlog_step e
  have hlhs :
      ∑ e : Fin n_env, w e * (Real.log (lam e) - Real.log μ) =
        (∑ e : Fin n_env, w e * Real.log (lam e)) - Real.log μ := by
    have hrew :
        ∑ e : Fin n_env, w e * (Real.log (lam e) - Real.log μ) =
          (∑ e : Fin n_env, w e * Real.log (lam e)) -
            (∑ e : Fin n_env, w e) * Real.log μ := by
      simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    rw [hrew, hw_sum, one_mul]
  have hrhs : ∑ e : Fin n_env, w e * (lam e / μ - 1) = 0 := by
    have hrew :
        ∑ e : Fin n_env, w e * (lam e / μ - 1) =
          (∑ e : Fin n_env, w e * lam e) / μ - ∑ e : Fin n_env, w e := by
      simp_rw [mul_sub, mul_one, Finset.sum_sub_distrib, ← mul_div_assoc, ← Finset.sum_div]
    rw [hrew, hw_sum]
    change μ / μ - 1 = 0
    rw [div_self (ne_of_gt hμ_pos), sub_self]
  have hlog_le : ∑ e : Fin n_env, w e * Real.log (lam e) ≤ Real.log μ := by
    linarith
  calc Real.exp (∑ e : Fin n_env, w e * Real.log (lam e))
      ≤ Real.exp (Real.log μ) := Real.exp_le_exp.mpr hlog_le
    _ = μ := Real.exp_log hμ_pos

/-- **Result 99b.** Finite-horizon stochastic growth rate is bounded above by the
arithmetic mean of positive per-step growth rates. -/
theorem stochGrowthRate_le_arithMean {T : ℕ} (hT : 0 < T)
    (lam : Fin T → ℝ) (hlam : ∀ t, 0 < lam t) :
    stochGrowthRate T (fun t => Real.log (lam t)) ≤
      (1 / (T : ℝ)) * ∑ t : Fin T, lam t := by
  have hT_pos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hT
  have hw_nn : ∀ _ : Fin T, 0 ≤ (1 / (T : ℝ)) := fun _ => by positivity
  have hw_sum : ∑ _t : Fin T, (1 / (T : ℝ)) = 1 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have h := tuljapurkar_scalar_inequality (fun _ => 1 / (T : ℝ)) lam hw_nn hw_sum hlam
  simp only [stochGrowthRate]
  rwa [Finset.mul_sum, Finset.mul_sum]

/-- **Result 100a.** Entrywise nonnegativity is preserved by `envMeanKernel`. -/
theorem envMeanKernel_nonneg {n n_env : ℕ}
    (env_kernels : Fin n_env → Matrix (Fin n) (Fin n) ℝ)
    (weights : Fin n_env → ℝ)
    (hw : ∀ e, 0 ≤ weights e)
    (hk : ∀ e i j, 0 ≤ env_kernels e i j) :
    ∀ i j, 0 ≤ envMeanKernel n_env env_kernels weights i j := by
  intro i j
  exact Finset.sum_nonneg fun e _ => mul_nonneg (hw e) (hk e i j)

/-- **Result 100b.** `envMeanKernel` is additive in the kernel family. -/
theorem envMeanKernel_add {n n_env : ℕ}
    (K₁ K₂ : Fin n_env → Matrix (Fin n) (Fin n) ℝ)
    (weights : Fin n_env → ℝ) :
    envMeanKernel n_env (fun e => K₁ e + K₂ e) weights =
      envMeanKernel n_env K₁ weights + envMeanKernel n_env K₂ weights := by
  ext i j
  simp only [envMeanKernel, Matrix.add_apply, mul_add, Finset.sum_add_distrib]

/-- **Result 101.** Law of Total Variance for environmental and demographic stochasticity.

For finite environments `e : Fin n_env` with weights `w_e` and within-environment
distributions `p_{e,s}` summing to `1` for every `e`, the total second central moment
of `X_{e,s}` around the grand mean `μ̄ = ∑_e w_e μ_e` decomposes exactly as the
among-environment variance plus the expected within-environment variance:
$$\sum_e w_e \sum_s p_{e,s} (X_{e,s} - \bar{\mu})^2
  = \sum_e w_e (\mu_e - \bar{\mu})^2
    + \sum_e w_e \sum_s p_{e,s} (X_{e,s} - \mu_e)^2.$$ -/
theorem env_stoch_variance_decomposition {n_env n_samp : ℕ}
    (w : Fin n_env → ℝ)
    (p X : Fin n_env → Fin n_samp → ℝ)
    (hp_sum : ∀ e : Fin n_env, ∑ s : Fin n_samp, p e s = 1) :
    let condMean : Fin n_env → ℝ := fun e => ∑ s : Fin n_samp, p e s * X e s
    let grandMean : ℝ := ∑ e : Fin n_env, w e * condMean e
    ∑ e : Fin n_env, w e * ∑ s : Fin n_samp, p e s * (X e s - grandMean) ^ 2 =
      (∑ e : Fin n_env, w e * (condMean e - grandMean) ^ 2) +
      (∑ e : Fin n_env, w e * ∑ s : Fin n_samp, p e s * (X e s - condMean e) ^ 2) := by
  intro condMean grandMean
  have hinner : ∀ e : Fin n_env,
      ∑ s : Fin n_samp, p e s * (X e s - grandMean) ^ 2 =
        (condMean e - grandMean) ^ 2 +
        ∑ s : Fin n_samp, p e s * (X e s - condMean e) ^ 2 := by
    intro e
    have hexpand : ∀ s : Fin n_samp,
        p e s * (X e s - grandMean) ^ 2 =
          p e s * (condMean e - grandMean) ^ 2 +
          p e s * (X e s - condMean e) ^ 2 +
          2 * (condMean e - grandMean) * (p e s * X e s - p e s * condMean e) := by
      intro s; ring
    simp_rw [hexpand, Finset.sum_add_distrib]
    have hconst :
        ∑ s : Fin n_samp, p e s * (condMean e - grandMean) ^ 2 =
          (condMean e - grandMean) ^ 2 := by
      rw [← Finset.sum_mul, hp_sum e, one_mul]
    have hcross :
        ∑ s : Fin n_samp,
          2 * (condMean e - grandMean) * (p e s * X e s - p e s * condMean e) = 0 := by
      rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum e, one_mul]
      change 2 * (condMean e - grandMean) * (condMean e - condMean e) = 0
      ring
    rw [hconst, hcross, add_zero]
  simp_rw [hinner, mul_add, Finset.sum_add_distrib]

/-- **Result 102.** Three-axis error decomposition via the triangle inequality.

Given exact (`x_true`), discretised (`x_disc`), environmentally stochastic (`x_env`),
and fully stochastic (`x_demo`) scalar estimates, bounding each orthogonal axis step
bounds the total approximation error additively. -/
theorem orthogonal_error_decomposition
    (x_true x_disc x_env x_demo err_disc err_env err_demo : ℝ)
    (h_disc : |x_disc - x_true| ≤ err_disc)
    (h_env : |x_env - x_disc| ≤ err_env)
    (h_demo : |x_demo - x_env| ≤ err_demo) :
    |x_demo - x_true| ≤ err_disc + err_env + err_demo := by
  have h1 : |x_demo - x_true| ≤ |x_demo - x_env| + |x_env - x_true| := by
    have := abs_add_le (x_demo - x_env) (x_env - x_true)
    simpa [sub_add_sub_cancel] using this
  have h2 : |x_env - x_true| ≤ |x_env - x_disc| + |x_disc - x_true| := by
    have := abs_add_le (x_env - x_disc) (x_disc - x_true)
    simpa [sub_add_sub_cancel] using this
  linarith

end CpmProofs
