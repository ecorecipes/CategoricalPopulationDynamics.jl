import CpmProofs.BoxBin

/-!
# SA-PASS shadow module: Non-uniform partitions, 2D rectangular bins, and d-dimensional boxes

Claim `cpm.multidim-bins`, from `NonUniformPartition.lean`, `ProductBin.lean`, and
`BoxBin.lean`. Separates:
1. Non-uniform partition width telescoping (`sum_widths`), uniform embedding, and `O(hMax²)` composite midpoint error.
2. 2D rectangular bins: Fubini commutativity (`rectAverage_comm`), per-cell 2D error, and composite tensor-grid error.
3. `d`-dimensional box per-cell midpoint error (`box_midpoint_error`) and 2D box-rectangle consistency (`boxBin_2_eq_rect`).
4. `d`-dimensional composite volume-weighted midpoint error bound (`box_composite_error`).
-/

set_option autoImplicit false

namespace CpmProofs.Shadows.NonUniformAndMultidimBins

open MeasureTheory Set Finset
open CpmProofs

abbrev Candidate : Prop :=
  ((∀ P : Partition, ∑ k : Fin P.N, P.width k = P.L) ∧
   (∀ P : UniformPartition, P.toPartition.hMax = P.h) ∧
   (∀ (P : Partition) {f : ℝ → ℝ} {M₂ : ℝ}, 0 ≤ M₂ →
      (∀ k : Fin P.N, ContDiffOn ℝ 2 f (Icc (P.bins k).a (P.bins k).b)) →
      (∀ k : Fin P.N, ∀ x ∈ Icc (P.bins k).a (P.bins k).b,
        |iteratedDerivWithin 2 f (Icc (P.bins k).a (P.bins k).b) x| ≤ M₂) →
      |∑ k : Fin P.N, (P.width k * (binAverage f (P.bins k) - f (P.bins k).midpoint))| ≤
        M₂ * P.hMax ^ 2 * P.L / 24)) ∧
  ((∀ (f : ℝ × ℝ → ℝ) (R : RectBin),
      Integrable f ((volume.restrict (Icc R.I₁.a R.I₁.b)).prod (volume.restrict (Icc R.I₂.a R.I₂.b))) →
      rectAverage f R = binAverage (fun y => binAverage (fun x => f (x, y)) R.I₁) R.I₂) ∧
   (∀ (R : RectPartition) {f : ℝ × ℝ → ℝ} {M_xx M_yy : ℝ},
      0 ≤ M_xx → 0 ≤ M_yy →
      (∀ i j, ContDiffOn ℝ 2 (fun x => binAverage (fun y => f (x, y)) (R.P₂.bins j))
        (Icc (R.P₁.bins i).a (R.P₁.bins i).b)) →
      (∀ i j, ∀ x ∈ Icc (R.P₁.bins i).a (R.P₁.bins i).b,
        |iteratedDerivWithin 2 (fun x => binAverage (fun y => f (x, y)) (R.P₂.bins j))
          (Icc (R.P₁.bins i).a (R.P₁.bins i).b) x| ≤ M_xx) →
      (∀ i j, ContDiffOn ℝ 2 (fun y => f ((R.P₁.bins i).midpoint, y))
        (Icc (R.P₂.bins j).a (R.P₂.bins j).b)) →
      (∀ i j, ∀ y ∈ Icc (R.P₂.bins j).a (R.P₂.bins j).b,
        |iteratedDerivWithin 2 (fun y => f ((R.P₁.bins i).midpoint, y))
          (Icc (R.P₂.bins j).a (R.P₂.bins j).b) y| ≤ M_yy) →
      |∑ i : Fin R.P₁.N, ∑ j : Fin R.P₂.N,
        (R.P₁.width i * R.P₂.width j * (rectAverage f (R.bin i j) - f (R.bin i j).midpoint))| ≤
        (M_xx * R.P₁.hMax ^ 2 + M_yy * R.P₂.hMax ^ 2) * R.P₁.L * R.P₂.L / 24)) ∧
  ((∀ (d : ℕ) (B : BoxBin d) (f : (Fin d → ℝ) → ℝ) (M₂ : Fin d → ℝ),
      boxMidpointHyp d B f M₂ →
      |boxAverage d f B - f B.midpoint| ≤ ∑ i : Fin d, M₂ i * (B.width i) ^ 2 / 24) ∧
   (∀ (R : RectBin) (f : ℝ × ℝ → ℝ),
      boxAverage 2 (fun v => f (v ⟨0, by omega⟩, v ⟨1, by omega⟩)) R.toBoxBin = rectAverage f R)) ∧
  (∀ (d : ℕ) (BP : BoxPartition d) {f : (Fin d → ℝ) → ℝ} {M₂ : Fin d → ℝ},
    (∀ i, 0 ≤ M₂ i) →
    (∀ idx : (i : Fin d) → Fin (BP.partitions i).N,
      |boxAverage d f (BP.binAt idx) - f (BP.binAt idx).midpoint| ≤
        ∑ i : Fin d, M₂ i * ((BP.binAt idx).width i) ^ 2 / 24) →
    |∑ idx : (i : Fin d) → Fin (BP.partitions i).N,
      (BP.binAt idx).volume_val * (boxAverage d f (BP.binAt idx) - f (BP.binAt idx).midpoint)| ≤
      (∑ i : Fin d, M₂ i * (BP.partitions i).hMax ^ 2 / 24) * ∏ j : Fin d, (BP.partitions j).L)

/-- Non-uniform partition width telescoping, uniform `hMax = h`, and `O(hMax²)` composite midpoint bound. -/
abbrev Shadow1 : Prop :=
  (∀ P : Partition, ∑ k : Fin P.N, P.width k = P.L) ∧
  (∀ P : UniformPartition, P.toPartition.hMax = P.h) ∧
  (∀ (P : Partition) {f : ℝ → ℝ} {M₂ : ℝ}, 0 ≤ M₂ →
    (∀ k : Fin P.N, ContDiffOn ℝ 2 f (Icc (P.bins k).a (P.bins k).b)) →
    (∀ k : Fin P.N, ∀ x ∈ Icc (P.bins k).a (P.bins k).b,
      |iteratedDerivWithin 2 f (Icc (P.bins k).a (P.bins k).b) x| ≤ M₂) →
    |∑ k : Fin P.N, (P.width k * (binAverage f (P.bins k) - f (P.bins k).midpoint))| ≤
      M₂ * P.hMax ^ 2 * P.L / 24)

/-- 2D rectangular average Fubini commutativity and composite 2D midpoint error over tensor grids. -/
abbrev Shadow2 : Prop :=
  (∀ (f : ℝ × ℝ → ℝ) (R : RectBin),
    Integrable f ((volume.restrict (Icc R.I₁.a R.I₁.b)).prod (volume.restrict (Icc R.I₂.a R.I₂.b))) →
    rectAverage f R = binAverage (fun y => binAverage (fun x => f (x, y)) R.I₁) R.I₂) ∧
  (∀ (R : RectPartition) {f : ℝ × ℝ → ℝ} {M_xx M_yy : ℝ},
    0 ≤ M_xx → 0 ≤ M_yy →
    (∀ i j, ContDiffOn ℝ 2 (fun x => binAverage (fun y => f (x, y)) (R.P₂.bins j))
      (Icc (R.P₁.bins i).a (R.P₁.bins i).b)) →
    (∀ i j, ∀ x ∈ Icc (R.P₁.bins i).a (R.P₁.bins i).b,
      |iteratedDerivWithin 2 (fun x => binAverage (fun y => f (x, y)) (R.P₂.bins j))
        (Icc (R.P₁.bins i).a (R.P₁.bins i).b) x| ≤ M_xx) →
    (∀ i j, ContDiffOn ℝ 2 (fun y => f ((R.P₁.bins i).midpoint, y))
      (Icc (R.P₂.bins j).a (R.P₂.bins j).b)) →
    (∀ i j, ∀ y ∈ Icc (R.P₂.bins j).a (R.P₂.bins j).b,
      |iteratedDerivWithin 2 (fun y => f ((R.P₁.bins i).midpoint, y))
        (Icc (R.P₂.bins j).a (R.P₂.bins j).b) y| ≤ M_yy) →
    |∑ i : Fin R.P₁.N, ∑ j : Fin R.P₂.N,
      (R.P₁.width i * R.P₂.width j * (rectAverage f (R.bin i j) - f (R.bin i j).midpoint))| ≤
      (M_xx * R.P₁.hMax ^ 2 + M_yy * R.P₂.hMax ^ 2) * R.P₁.L * R.P₂.L / 24)

/-- Inductive `d`-dimensional per-cell midpoint error and consistency of `BoxBin 2` with `RectBin`. -/
abbrev Shadow3 : Prop :=
  (∀ (d : ℕ) (B : BoxBin d) (f : (Fin d → ℝ) → ℝ) (M₂ : Fin d → ℝ),
    boxMidpointHyp d B f M₂ →
    |boxAverage d f B - f B.midpoint| ≤ ∑ i : Fin d, M₂ i * (B.width i) ^ 2 / 24) ∧
  (∀ (R : RectBin) (f : ℝ × ℝ → ℝ),
    boxAverage 2 (fun v => f (v ⟨0, by omega⟩, v ⟨1, by omega⟩)) R.toBoxBin = rectAverage f R)

/-- Volume-weighted composite `d`-dimensional midpoint error bound over tensor-product partitions. -/
abbrev Shadow4 : Prop :=
  ∀ (d : ℕ) (BP : BoxPartition d) {f : (Fin d → ℝ) → ℝ} {M₂ : Fin d → ℝ},
    (∀ i, 0 ≤ M₂ i) →
    (∀ idx : (i : Fin d) → Fin (BP.partitions i).N,
      |boxAverage d f (BP.binAt idx) - f (BP.binAt idx).midpoint| ≤
        ∑ i : Fin d, M₂ i * ((BP.binAt idx).width i) ^ 2 / 24) →
    |∑ idx : (i : Fin d) → Fin (BP.partitions i).N,
      (BP.binAt idx).volume_val * (boxAverage d f (BP.binAt idx) - f (BP.binAt idx).midpoint)| ≤
      (∑ i : Fin d, M₂ i * (BP.partitions i).hMax ^ 2 / 24) * ∏ j : Fin d, (BP.partitions j).L

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate := by
  intro s1 s2 s3 s4
  exact ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `NonUniformPartition`, `ProductBin`, and `BoxBin` prove `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨⟨Partition.sum_widths, UniformPartition.toPartition_hMax_eq_h, ?_⟩,
    ⟨rectAverage_comm, ?_⟩,
    ⟨box_midpoint_error, boxBin_2_eq_rect⟩, ?_⟩
  · intro P f M₂ hM₂ hf hM
    exact Partition.nu_composite_integral_error P hM₂ hf hM
  · intro R f M_xx M_yy hxx hyy hg hgb hfy hfyb
    exact rect_composite_error R hxx hyy hg hgb hfy hfyb
  · intro d BP f M₂ hM₂ hcell
    exact box_composite_error d BP hM₂ hcell

end CpmProofs.Shadows.NonUniformAndMultidimBins
