import CpmProofs

/-!
Axiom audit for every headline theorem and categorical instance in `CpmProofs`.
Run with `make audit` (`lake env lean Audit.lean` + `python3 scripts/audit.py`).
Only Lean/Mathlib standard axioms (`propext`, `Classical.choice`, `Quot.sound`) are permitted.
-/

-- StochCat.lean
#print axioms CpmProofs.MeasObj.comp_assoc_placeholder
#print axioms CpmProofs.MeasObj.det_comp_placeholder

-- Integration.lean
#print axioms CpmProofs.integrateAlong_det
#print axioms CpmProofs.integrateAlong_comp
#print axioms CpmProofs.integrateAlong_ext

-- CondKernel.lean
#print axioms CpmProofs.IsCondKernelMap.setIntegral_factorization
#print axioms CpmProofs.IsCondKernelMap.integral_factorization
#print axioms CpmProofs.condKernel_isCondKernelMap

-- KanBridge.lean
#print axioms CpmProofs.lan_eq_integral_of_condKernel
#print axioms CpmProofs.lanValue_eq_integral
#print axioms CpmProofs.IsStochKanExtension.integral_factorization
#print axioms CpmProofs.IsStochKanExtension.ae_unique
#print axioms CpmProofs.lanValue_isStochKanExtension
#print axioms CpmProofs.isStochKanExtension_of_condKernel

-- Adjunction.lean
#print axioms restriction_eq_whiskering
#print axioms homEquiv_eq_unit_comp_map
#print axioms left_triangle_identity
#print axioms right_triangle_identity
#print axioms counit_iso_when_G_fully_faithful
#print axioms unit_iso_when_F_fully_faithful
#print axioms unit_naturality
#print axioms counit_naturality
#print axioms forward_round_trip
#print axioms backward_round_trip
#print axioms is_left_adjoint_of_adjunction
#print axioms is_right_adjoint_of_adjunction
#print axioms flat_of_right_adjoint
#print axioms flat_preserves_finite_limits

-- Dispersal.lean
#print axioms kronecker_mixed_product
#print axioms kronecker_eigenvector_eigenvalue

-- KernelAlgebra.lean
#print axioms kernel_addition_comm
#print axioms kernel_addition_assoc
#print axioms kernel_addition_zero_right
#print axioms kernel_addition_zero_left
#print axioms kernel_sum_well_defined
#print axioms stratify_distributes_add
#print axioms stratify_zero
#print axioms stratify_smul
#print axioms aggregation_comp_assoc
#print axioms aggregation_id_left
#print axioms aggregation_id_right
#print axioms reindex_comp
#print axioms stratify_coarsen_comm_reindex
#print axioms stratify_coarsen_comm_aggregate
#print axioms decomposition_not_recoverable
#print axioms trivial_alternative_decomposition

-- BinExample.lean
#print axioms CpmProofs.binKernel_integral
#print axioms CpmProofs.binKernel_isCondKernelMap
#print axioms CpmProofs.lanValue_eq_binAverage
#print axioms CpmProofs.lanValue_eq_binAverage_of_binKernel
#print axioms CpmProofs.midpoint_quadrature_error
#print axioms CpmProofs.midpoint_approximates_lanValue
#print axioms CpmProofs.isStochKanExtension_binKernel

-- CompositeError.lean
#print axioms CpmProofs.composite_quadrature_error_bound
#print axioms CpmProofs.composite_error_oh2
#print axioms CpmProofs.UniformPartition.right_last
#print axioms CpmProofs.UniformPartition.h_pos
#print axioms CpmProofs.UniformPartition.bin_width
#print axioms CpmProofs.UniformPartition.bin_midpoint
#print axioms CpmProofs.UniformPartition.bin_subset
#print axioms CpmProofs.composite_midpoint_error
#print axioms CpmProofs.composite_midpoint_integral_error

-- MultiBin.lean
#print axioms CpmProofs.multiBinKernel_apply
#print axioms CpmProofs.multiBinKernel_integral
#print axioms CpmProofs.multiBin_lanValue_eq_binAverage
#print axioms CpmProofs.multiBin_midpoint_approximates
#print axioms CpmProofs.multiBinKanVector_midpoint_error

-- MarkovCat.lean
#print axioms CpmProofs.braiding_comp_braiding
#print axioms CpmProofs.copy_map_fst
#print axioms CpmProofs.copy_map_snd
#print axioms CpmProofs.copy_swap
#print axioms CpmProofs.comp_discard_of_markov
#print axioms CpmProofs.parallelComp_id_id

-- TrapezoidalRule.lean
#print axioms CpmProofs.trapezoidal_approximates_binAverage
#print axioms CpmProofs.trapezoidal_approximates_lanValue
#print axioms CpmProofs.midpoint_error_le_half_trapezoidal_error

-- NonUniformPartition.lean
#print axioms CpmProofs.Partition.width_pos
#print axioms CpmProofs.Partition.hMax_pos
#print axioms CpmProofs.Partition.width_le_hMax
#print axioms CpmProofs.Partition.sum_widths
#print axioms CpmProofs.Partition.nuKernel_apply
#print axioms CpmProofs.Partition.nuKernel_integral
#print axioms CpmProofs.Partition.nu_lanValue_eq_binAverage
#print axioms CpmProofs.Partition.nu_midpoint_error
#print axioms CpmProofs.Partition.nu_composite_integral_error
#print axioms CpmProofs.UniformPartition.toPartition_hMax_eq_h

-- ProductBin.lean
#print axioms CpmProofs.RectBin.area_pos
#print axioms CpmProofs.rectAverage_eq_iterated
#print axioms CpmProofs.rectAverage_comm
#print axioms CpmProofs.rect_midpoint_error
#print axioms CpmProofs.rect_composite_error
#print axioms CpmProofs.rectKernel_apply
#print axioms CpmProofs.rect_lanValue_eq_rectAverage

-- BoxBin.lean
#print axioms CpmProofs.BoxBin.volume_pos
#print axioms CpmProofs.BoxBin.width_pos
#print axioms CpmProofs.boxAverage_zero
#print axioms CpmProofs.boxAverage_succ
#print axioms CpmProofs.box_midpoint_error
#print axioms CpmProofs.box_composite_error
#print axioms CpmProofs.RectBin.toBoxBin_midpoint
#print axioms CpmProofs.boxBin_2_eq_rect

-- SimpsonRule.lean
#print axioms CpmProofs.simpsonAverage_eq_weighted
#print axioms CpmProofs.simpsonAverage_affine
#print axioms CpmProofs.simpson_quadrature_error
#print axioms CpmProofs.simpson_exact_of_fourth_deriv_zero
#print axioms CpmProofs.Partition.nu_simpson_error
#print axioms CpmProofs.Partition.nu_simpson_composite_error
#print axioms CpmProofs.simpson_error_le_midpoint_error
#print axioms CpmProofs.simpson_composite_vs_midpoint_composite
#print axioms CpmProofs.simpson_error_le_trapezoidal_error
#print axioms CpmProofs.simpsonKernel_integral
#print axioms CpmProofs.simpson_lanValue
#print axioms CpmProofs.simpson_approximates_lanValue
#print axioms CpmProofs.simpson_convergence_rate

-- MeasDet.lean
#print axioms CpmProofs.lanValueDet_eq_comp
#print axioms CpmProofs.lanValueDet_unique
#print axioms CpmProofs.det_preserves_lanValue
#print axioms CpmProofs.lanValue_det_isStochKanExtension
#print axioms CpmProofs.midpoint_det_exact
#print axioms CpmProofs.stoch_vs_det_lanValue
#print axioms CpmProofs.stoch_vs_det_simpson
#print axioms CpmProofs.det_vs_stoch_summary

-- StochConvergence.lean
#print axioms CpmProofs.empiricalMean_tendsto
#print axioms CpmProofs.stoch_to_det_convergence
#print axioms CpmProofs.integrateAlong_det_roundtrip
#print axioms CpmProofs.stoch_det_factorization
#print axioms CpmProofs.convergence_rate_quadrature
#print axioms CpmProofs.population_size_convergence

-- SpectralConvergence.lean
#print axioms CpmProofs.discretizationRow_entry_error
#print axioms CpmProofs.discretizationRow_l1_error
#print axioms CpmProofs.rowSumNormDist_midpoint_le
#print axioms CpmProofs.dominantEigenvalue_error_of_rowSumNorm_control

-- EnvStochastic.lean
#print axioms CpmProofs.tuljapurkar_scalar_inequality
#print axioms CpmProofs.stochGrowthRate_le_arithMean
#print axioms CpmProofs.envMeanKernel_nonneg
#print axioms CpmProofs.envMeanKernel_add
#print axioms CpmProofs.env_stoch_variance_decomposition
#print axioms CpmProofs.orthogonal_error_decomposition

-- RandCategory.lean
#print axioms CpmProofs.diracEmbed_injective
#print axioms CpmProofs.dirac_expect_roundtrip
#print axioms CpmProofs.rand_identity_expect
#print axioms CpmProofs.randExpect_comp
#print axioms CpmProofs.tuljapurkar_spectral_contraction
#print axioms CpmProofs.tuljapurkar_dirac_eq
#print axioms CpmProofs.randExpect_linear_comm

-- MonoidalStoch.lean
#print axioms CpmProofs.assocIso
#print axioms CpmProofs.leftUnitorIso
#print axioms CpmProofs.rightUnitorIso
#print axioms CpmProofs.braidingIso
#print axioms CpmProofs.fiberKernel_apply
#print axioms CpmProofs.evalKernel_apply
#print axioms CpmProofs.curryKernel_eq_deterministic
#print axioms CpmProofs.eval_curry_roundtrip

-- StochMarkov.lean
#print axioms CpmProofs.assocKernel_naturality_type
#print axioms CpmProofs.punitLeftUnitor_naturality_type
#print axioms CpmProofs.punitRightUnitor_naturality_type
#print axioms CpmProofs.pentagon_type
#print axioms CpmProofs.triangle_type
#print axioms CpmProofs.StochMarkov.assocKernel_isMarkov
#print axioms CpmProofs.StochMarkov.assocKernelInv_isMarkov
#print axioms CpmProofs.StochMarkov.pLeftUnitorKernel_isMarkov
#print axioms CpmProofs.StochMarkov.pLeftUnitorKernelInv_isMarkov
#print axioms CpmProofs.StochMarkov.pRightUnitorKernel_isMarkov
#print axioms CpmProofs.StochMarkov.pRightUnitorKernelInv_isMarkov
#print axioms CpmProofs.StochMarkov.assocKernel_comp_inv
#print axioms CpmProofs.StochMarkov.assocKernel_inv_comp
#print axioms CpmProofs.StochMarkov.pLeftUnitorKernel_comp_inv
#print axioms CpmProofs.StochMarkov.pLeftUnitorKernel_inv_comp
#print axioms CpmProofs.StochMarkov.pRightUnitorKernel_comp_inv
#print axioms CpmProofs.StochMarkov.pRightUnitorKernel_inv_comp
#print axioms CpmProofs.StochMarkov.monoidalCategory

-- StochSelfEnrichment.lean
#print axioms CpmProofs.measurable_kernel_toFun
#print axioms CpmProofs.measurable_kernel_eval
#print axioms CpmProofs.measurable_kernel_apply

-- WeightedColimit.lean
#print axioms CpmProofs.WeightedColimit.desc_hom_naturality

-- EnrichedBridge.lean
#print axioms CpmProofs.lanValue_eq_integrateAlong
#print axioms CpmProofs.PointwiseEnrichedLeftKanExtension.kernelFromWeightedPoint_weightedPointOfKernel
#print axioms CpmProofs.PointwiseEnrichedLeftKanExtension.inv_kernelFromWeightedPoint_weightedPointOfKernel
#print axioms CpmProofs.abstractLanValueFromEnriched_eq_lanValue
#print axioms CpmProofs.abstractLanValueFromEnriched_integral_factorization
#print axioms CpmProofs.abstractLanValueFromEnriched_isStochKanExtension
#print axioms CpmProofs.abstractLanValueOfKernelFromEnriched_eq_lanValue
#print axioms CpmProofs.abstractLanValueOfKernelFromEnriched_integral_factorization
#print axioms CpmProofs.abstractLanValueOfKernelFromEnriched_isStochKanExtension

-- Enriched.lean
#print axioms CpmProofs.enriched_kan_is_condKernel_integration
