@testset "Time Lag" begin

    @testset "lag_expand LabelledProjectionNet" begin
        net = LabelledProjectionNet(
            [:size],
            :survival_growth => (:size => :size),
            :fecundity => (:size => :size)
        )
        lag_net = lag_expand(net, Dict(:fecundity => 1))

        # States: size_lag0, size_lag1
        @test n_states(lag_net) == 2
        state_names = sname(lag_net)
        @test :size_lag0 in state_names
        @test :size_lag1 in state_names

        # Transitions: survival_growth_lag0, fecundity_lag1, shift_size_lag0_to_1
        trans_names = tname(lag_net)
        @test :survival_growth_lag0 in trans_names
        @test :fecundity_lag1 in trans_names
        @test :shift_size_lag0_to_1 in trans_names
        @test n_transitions(lag_net) == 3
    end

    @testset "lag_expand multi-state net" begin
        net = LabelledProjectionNet(
            [:juvenile, :adult],
            :growth => (:juvenile => :adult),
            :survival => (:adult => :adult),
            :reproduction => (:adult => :juvenile)
        )
        lag_net = lag_expand(net, Dict(:reproduction => 1))

        # 2 states × 2 lag copies = 4 states
        @test n_states(lag_net) == 4
        state_names = sname(lag_net)
        @test :juvenile_lag0 in state_names
        @test :adult_lag0 in state_names
        @test :juvenile_lag1 in state_names
        @test :adult_lag1 in state_names

        # growth_lag0, survival_lag0, reproduction_lag1, shift_juvenile_lag0_to_1, shift_adult_lag0_to_1
        @test n_transitions(lag_net) == 5
    end

    @testset "lag_expand L=2" begin
        net = LabelledProjectionNet(
            [:size],
            :P => (:size => :size),
            :F => (:size => :size)
        )
        lag_net = lag_expand(net, Dict(:F => 2))

        # 1 state × 3 lag copies = 3 states
        @test n_states(lag_net) == 3
        # P_lag0, F_lag2, shift_size_lag0_to_1, shift_size_lag1_to_2
        @test n_transitions(lag_net) == 4
    end

    @testset "lag_expand validation" begin
        net = LabelledProjectionNet(
            [:size],
            :P => (:size => :size)
        )
        @test_throws ArgumentError lag_expand(net, Dict(:P => 0))
    end

    @testset "lag_expand preserves multi-incidence transitions" begin
        net = LabelledProjectionNet()
        add_part!(net, :S; sname = :juvenile)
        add_part!(net, :S; sname = :adult)
        add_part!(net, :S; sname = :seedbank)
        tid = add_part!(net, :T; tname = :reproduction)
        add_part!(net, :Src; src_t = tid, src_s = 1)
        add_part!(net, :Src; src_t = tid, src_s = 2)
        add_part!(net, :Tgt; tgt_t = tid, tgt_s = 3)

        lag_net = lag_expand(net, Dict(:reproduction => 1))
        reproduction_idx = findfirst(==(Symbol(:reproduction, :_lag1)), tname(lag_net))

        @test reproduction_idx !== nothing
        @test Set(sname(lag_net, s) for s in sources(lag_net, reproduction_idx)) ==
            Set([:juvenile_lag1, :adult_lag1])
        @test Set(sname(lag_net, s) for s in targets(lag_net, reproduction_idx)) ==
            Set([:seedbank_lag0])
    end

    @testset "lag_expand ValuedProjectionNet" begin
        vnet = ValuedProjectionNet(
            [:seed, :small, :large],
            :survival => [
                (:seed => :small) => 0.2, (:small => :large) => 0.4,
                (:small => :small) => 0.3, (:large => :large) => 0.7,
            ],
            :fecundity => [(:large => :seed) => 5.0, (:small => :seed) => 1.0]
        )

        vnet_lag = lag_expand(vnet, Dict(:fecundity => 1))

        # 3 stages × 2 lag copies = 6 expanded stages
        @test length(stage_names(vnet_lag)) == 6

        # to_matrix should produce the augmented 6×6 matrix
        A_lag = to_matrix(vnet_lag)
        @test size(A_lag) == (6, 6)

        # Top-left 3×3 block should be U (survival at lag 0)
        U = transition_matrix(vnet, :survival)
        @test A_lag[1:3, 1:3] ≈ U

        # Top-right 3×3 block should be F (fecundity at lag 1)
        F = transition_matrix(vnet, :fecundity)
        @test A_lag[1:3, 4:6] ≈ F

        # Bottom-left 3×3 block should be I (identity shifts)
        @test A_lag[4:6, 1:3] ≈ Matrix{Float64}(I, 3, 3)

        # Bottom-right 3×3 block should be 0
        @test A_lag[4:6, 4:6] ≈ zeros(3, 3)
    end

    @testset "ValuedProjectionNet lag matches expand_lag_matrix" begin
        using StructuredPopulationCore: expand_lag_matrix, TimeLagStructure

        vnet = ValuedProjectionNet(
            [:seed, :small, :large],
            :survival => [
                (:seed => :small) => 0.2, (:small => :large) => 0.4,
                (:small => :small) => 0.3, (:large => :large) => 0.7,
            ],
            :fecundity => [(:large => :seed) => 5.0, (:small => :seed) => 1.0]
        )

        U = transition_matrix(vnet, :survival)
        F = transition_matrix(vnet, :fecundity)

        # Categorical lag expansion
        vnet_lag = lag_expand(vnet, Dict(:fecundity => 1))
        A_cat = to_matrix(vnet_lag)

        # Direct expand_lag_matrix
        A_direct = expand_lag_matrix([U, F], TimeLagStructure(1))

        @test A_cat ≈ A_direct
    end

    @testset "lag_stratify" begin
        using StructuredPopulationCore: expand_lag_matrix, TimeLagStructure

        U = [0.0 0.0; 0.5 0.3]
        F = [0.0 2.0; 0.0 0.0]
        D = [0.8 0.2; 0.3 0.7]  # 2-patch dispersal

        lag_struct = TimeLagStructure(1)
        A_ls = lag_stratify([U, F], D, lag_struct)

        # (L+1)m × (L+1)m = 4×4 lag matrix, then 2 patches → 8×8
        @test size(A_ls) == (8, 8)

        # Demographic top rows are stratified by D, while delay-shift memory registers are
        # patch-local identities (I within each patch, 0 across patches — NOT kron(D, I)).
        @test A_ls[1:2, 1:2] ≈ D[1, 1] .* U
        @test A_ls[1:2, 3:4] ≈ D[1, 1] .* F
        @test A_ls[1:2, 5:6] ≈ D[1, 2] .* U
        @test A_ls[1:2, 7:8] ≈ D[1, 2] .* F
        @test A_ls[3:4, 1:2] ≈ Matrix{Float64}(I, 2, 2)   # patch 1 lag0 -> lag1 shift = I
        @test A_ls[3:4, 5:6] ≈ zeros(2, 2)               # NO cross-patch shift dispersal
        @test A_ls[7:8, 5:6] ≈ Matrix{Float64}(I, 2, 2)   # patch 2 lag0 -> lag1 shift = I
        @test A_ls[7:8, 1:2] ≈ zeros(2, 2)               # NO cross-patch shift dispersal
    end

    @testset "Lag-stratification commutativity (permutation similarity & full spectrum)" begin
        using StructuredPopulationCore: expand_lag_matrix, TimeLagStructure

        # Permutation matrix mapping (patch, lag, stage) -> (lag, patch, stage)
        function perm_patch_lag(p::Int, n_lags::Int, m::Int)
            N = p * n_lags * m
            P = zeros(Float64, N, N)
            for s in 1:p, k in 0:(n_lags - 1), i in 1:m
                old_idx = ((s - 1) * n_lags + k) * m + i
                new_idx = (k * p + (s - 1)) * m + i
                P[new_idx, old_idx] = 1.0
            end
            return P
        end

        U = [0.0 0.0; 0.5 0.3]
        F = [0.0 2.0; 0.0 0.0]

        # Test BOTH column-stochastic D and lossy dispersal D (ρ(D) < 1)!
        # Regression: previously lag_stratify used stratify(K_lag, D) = kron(D, K_lag),
        # which double-dispersed lagged fecundity (D^2 ⊗ F) and broke both permutation
        # similarity and eigenvalues (even dominant λ!) for lossy D.
        for D in ([0.8 0.2; 0.3 0.7], [0.5 0.1; 0.2 0.4])
            lag_struct = TimeLagStructure(1)
            A_lag_strat = lag_stratify([U, F], D, lag_struct)
            A_strat_lag = expand_lag_matrix([stratify(U, D), stratify(F, D)], lag_struct)

            P = perm_patch_lag(2, 2, 2)
            @test P * A_lag_strat * P' ≈ A_strat_lag atol = 1.0e-14

            # Full spectrum equality (all eigenvalues, not just dominant λ)
            ev1 = sort(eigvals(A_lag_strat); by = z -> (real(z), imag(z)))
            ev2 = sort(eigvals(A_strat_lag); by = z -> (real(z), imag(z)))
            @test ev1 ≈ ev2 atol = 1.0e-10
            @test lambda(A_lag_strat) ≈ lambda(A_strat_lag) atol = 1.0e-10
        end

        # Multi-lag L = 2 with 3-patch lossy dispersal
        D3 = [0.5 0.1 0.0; 0.2 0.4 0.1; 0.0 0.1 0.6]
        F2 = [0.0 1.2; 0.0 0.0]
        lag2 = TimeLagStructure(2)
        A_ls2 = lag_stratify([U, F, F2], D3, lag2)
        A_sl2 = expand_lag_matrix([stratify(U, D3), stratify(F, D3), stratify(F2, D3)], lag2)
        P3 = perm_patch_lag(3, 3, 2)
        @test P3 * A_ls2 * P3' ≈ A_sl2 atol = 1.0e-14
        ev_a = sort(eigvals(A_ls2); by = z -> (real(z), imag(z)))
        ev_b = sort(eigvals(A_sl2); by = z -> (real(z), imag(z)))
        @test ev_a ≈ ev_b atol = 1.0e-10
    end

    @testset "Lambda of lagged ValuedProjectionNet" begin
        vnet = ValuedProjectionNet(
            [:seed, :small, :large],
            :survival => [
                (:seed => :small) => 0.2, (:small => :large) => 0.4,
                (:small => :small) => 0.3, (:large => :large) => 0.7,
            ],
            :fecundity => [(:large => :seed) => 5.0, (:small => :seed) => 1.0]
        )

        # Standard lambda
        A_std = to_matrix(vnet)
        λ_std = lambda(A_std)

        # Lagged lambda
        vnet_lag = lag_expand(vnet, Dict(:fecundity => 1))
        A_lag = to_matrix(vnet_lag)
        λ_lag = lambda(A_lag)

        @test λ_lag > 0
        @test isfinite(λ_lag)
        # Lagged and standard should differ
        @test !isapprox(λ_lag, λ_std; atol = 1.0e-4)
    end

end
