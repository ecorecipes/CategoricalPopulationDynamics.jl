@testset "Rand(C) environmental stochasticity" begin
    @testset "StochasticKernelSet construction and accessors" begin
        A1 = [0.0 2.0; 0.4 0.1]
        A2 = [0.0 4.0; 0.6 0.2]
        sks = StochasticKernelSet([A1, A2], [3.0, 7.0])
        @test n_environments(sks) == 2
        @test state_dim(sks) == 2
        @test sks.weights ≈ [0.3, 0.7]
        @test expected_kernel(sks) ≈ 0.3 .* A1 .+ 0.7 .* A2

        sks_unif = StochasticKernelSet([A1, A2])
        @test sks_unif.weights ≈ [0.5, 0.5]

        @test_throws ArgumentError StochasticKernelSet([A1], [0.5, 0.5])
        @test_throws ArgumentError StochasticKernelSet(Matrix{Float64}[], Float64[])
        @test_throws ArgumentError StochasticKernelSet([A1], [-1.0])
        @test_throws ArgumentError StochasticKernelSet([A1], [0.0])
        @test_throws ArgumentError StochasticKernelSet([ones(2, 2), ones(3, 3)], [0.5, 0.5])
    end

    @testset "dirac_embed and expected_kernel roundtrip" begin
        A = [0.2 3.0; 0.5 0.4]
        sks = dirac_embed(A)
        @test n_environments(sks) == 1
        @test expected_kernel(sks) ≈ A
        res = stochastic_growth_rate(sks; horizon=2_000, burn_in=200, n_replicates=3,
                                     rng=Random.Xoshiro(101))
        @test isapprox(res.lambda_s, lambda(A); rtol=1e-4)
        @test isfinite(res.se)
    end

    @testset "Tuljapurkar bound λ_s ≤ ρ(E[K])" begin
        A_good = [0.1 5.0; 0.8 0.2]
        A_bad  = [0.1 1.0; 0.2 0.1]
        sks = StochasticKernelSet([A_good, A_bad], [0.5, 0.5])
        tb = tuljapurkar_bound(sks)
        @test tb.is_primitive == true
        @test tb.bound ≈ lambda(0.5 .* (A_good .+ A_bad))
        res = stochastic_growth_rate(sks; horizon=10_000, burn_in=500, n_replicates=5,
                                     rng=Random.Xoshiro(202))
        @test res.lambda_s < tb.bound
        @test res.ci_lower <= res.log_lambda_s <= res.ci_upper
    end

    @testset "Extinction guard (regression: no 0.0/0 NaN)" begin
        # Deterministic extinction (zero matrix): previously divided 0.0 / 0 -> NaN
        sks_zero = StochasticKernelSet([zeros(2, 2)], [1.0])
        res_zero = stochastic_growth_rate(sks_zero; horizon=100, burn_in=10, n_replicates=3,
                                          rng=Random.Xoshiro(303))
        @test res_zero.lambda_s == 0.0
        @test res_zero.log_lambda_s == -Inf
        @test !isnan(res_zero.lambda_s)
        @test !isnan(res_zero.log_lambda_s)

        # Catastrophic extinction environment with positive probability:
        # previously ignored post-extinction steps and returned a finite positive λ_s
        sks_cat = StochasticKernelSet([[0.0 2.0; 0.5 0.5], zeros(2, 2)], [0.8, 0.2])
        res_cat = stochastic_growth_rate(sks_cat; horizon=200, burn_in=10, n_replicates=3,
                                         rng=Random.Xoshiro(404))
        @test res_cat.lambda_s == 0.0
        @test res_cat.log_lambda_s == -Inf
    end

    @testset "_is_primitive boolean adjacency reachability (regression: no float underflow)" begin
        # 20x20 primitive matrix with entries 1e-10: float powers A^362 ~ 1e-3620 underflow to 0.0
        n = 20
        A_tiny = zeros(n, n)
        for i in 1:(n - 1)
            A_tiny[i + 1, i] = 1e-10
        end
        A_tiny[1, n] = 1e-10
        A_tiny[1, n - 1] = 1e-10  # makes cycle lengths n and n-1 (gcd = 1 -> primitive)
        @test CategoricalPopulationDynamics._is_primitive(A_tiny) == true
        @test tuljapurkar_bound(dirac_embed(A_tiny)).is_primitive == true

        # Periodic (imprimitive) cycle
        P_cyc = [0.0 0.0 1.0; 1.0 0.0 0.0; 0.0 1.0 0.0]
        @test CategoricalPopulationDynamics._is_primitive(P_cyc) == false

        # Reducible matrix
        R_red = [1.0 1.0; 0.0 1.0]
        @test CategoricalPopulationDynamics._is_primitive(R_red) == false

        # 1x1 edge cases
        @test CategoricalPopulationDynamics._is_primitive(fill(1e-200, 1, 1)) == true
        @test CategoricalPopulationDynamics._is_primitive(zeros(1, 1)) == false
        # Negative entries are not nonnegative primitive matrices
        @test CategoricalPopulationDynamics._is_primitive([-1.0 1.0; 1.0 1.0]) == false
    end

    @testset "variance_decomposition (environmental variance)" begin
        A1 = [0.0 4.0; 0.6 0.0]
        A2 = [0.0 2.0; 0.3 0.0]
        sks = StochasticKernelSet([A1, A2], [0.5, 0.5])
        vd = variance_decomposition(sks)
        λ1, λ2 = sqrt(2.4), sqrt(0.6)
        @test vd.lambda_env ≈ [λ1, λ2]
        @test vd.mean_lambda ≈ 0.5 * (λ1 + λ2)
        @test vd.var_env ≈ 0.25 * (λ1 - λ2)^2

        # Constant environment has zero environmental variance
        vd_const = variance_decomposition(StochasticKernelSet([A1, A1]))
        @test vd_const.var_env ≈ 0.0 atol=1e-14
    end

    @testset "ModelCubeVertex" begin
        verts = [ModelCubeVertex(d, e, s) for d in (false, true), e in (false, true), s in (false, true)]
        @test length(unique(verts)) == 8
        @test string(ModelCubeVertex(false, false, false)) == "Meas"
        @test string(ModelCubeVertex(true, true, true)) == "Rand(FinStoch)"
    end
end
