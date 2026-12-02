using Aqua
using CategoricalPopulationDynamics
using StructuredPopulationCore
using Test

@testset "Aqua.jl" begin
    # CategoricalPopulationDynamics intentionally extends StructuredPopulationCore's
    # shared core-interface functions (coarsen, stratify) and ContinuousDomain hooks
    # (discretise_kernel, two-domain left_kan_extension) so the names remain one
    # unified function across the ecorecipes package stack.
    Aqua.test_all(
        CategoricalPopulationDynamics;
        piracies = (
            treat_as_own = [
                StructuredPopulationCore.ContinuousDomain,
                StructuredPopulationCore.coarsen,
                StructuredPopulationCore.stratify,
            ],
        ),
    )
end
