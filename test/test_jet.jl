using JET
using CategoricalPopulationDynamics
using Test

@testset "JET static analysis" begin
    JET.test_package(
        CategoricalPopulationDynamics;
        target_modules = (CategoricalPopulationDynamics,),
        toplevel_logger = nothing,
    )
end
