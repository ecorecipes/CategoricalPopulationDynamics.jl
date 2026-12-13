# Discretisation, Reconstruction, and Round-Trip Diagnostics
Simon Frost

## Overview

Moving between continuous integral projection kernels (IPMs) and
discrete projection matrices (MPMs) relies on a
**projection–prolongation pair** on a meshed domain $D$:

- **Quadrature projection** (`left_kan_extension`): discretise a
  continuous kernel into a matrix (IPM → MPM)
- **Piecewise-constant prolongation** (`right_kan_extension`): embed a
  discrete matrix as a piecewise-constant kernel on the bins of $D$ (MPM
  → IPM)

For midpoint quadrature, these two operators satisfy the **retraction
identity** $\text{project} \circ \text{prolong} = \mathrm{Id}$
(discretising a reconstructed matrix recovers the matrix exactly), while
the opposite composite $\text{prolong} \circ \text{project}$ is a
piecewise-constant approximation of a smooth kernel. The functions
`left_kan_extension`, `right_kan_extension`, `unit_error`,
`counit_error`, and `adjunction_errors` retain their historical names
for API compatibility (in the abstract categorical theory formalized in
[`proofs/CpmProofs.md`](../../proofs/CpmProofs.md), $\text{Lan}_D$ and
$\text{Ran}_D$ are left and right adjoints to the restriction functor
$D^*$ in the same direction, rather than opposite maps forming an
adjunction with each other).

This vignette explores mesh convergence, round-trip diagnostics, and
practical guidelines for choosing mesh resolution.

## Setup

``` julia
using CategoricalPopulationDynamics
using LinearAlgebra
using StructuredPopulationCore: lambda
using Plots
```

## A Concrete Kernel

We use a well-studied perennial plant kernel for demonstrations:

``` julia
# Survival: logistic function of size
s(z) = 1.0 / (1.0 + exp(-(0.5 + 0.3 * z)))

# Growth: Gaussian transition kernel
g(z_new, z) = exp(-0.5 * ((z_new - (0.2 + 0.8 * z)) / 0.5)^2) / (0.5 * sqrt(2π))

# Fecundity
f_rate(z) = exp(0.1 + 0.2 * z)
recruit_dist(z_new) = exp(-0.5 * ((z_new - 0.5) / 0.3)^2) / (0.3 * sqrt(2π))

# Sub-kernels
P_kernel(z_new, z) = s(z) * g(z_new, z)
F_kernel(z_new, z) = f_rate(z) * recruit_dist(z_new)
full_kernel(z_new, z) = P_kernel(z_new, z) + F_kernel(z_new, z)
```

    full_kernel (generic function with 1 method)

## Quadrature Projection: Discretisation (`left_kan_extension`)

`left_kan_extension` converts a continuous kernel to a matrix via the
midpoint rule:

$$A_{ij} = h \cdot K(z_i, z_j)$$

### Effect of Mesh Resolution

The quality of discretisation depends on the number of mesh points.
Let’s see how $\lambda$ converges:

``` julia
mesh_sizes = [10, 20, 30, 50, 75, 100, 150, 200]
lambdas = Float64[]

for n in mesh_sizes
    dom = ContinuousProjectionDomain(0.0, 5.0, n)
    A = left_kan_extension(full_kernel, dom)
    push!(lambdas, lambda(A))
end

# Reference value at high resolution
dom_ref = ContinuousProjectionDomain(0.0, 5.0, 500)
A_ref = left_kan_extension(full_kernel, dom_ref)
λ_ref = lambda(A_ref)

println("Reference λ (n=500): ", round(λ_ref, digits=8))
for (n, λ) in zip(mesh_sizes, lambdas)
    err = abs(λ - λ_ref) / λ_ref * 100
    println("  n=", lpad(n, 3), ": λ=", round(λ, digits=6),
        "  (", round(err, digits=4), "% error)")
end
```

    Reference λ (n=500): 1.79131842
      n= 10: λ=1.81298  (1.2093% error)
      n= 20: λ=1.797609  (0.3512% error)
      n= 30: λ=1.794116  (0.1562% error)
      n= 50: λ=1.79232  (0.0559% error)
      n= 75: λ=1.791758  (0.0245% error)
      n=100: λ=1.791561  (0.0136% error)
      n=150: λ=1.791421  (0.0057% error)
      n=200: λ=1.791372  (0.003% error)

``` julia
plot(mesh_sizes, lambdas,
    xlabel="Number of mesh points",
    ylabel="λ",
    title="Convergence of λ with mesh resolution",
    marker=:circle, markersize=5,
    label="λ(n)", linewidth=2, color=:blue)
hline!([λ_ref], label="λ (n=500)", linestyle=:dash, color=:red)
```

![](02_kan_extensions_files/figure-commonmark/cell-5-output-1.svg)

``` julia
errors = abs.(lambdas .- λ_ref) ./ λ_ref
plot(mesh_sizes, errors,
    xlabel="Number of mesh points",
    ylabel="Relative error in λ",
    title="Convergence rate",
    marker=:circle, markersize=5,
    label=false, linewidth=2, color=:blue,
    yscale=:log10, xscale=:log10)
```

![](02_kan_extensions_files/figure-commonmark/cell-6-output-1.svg)

The midpoint rule converges quadratically ($O(h^2)$) — doubling the mesh
points reduces the error by a factor of 4.

## Piecewise-Constant Prolongation: Reconstruction (`right_kan_extension`)

`right_kan_extension` constructs a piecewise-constant kernel from a
matrix:

$$K_{pw}(z', z) = \frac{A_{ij}}{h} \quad \text{where } z \in B_j,\; z' \in B_i$$

``` julia
domain = ContinuousProjectionDomain(0.0, 5.0, 20)
A = left_kan_extension(P_kernel, domain)
K_pw = right_kan_extension(A, domain)

# Compare original and piecewise kernels along a slice
z_eval = range(0.0, 5.0; length=200)
z_fixed = 2.5

original = [P_kernel(z_new, z_fixed) for z_new in z_eval]
piecewise = [K_pw(z_new, z_fixed) for z_new in z_eval]

plot(z_eval, original, label="Original K(z', 2.5)", linewidth=2, color=:blue)
plot!(z_eval, piecewise, label="Piecewise K_pw(z', 2.5)", linewidth=2,
    color=:red, linestyle=:dash, alpha=0.8)
xlabel!("z'")
ylabel!("Kernel value")
title!("Right Kan extension (n=20)")
```

![](02_kan_extensions_files/figure-commonmark/cell-7-output-1.svg)

### Improving Resolution

``` julia
p = plot(z_eval, original, label="Original kernel", linewidth=2, color=:black)

for (n, c) in [(10, :red), (20, :orange), (50, :blue)]
    dom_n = ContinuousProjectionDomain(0.0, 5.0, n)
    A_n = left_kan_extension(P_kernel, dom_n)
    K_n = right_kan_extension(A_n, dom_n)
    pw_n = [K_n(z_new, z_fixed) for z_new in z_eval]
    plot!(p, z_eval, pw_n, label="n=$n", color=c, alpha=0.7)
end

xlabel!("z'")
ylabel!("Kernel value")
title!("Right Kan extension at increasing resolution")
p
```

![](02_kan_extensions_files/figure-commonmark/cell-8-output-1.svg)

The piecewise reconstruction converges to the original kernel as mesh
resolution increases.

## Round-Trip Diagnostics

### Matrix Retraction Error (`unit_error`)

The matrix round-trip error (`unit_error`, retained under its historical
API name) checks the retraction identity
$\text{project}(\text{prolong}(A)) = A$ — whether discretising a
piecewise-constant kernel recovers the original matrix:

$$e_{\text{retract}}(A) = \frac{\|\text{project}(\text{prolong}(A)) - A\|_F}{\|A\|_F}$$

For midpoint quadrature, this is zero up to floating-point precision:

``` julia
for n in [10, 20, 50, 100]
    dom = ContinuousProjectionDomain(0.0, 5.0, n)
    A = left_kan_extension(P_kernel, dom)
    ue = unit_error(A, dom)
    println("n=", lpad(n, 3), ": unit error = ", ue)
end
```

    n= 10: unit error = 0.0
    n= 20: unit error = 0.0
    n= 50: unit error = 0.0
    n=100: unit error = 0.0

The retraction error is zero to machine precision because the midpoint
rule exactly inverts piecewise-constant reconstruction at the bin
midpoints.

### Kernel Reconstruction Error (`counit_error`)

The kernel round-trip error (`counit_error`, retained under its
historical API name) measures the relative $L^2$ distance between the
piecewise-constant reconstruction $\text{prolong}(\text{project}(K))$
and the original smooth kernel $K$:

$$e_{\text{recon}}(K) = \frac{\|\text{prolong}(\text{project}(K)) - K\|_{L^2}}{\|K\|_{L^2}}$$

This error is positive for smooth kernels and decreases with mesh
refinement:

``` julia
counit_errors = Float64[]
ns = [10, 20, 30, 50, 75, 100, 150, 200]

for n in ns
    dom = ContinuousProjectionDomain(0.0, 5.0, n)
    ce = counit_error(P_kernel, dom; n_quad=500)
    push!(counit_errors, ce)
    println("n=", lpad(n, 3), ": counit error = ", round(ce, digits=6))
end
```

    n= 10: counit error = 0.2538
    n= 20: counit error = 0.128719
    n= 30: counit error = 0.086061
    n= 50: counit error = 0.051515
    n= 75: counit error = 0.034487
    n=100: counit error = 0.025432
    n=150: counit error = 0.017246
    n=200: counit error = 0.012886

``` julia
plot(ns, counit_errors,
    xlabel="Number of mesh points",
    ylabel="Counit error (L² relative)",
    title="Counit error convergence",
    marker=:circle, markersize=5,
    label=false, linewidth=2, color=:purple,
    yscale=:log10, xscale=:log10)
```

![](02_kan_extensions_files/figure-commonmark/cell-11-output-1.svg)

### Combined Diagnostics

The `adjunction_errors` function computes both errors plus $\lambda$
comparison in one call:

``` julia
domain = ContinuousProjectionDomain(0.0, 5.0, 50)
errs = adjunction_errors(full_kernel, domain; n_quad=500)

println("Unit error:     ", round(errs.unit, digits=15))
println("Counit error:   ", round(errs.counit, digits=6))
println("λ (from kernel): ", round(errs.lambda_kernel, digits=8))
println("λ (from matrix): ", round(errs.lambda_matrix, digits=8))
```

    Unit error:     0.0
    Counit error:   0.063184
    λ (from kernel): 1.79136878
    λ (from matrix): 1.79231987

## Kernel Shape and Discretisation Quality

Different kernel shapes discretise with different accuracy. Narrow
kernels (small $\sigma$) require finer meshes:

``` julia
# Narrow growth kernel (σ = 0.2)
g_narrow(z_new, z) = exp(-0.5 * ((z_new - (0.2 + 0.8*z)) / 0.2)^2) / (0.2 * sqrt(2π))
K_narrow(z_new, z) = s(z) * g_narrow(z_new, z)

# Wide growth kernel (σ = 1.0)
g_wide(z_new, z) = exp(-0.5 * ((z_new - (0.2 + 0.8*z)) / 1.0)^2) / (1.0 * sqrt(2π))
K_wide(z_new, z) = s(z) * g_wide(z_new, z)

ns = [10, 20, 50, 100, 200]
ce_narrow = Float64[]
ce_wide = Float64[]

for n in ns
    dom = ContinuousProjectionDomain(0.0, 5.0, n)
    push!(ce_narrow, counit_error(K_narrow, dom; n_quad=500))
    push!(ce_wide, counit_error(K_wide, dom; n_quad=500))
end

plot(ns, ce_narrow, label="Narrow kernel (σ=0.2)", marker=:circle,
    linewidth=2, color=:red, yscale=:log10, xscale=:log10)
plot!(ns, ce_wide, label="Wide kernel (σ=1.0)", marker=:square,
    linewidth=2, color=:blue)
xlabel!("Mesh points")
ylabel!("Counit error")
title!("Discretisation quality vs kernel width")
```

![](02_kan_extensions_files/figure-commonmark/cell-13-output-1.svg)

Narrow kernels require finer meshes because their sharp features are
poorly captured by piecewise-constant approximation.

## Practical Guidelines

How many mesh points are needed depends on both the kernel width
$\sigma$ and the target accuracy. Note that when a wide fecundity
sub-kernel dominates $\lambda$, a coarse 1% tolerance on $\lambda$ alone
can be satisfied at small $n$ even when the narrow growth kernel is
still poorly resolved. Checking both a tight $\lambda$ tolerance
(`< 0.1%` relative error on the survival–growth kernel) and the $L^2$
kernel reconstruction error (`counit_error < 0.10`) clearly shows why
narrower kernels require finer meshes:

``` julia
# Demonstrate recommended mesh sizes for different kernel widths
sigmas = [0.05, 0.1, 0.2, 0.5, 1.0]
λ_tol = 1e-3      # 0.1% relative error in λ(P)
recon_tol = 0.10  # 10% L² reconstruction error

min_n_λ = Int[]
min_n_recon = Int[]
mesh_candidates = [10, 20, 30, 50, 75, 100, 150, 200, 300]

println(rpad("σ", 8), rpad("min n (<0.1% λ err)", 22), "min n (<10% L² recon err)")
println("-"^56)
for σ in sigmas
    g_test(z_new, z) = exp(-0.5 * ((z_new - (0.2 + 0.8*z)) / σ)^2) / (σ * sqrt(2π))
    K_test(z_new, z) = s(z) * g_test(z_new, z)

    λ_ref_σ = lambda(left_kan_extension(K_test, ContinuousProjectionDomain(0.0, 5.0, 500)))
    n_λ = mesh_candidates[end]
    for n in mesh_candidates
        dom = ContinuousProjectionDomain(0.0, 5.0, n)
        λ_n = lambda(left_kan_extension(K_test, dom))
        if abs(λ_n - λ_ref_σ) / λ_ref_σ < λ_tol
            n_λ = n
            break
        end
    end
    n_rec = mesh_candidates[end]
    for n in mesh_candidates
        dom = ContinuousProjectionDomain(0.0, 5.0, n)
        if counit_error(K_test, dom; n_quad=500) < recon_tol
            n_rec = n
            break
        end
    end
    push!(min_n_λ, n_λ)
    push!(min_n_recon, n_rec)
    println(rpad(σ, 8), rpad(n_λ, 22), n_rec)
end

@assert min_n_λ[1] > min_n_λ[end]
@assert min_n_recon[1] > min_n_recon[end]
```

    σ       min n (<0.1% λ err)   min n (<10% L² recon err)
    --------------------------------------------------------
    0.05    75                    300
    0.1     30                    150
    0.2     20                    75
    0.5     20                    30
    1.0     20                    20

For the narrowest growth kernel ($\sigma = 0.05$), achieving `< 0.1%`
error in $\lambda$ requires $n = 75$ mesh points (versus $n = 20$ for
$\sigma = 1.0$), and achieving `< 10%` $L^2$ kernel reconstruction error
requires $n = 300$ mesh points (versus $n = 20$ for $\sigma = 1.0$).

## Summary

In this vignette we explored quadrature projection, piecewise-constant
reconstruction, and mesh convergence:

1.  **Quadrature projection (`left_kan_extension`)** discretises smooth
    kernels with $O(h^2)$ convergence under the midpoint rule
2.  **Piecewise-constant prolongation (`right_kan_extension`)** embeds
    discrete matrices back as piecewise-constant kernels
3.  **Matrix retraction error (`unit_error`)** vanishes identically
    under the midpoint rule
    ($\text{project} \circ \text{prolong} = \mathrm{Id}$)
4.  **Kernel reconstruction error (`counit_error`)** decreases with mesh
    refinement as smooth kernels are progressively better approximated
5.  **Kernel width** governs the required mesh resolution — narrower
    kernels need finer meshes for both accurate $\lambda$ and accurate
    kernel reconstruction

The next vignette covers compositional model construction via UWDs and
ProjectionSharers.
