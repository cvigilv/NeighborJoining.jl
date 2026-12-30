###
# BioNJ (Gascuel 1997)
###

module BioNeighborJoining

using ArgCheck
using ..NeighborJoining: NJClust

"""
    bioNJ(d::AbstractMatrix{<:Number})

BioNJ is an improved version of the Neighbor-Joining algorithm from

> Gascuel, O. BIONJ: an improved version of the NJ algorithm based on a simple model of sequence data. Molecular Biology and Evolution 14, 685–695 (1997).

Like [`regNJ`](@ref), BioNJ selects pairs using the Saitou–Nei / Studier–Keppler criterion
and has `O(n^3)` time complexity, recovering the exact tree for additive distance matrices.
Unlike standard NJ, it tracks a first-order variance matrix initialized to `d` and uses a
minimum-variance weight `λ ∈ [0, 1]` during each matrix reduction step, improving topological
accuracy on non-additive distance matrices with heterogeneous evolutionary rates.

# Arguments
* `d`: an `n × n` square symmetric distance matrix

# Returns
* `NJClust` struct with fields `merges` and `heights`

# Examples
```jldoctest
julia> d = [
           0  5  9  9 8
           5  0 10 10 9
           9 10  0  8 7
           9 10  8  0 3
           8  9  7  3 0
       ];

julia> njclusts = bioNJ(d)
NJClust{Int64, Float64}([-2 -1; -3 1; -4 2; -5 3], [3.0 2.0; 4.0 3.0; 2.0 2.0; 0.5 0.5])

julia> nwstring = newickstring(njclusts)
"(5:5.000000e-01,(4:2.000000e+00,(3:4.000000e+00,(2:3.000000e+00,1:2.000000e+00):3.000000e+00):2.000000e+00):5.000000e-01):0.000000e+00;"
```
"""
function bioNJ(d::AbstractMatrix{<:Number})
    @argcheck allequal(size(d))

    n = size(d, 1)
    working_d = Matrix{Float64}(undef, n, n)
    working_v = Matrix{Float64}(undef, n, n)
    rows, cols = axes(d)
    @inbounds for (j_dst, j_src) in enumerate(cols), (i_dst, i_src) in enumerate(rows)
        val = i_dst == j_dst ? 0.0 : Float64(d[i_src, j_src])
        working_d[i_dst, j_dst] = val
        working_v[i_dst, j_dst] = val
    end

    merges = zeros(Int, n - 1, 2)
    heights = zeros(Float64, n - 1, 2)
    bioNJ!(merges, heights, working_d, working_v)
    return NJClust(merges, heights)
end

function bioNJ!(
    merges::AbstractMatrix{Int},
    heights::AbstractMatrix{Float64},
    D::Matrix{Float64},
    V::Matrix{Float64},
)
    n = size(D, 1)
    active = collect(1:n)
    nodelabels = collect(1:n)
    S = Vector{Float64}(undef, n)

    # Initial row/column sums S_i
    @inbounds for j in 1:n
        s = 0.0
        for i in 1:n
            s += D[i, j]
        end
        S[j] = s
    end

    for mergestep in 1:(n - 1)
        r = length(active)

        # Find pair (a, b) minimizing Q_ij = (r - 2) * d_ij - S_i - S_j (Formula 1)
        pos_a, pos_b = _best_pair(D, S, active, r)
        @inbounds a = active[pos_a]
        @inbounds b = active[pos_b]

        # Record merge indices
        @inbounds merges[mergestep, 1] = _mergeidx(nodelabels[a], n)
        @inbounds merges[mergestep, 2] = _mergeidx(nodelabels[b], n)

        # Compute branch lengths (Formula 2)
        @inbounds d_ab = D[a, b]
        β = r > 2 ? (S[a] - S[b]) / (2 * (r - 2)) : 0.0
        la = 0.5 * d_ab + β
        lb = d_ab - la

        # Store non-negative branch lengths (Kuhner and Felsenstein, 1994),
        # while keeping raw la, lb for Formula 4 so topology is unaffected.
        ha, hb = la, lb
        if hb < 0.0
            ha -= hb
            hb = 0.0
        elseif ha < 0.0
            hb -= ha
            ha = 0.0
        end
        @inbounds heights[mergestep, 1] = ha
        @inbounds heights[mergestep, 2] = hb

        # Reduce distance matrix (Formula 4), variance matrix (Formula 10), and sums S
        if r > 3
            @inbounds v_ab = V[a, b]
            λ = _lambda(V, active, a, b, v_ab, r)
            one_minus_λ = 1.0 - λ
            var_penalty = λ * one_minus_λ * v_ab
            s_new = 0.0
            @inbounds for idx in 1:r
                c = active[idx]
                (c == a || c == b) && continue
                d_ca = D[c, a]
                d_cb = D[c, b]
                d_new = λ * (d_ca - la) + one_minus_λ * (d_cb - lb)
                v_new = λ * V[c, a] + one_minus_λ * V[c, b] - var_penalty
                D[c, b] = D[b, c] = d_new
                V[c, b] = V[b, c] = v_new
                S[c] = S[c] - d_ca - d_cb + d_new
                s_new += d_new
            end
            @inbounds S[b] = s_new
        elseif r == 3
            # At r == 3, Formula 4 is independent of λ and equals (d_ac + d_bc - d_ab) / 2
            s_new = 0.0
            @inbounds for idx in 1:r
                c = active[idx]
                (c == a || c == b) && continue
                d_ca = D[c, a]
                d_cb = D[c, b]
                d_new = 0.5 * (d_ca + d_cb - d_ab)
                D[c, b] = D[b, c] = d_new
                S[c] = d_new
                s_new += d_new
            end
            @inbounds S[b] = s_new
        end

        @inbounds nodelabels[b] = n + mergestep
        deleteat!(active, pos_a)
    end
    return nothing
end

_mergeidx(i, n) = i ≤ n ? -i : i - n

function _best_pair(D::Matrix{Float64}, S::Vector{Float64}, active::Vector{Int}, r::Int)
    min_Q = Inf
    pos_a = 2
    pos_b = 1
    r_minus_2 = Float64(r - 2)
    @inbounds for jj in 1:(r - 1)
        j = active[jj]
        sj = S[j]
        for ii in (jj + 1):r
            i = active[ii]
            cur_Q = r_minus_2 * D[i, j] - S[i] - sj
            if cur_Q < min_Q
                min_Q = cur_Q
                pos_a = ii
                pos_b = jj
            end
        end
    end
    return pos_a, pos_b
end

# Optimal variance-minimizing weight λ* clamped to [0, 1] (Formula 9)
function _lambda(
    V::Matrix{Float64},
    active::Vector{Int},
    a::Int,
    b::Int,
    v_ab::Float64,
    r::Int,
)
    if v_ab <= 0.0
        return 0.5
    end
    diff_sum = 0.0
    @inbounds for idx in 1:r
        c = active[idx]
        (c == a || c == b) && continue
        diff_sum += V[c, b] - V[c, a]
    end
    λ = 0.5 + diff_sum / (2 * (r - 2) * v_ab)
    return clamp(λ, 0.0, 1.0)
end

end
