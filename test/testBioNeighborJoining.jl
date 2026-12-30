using NeighborJoining
using NeighborJoining: NJClust
using NewickTree
using NewickTree: Node
using Test

"""
    patristic_distances(t::Node)
shortest branch length path between all leafs with `t` as ancestor
sibling nodes `i`, and `j` of parent `p` would have patristic `distance(i, p) + distance(j, p)`
"""
function patristic_distances(tree::Node)
    leaves = getleaves(tree) |> x -> sort(x; by = name)
    dists = zeros(length(leaves), length(leaves))
    for j in axes(dists, 2), i in (j + 1):lastindex(dists, 1)
        dists[i, j] = dists[j, i] = NewickTree.getdistance(leaves[i], leaves[j])
    end
    return dists
end

## Load test data

d = [
    0  5  9  9 8
    5  0 10 10 9
    9 10  0  8 7
    9 10  8  0 3
    8  9  7  3 0
]

Dnt_leafnames = [
    "Azoto", "Ecoli_K12", "Mtuberculosis_H37Rv", "Xylella_fastidiosa",
    "Xac306", "Pseudo", "Mbovis_AF2122_97", "Xfus4834",
]
Dnt = [
    0.0       0.995214  0.985736   0.998027  0.972612  0.970401  0.985776   0.973262
    0.995214  0.0       0.998149   0.998489  0.995557  0.994368  0.998137   0.995447
    0.985736  0.998149  0.0        0.998713  0.988001  0.994798  0.0208279  0.987918
    0.998027  0.998489  0.998713   0.0       0.993199  0.998325  0.998698   0.993084
    0.972612  0.995557  0.988001   0.993199  0.0       0.986404  0.988083   0.281812
    0.970401  0.994368  0.994798   0.998325  0.986404  0.0       0.994762   0.987006
    0.985776  0.998137  0.0208279  0.998698  0.988083  0.994762  0.0        0.987954
    0.973262  0.995447  0.987918   0.993084  0.281812  0.987006  0.987954   0.0
]

Dnt_biomrgs = [
    -7  -3
    -8  -5
    -6  -1
     2   3
     1   4
    -2   5
    -4   6
]
Dnt_biohgts = [
    0.010421866666666738  0.010406033333333262
    0.14099810174845595   0.14081389825154406
    0.4879810055718607    0.48241999442813926
    0.3478883785497894    0.005802461400415404
    0.4856602296810597    0.003158431366880654
    0.49870646429566123   0.0031055814685146954
    0.24989126785216936   0.24989126785216936
]

## Input validation
@test_throws ArgumentError bioNJ(rand(3, 4))

## Input immutability and alternative matrix types
d_copy = copy(d)
@test bioNJ(d) == NJClust{Int64, Float64}([-2 -1; -3 1; -4 2; -5 3], [3.0 2.0; 4.0 3.0; 2.0 2.0; 0.5 0.5])
@test d == d_copy
@test bioNJ(Float32.(d)) == bioNJ(d)
@test bioNJ(@view d[:, :]) == bioNJ(d)
@test bioNJ(PermutedDimsArray(d, (2, 1))) == bioNJ(d)

# Odd integer distances that yield non-integer intermediate distances
d_odd = [
    0 1 3 4
    1 0 3 4
    3 3 0 5
    4 4 5 0
]
t_odd = readnw(newickstring(bioNJ(d_odd)))
@test patristic_distances(t_odd) ≈ d_odd atol = 1e-4

## Small edge cases (n = 2, n = 3)
@test bioNJ([0.0 3.5; 3.5 0.0]) == NJClust([-2 -1], [1.75 1.75])
d3 = [0.0 3.0 5.0; 3.0 0.0 6.0; 5.0 6.0 0.0]
t3 = readnw(newickstring(bioNJ(d3)))
@test patristic_distances(t3) ≈ d3 atol = 1e-4

## Identical taxa (v_ab == 0 fallback to λ = 0.5)
d_zero = [
    0.0 0.0 4.0 5.0
    0.0 0.0 4.0 5.0
    4.0 4.0 0.0 3.0
    5.0 5.0 3.0 0.0
]
c_zero = bioNJ(d_zero)
@test all(isfinite, heights(c_zero))
@test patristic_distances(readnw(newickstring(c_zero))) ≈ d_zero atol = 1e-4

## Additive 5-taxon example
t_d = readnw(newickstring(bioNJ(d)))
@test patristic_distances(t_d) ≈ d atol = 1e-4

## Non-additive 8-taxon bacterial matrix (Dnt)
njc = bioNJ(Dnt)
t_Dnt = readnw(newickstring(njc, Dnt_leafnames))
@test merges(njc) == Dnt_biomrgs
@test heights(njc) ≈ Dnt_biohgts atol = 1e-6
@test heights(njc) != heights(regNJ(Dnt))
pdistorder = sortperm(Dnt_leafnames)
@test patristic_distances(t_Dnt) ≈ Dnt[pdistorder, pdistorder] atol = 1e-1

## Heterogeneous-rate non-additive 6-taxon matrix (Gascuel 1997 regime)
# True unrooted tree has cherries (1,2), (3,4), (5,6) with short-long branch pairs.
# BioNJ (matching ape::bionj) recovers all three true cherries, whereas standard NJ does not.
D_het = [
    0.0    0.4763 0.0541 0.6235 0.0762 0.4503
    0.4763 0.0    0.5197 1.0151 0.6178 1.1210
    0.0541 0.5197 0.0    0.4340 0.0598 0.5984
    0.6235 1.0151 0.4340 0.0    0.5946 1.0453
    0.0762 0.6178 0.0598 0.5946 0.0    0.5098
    0.4503 1.1210 0.5984 1.0453 0.5098 0.0
]
c_het_bio = bioNJ(D_het)
c_het_reg = regNJ(D_het)
cherries(c) = Set(
    minmax(abs(merges(c)[i, 1]), abs(merges(c)[i, 2]))
    for i in axes(merges(c), 1) if merges(c)[i, 1] < 0 && merges(c)[i, 2] < 0
)
@test cherries(c_het_bio) == Set([(1, 2), (3, 4), (5, 6)])
@test cherries(c_het_reg) != Set([(1, 2), (3, 4), (5, 6)])
# Non-negative heights via Kuhner-Felsenstein, while internal branches match ape::bionj
@test all(>=(0.0), heights(c_het_bio))
@test heights(c_het_bio)[4, 1] ≈ 0.06071447 atol = 1e-6
@test heights(c_het_bio)[4, 2] ≈ 0.04704562 atol = 1e-6
@test sum(heights(c_het_bio)[5, :]) ≈ 0.02145386 atol = 1e-6

## Additive tree recovery on Yule trees and tree varieties
truetrees = readnw.(readlines(joinpath(@__DIR__, "testtrees", "yuletree_l10_n10_s10_scaled_rounded.txt")))
truedists = patristic_distances.(truetrees)
mrghgts = bioNJ.(truedists)
leafnames = ["Tip$i" for i in 0:9]
predtrees = NeighborJoining.newickstring.(merges.(mrghgts), heights.(mrghgts), Ref(leafnames))
preddists = patristic_distances.(readnw.(predtrees))
for i in 1:10
    @test truedists[i] ≈ preddists[i] atol = 1e-4
end

truetrees = readnw.(readlines(joinpath(@__DIR__, "testtrees", "yuletree_l10_n10_s10.txt")))
truedists = patristic_distances.(truetrees)
mrghgts = bioNJ.(truedists)
leafnames = ["Tip$i" for i in 0:9]
predtrees = NeighborJoining.newickstring.(merges.(mrghgts), heights.(mrghgts), Ref(leafnames))
preddists = patristic_distances.(readnw.(predtrees))
for i in 1:10
    @test truedists[i] ≈ preddists[i] atol = 1e-4
end

truetrees = readnw.(readlines(joinpath(@__DIR__, "testtrees", "tree_varieties.nw")))
truedists = patristic_distances.(truetrees)
mrghgts = bioNJ.(truedists)
leafnames = map(x -> name.(x), getleaves.(truetrees))
predtrees = NeighborJoining.newickstring.(merges.(mrghgts), heights.(mrghgts), sort.(leafnames))
preddists = patristic_distances.(readnw.(predtrees))
for (td, pd) in zip(truedists, preddists)
    @test td ≈ pd atol = 1e-4
end
