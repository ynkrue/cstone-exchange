#pragma once

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <vector>

#include "cstone/domain/domaindecomp.hpp"

namespace global_sweep
{
inline cstone::SfcAssignment<unsigned> makeEqualSegmentTree(int numRanks, std::vector<unsigned>& globalLeaves)
{
    constexpr unsigned endKey = cstone::nodeRange<unsigned>(0);
    if (numRanks <= 0 || !std::has_single_bit(unsigned(numRanks)) || unsigned(numRanks) > endKey)
    {
        throw std::invalid_argument("The GROMACS fixture requires a power-of-two rank count within the SFC key range");
    }

    const unsigned        stride = endKey / numRanks;
    std::vector<unsigned> domainBoundaries(numRanks + 1);
    for (int rank = 0; rank < numRanks; ++rank)
    {
        domainBoundaries[rank] = rank * stride;
    }
    domainBoundaries.back() = endKey;

    globalLeaves = cstone::computeSpanningTree<unsigned>(domainBoundaries);
    // DomainFixed assigns the spanning tree using one dummy count per leaf.
    auto assignment = cstone::makeSfcAssignment(numRanks, std::vector<unsigned>(cstone::nNodes(globalLeaves), 1),
                                                globalLeaves.data());

    const unsigned              depth           = cstone::log8ceil(unsigned(numRanks));
    const cstone::TreeNodeIndex leavesPerRank   = stride / cstone::nodeRange<unsigned>(depth);
    const auto                  offsets         = assignment.treeOffsetsConst();
    const auto                  numNodesPerRank = assignment.numNodesPerRankConst();
    if (!std::equal(domainBoundaries.begin(), domainBoundaries.end(), assignment.data()))
    {
        throw std::logic_error("The GROMACS fixture assignment does not match the equal SFC segments");
    }
    for (int rank = 0; rank < numRanks; ++rank)
    {
        if (numNodesPerRank[rank] != leavesPerRank || offsets[rank + 1] - offsets[rank] != leavesPerRank)
        {
            throw std::logic_error("The GROMACS fixture assignment has an unexpected leaf count");
        }
    }
    return assignment;
}
} // namespace global_sweep
