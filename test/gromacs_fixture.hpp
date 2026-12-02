#pragma once

#include <bit>
#include <stdexcept>
#include <vector>

#include "cstone/domain/domaindecomp.hpp"

namespace global_sweep
{
inline cstone::SfcAssignment<unsigned> makeEqualSegmentTree(int numRanks, std::vector<unsigned>& globalLeaves)
{
    constexpr unsigned endKey = cstone::nodeRange<unsigned>(0);
    if (!std::has_single_bit(unsigned(numRanks)))
    {
        throw std::invalid_argument("The GROMACS like tree requires a power-of-two rank count");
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
    return cstone::makeSfcAssignment(numRanks, std::vector<unsigned>(cstone::nNodes(globalLeaves), 1),
                                                globalLeaves.data());
}
} // namespace global_sweep
