#pragma once

#include <vector>
#include "cstone/domain/domaindecomp.hpp"

namespace global_sweep
{
cstone::SfcAssignment<unsigned> makeEqualSegmentTree(int numRanks, std::vector<unsigned>& globalLeaves);
} // namespace global_sweep
