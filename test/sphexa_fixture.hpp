#pragma once

#include <cstdint>
#include <vector>
#include "cstone/domain/domaindecomp.hpp"

namespace global_sweep
{
cstone::SfcAssignment<unsigned> makeIrregularTree(int numRanks, std::vector<unsigned>& globalLeaves);
} // namespace global_sweep
