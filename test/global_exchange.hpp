#pragma once

#include "exchange_global.hpp"

namespace global_sweep
{
// Compare Allgather[v] plus full upsweep with the sweep on the fixture.
template<class Q, class Exec, class Key, class Upsweep, class UpsweepNodes>
int testGlobalExchange(Exec exec, cstone::OctreeView<const Key> hostTree, std::span<const Key> leaves,
                       const cstone::SfcAssignment<Key>& assignment, Upsweep upsweep, UpsweepNodes upsweepNodes,
                       int steps, MPI_Comm comm);
} // namespace global_sweep
