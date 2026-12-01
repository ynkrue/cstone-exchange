#pragma once

#include "exchange_global.hpp"

namespace global_sweep
{
// Compare Allgather[v] plus full upsweep with the prepared sweep at the requested nodes.
template<class Exec, class Key, class Q, class Upsweep, class UpsweepNodes>
int testGlobalExchange(Exec exec, cstone::OctreeView<const Key> tree,
                       const cstone::SfcAssignment<Key>& assignment, const SweepLists<Exec>& lists,
                       std::span<const Q> localLeafValues, std::span<const cstone::TreeNodeIndex> requestedNodes,
                       Upsweep&& upsweep, UpsweepNodes&& upsweepNodes, int steps, MPI_Comm comm);
} // namespace global_sweep
