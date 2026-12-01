#pragma once

#include <mpi.h>
#include <span>

#include "cstone/domain/domaindecomp.hpp"
#include "cstone/sfc/box.hpp"
#include "cstone/tree/octree.hpp"

namespace global_sweep
{
template<class Exec>
struct SweepLists;

template<class Exec, class Key, class Real>
SweepLists<Exec> createSweepLists(Exec exec, cstone::OctreeView<const Key> hostTree,
                                  const cstone::SfcAssignment<Key>& assignment,
                                  const cstone::Box<Real>& box, float invTheta, Real tolerance, int rank);

template<class Exec, class Q, class UpsweepNodes>
void globalSweep(Exec exec, const SweepLists<Exec>& lists, std::span<Q> globalValues,
                 std::span<Q> sendBuffer, std::span<Q> receiveBuffer,
                 UpsweepNodes&& upsweepNodes, int tag, MPI_Comm comm);
} // namespace global_sweep
