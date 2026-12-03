#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cstone/domain/domaindecomp.hpp"
#include "cstone/tree/csarray.hpp"
#include "cstone/sfc/hilbert.hpp"
#include "cstone/focus/source_center.hpp"
#include "ryoanji/nbody/cartesian_qpole.hpp"
#include "ryoanji/nbody/upsweep_cpu.hpp"

#include "test_global_exchange_gromacs.hpp"

namespace global_sweep
{
// Same global tree bucket as SPH-EXA, about 100 leaves per rank.
inline unsigned sphexaBucketSize(std::size_t keysPerRank)
{ return unsigned(std::max<std::size_t>(64, keysPerRank / 100)); }

// Gaussian keys with a fixed seed, so every rank builds the same tree.
inline cstone::SfcAssignment<std::uint64_t>
makeIrregularTree(int numRanks, std::size_t keysPerRank, unsigned bucketSize, std::vector<std::uint64_t>& globalLeaves)
{
    std::mt19937                     gen(42);
    constexpr double                 maxCoord = (1u << cstone::maxTreeLevel<std::uint64_t>{}) - 1;
    std::normal_distribution<double> gauss(maxCoord / 2, maxCoord / 5);
    const auto                       coord = [&]
    {
        double x;
        while ((x = gauss(gen)) < 0 || x > maxCoord) {}
        return unsigned(x);
    };

    std::vector<std::uint64_t> keys(keysPerRank * numRanks);
    for (auto& key : keys)
    {
        const unsigned ix = coord(), iy = coord(), iz = coord();
        key = cstone::iHilbert3D<std::uint64_t>(ix, iy, iz);
    }
    std::sort(keys.begin(), keys.end());
    auto [leaves, counts] = cstone::computeOctree<std::uint64_t>(keys, bucketSize);
    globalLeaves          = std::move(leaves);
    return cstone::makeSfcAssignment(numRanks, counts, globalLeaves.data());
}

// Compare the sweep with Allgatherv and a full upsweep for the mass centers and then the multipoles.
template<template<class...> class Vector, class Exec, class Key, class UpsweepCenters, class UpsweepMultipoles,
         class UpsweepCenterNodes, class UpsweepMultipoleNodes>
int testGlobalExchangeSphexa(Exec exec, cstone::OctreeView<const Key> gOctree, cstone::OctreeView<const Key> gOctreeAcc,
                             const cstone::SfcAssignment<Key>& assignment, unsigned bucketSize,
                             UpsweepCenters upsweepCenters, UpsweepMultipoles upsweepMultipoles,
                             UpsweepCenterNodes upsweepCenterNodes, UpsweepMultipoleNodes upsweepMultipoleNodes,
                             int steps, MPI_Comm comm)
{
    using Center    = cstone::SourceCenterType<double>;
    using Multipole = ryoanji::CartesianQuadrupole<float>;
    using cstone::TreeNodeIndex;

    if (steps <= 0) { throw std::invalid_argument("The step count must be positive"); }

    int myRank, numRanks;
    MPI_Comm_rank(comm, &myRank);
    MPI_Comm_size(comm, &numRanks);
    const auto leafCount = assignment.numNodesPerRankConst()[myRank];
    const auto firstLeaf = assignment.treeOffsetsConst()[myRank];

    // The geometric MAC covers the vector MAC of SPH-EXA (invThetaMinToVec).
    constexpr float           theta = 0.5f;
    const cstone::Box<double> box(0, 1, cstone::BoundaryType::periodic);

    std::vector<cstone::Vec4<double>> macCenters(gOctree.numNodes);
    for (TreeNodeIndex i = 0; i < gOctree.numNodes; ++i)
    {
        macCenters[i] = cstone::computeMinMacR2(gOctree.prefixes[i], cstone::invThetaMinToVec(theta), box);
    }
    const auto checkNodes     = makeCheckNodes(gOctree, assignment, box, myRank, macCenters);
    const auto ownedLeaves    = gOctree.leafToInternalSpan().subspan(firstLeaf, leafCount);
    const auto ownedLeavesAcc = gOctreeAcc.leafToInternalSpan().subspan(firstLeaf, leafCount);
    const int* counts         = assignment.numNodesPerRankConst().data();
    const int* displ          = assignment.treeOffsetsConst().data();

    std::vector<Center>    leafCenters(leafCount);
    std::vector<Multipole> leafMultipoles(leafCount);
    Vector<Center>         gLeafCenters(leafCount), allgatherLeafCenters(gOctree.numLeafNodes);
    Vector<Center>         allgatherCenters(gOctree.numNodes), globCenters(gOctree.numNodes), sendCenters, recvCenters;
    Vector<Multipole>      gLeafMultipoles(leafCount), allgatherLeafMultipoles(gOctree.numLeafNodes);
    Vector<Multipole>      allgatherMultipoles(gOctree.numNodes), globMultipoles(gOctree.numNodes);
    Vector<Multipole>      sendMultipoles, recvMultipoles;

    // per step setup, Allgather, centers sweep, multipoles sweep and their sum
    std::vector<double> times(5 * steps);
    long long           errors = 0;

    for (int step = 0; step < steps; ++step)
    {
        for (TreeNodeIndex i = 0; i < leafCount; ++i)
        {
            const auto center = macCenters[ownedLeaves[i]];
            leafCenters[i]    = {center[0], center[1], center[2], double(1 + (firstLeaf + i + step) % 5)};
            for (std::size_t k = 0; k < leafMultipoles[i].size(); ++k)
            {
                leafMultipoles[i][k] = float((firstLeaf + i + step + 1) * (k + 1));
            }
        }

        gLeafCenters    = leafCenters;
        gLeafMultipoles = leafMultipoles;

        /// Allgather Reference Exchange
        MPI_Barrier(comm);
        double start = MPI_Wtime();
        cstone::mpiAllgathervGpuDirect(exec, gLeafCenters.data(), leafCount, allgatherLeafCenters.data(), counts, displ,
                                       comm);
        cstone::scatter(exec, gOctreeAcc.leafToInternalSpan(), allgatherLeafCenters.data(), allgatherCenters.data());
        upsweepCenters(gOctreeAcc.levelRangeSpan(), gOctreeAcc.childOffsets, allgatherCenters.data());
        cstone::mpiAllgathervGpuDirect(exec, gLeafMultipoles.data(), leafCount, allgatherLeafMultipoles.data(), counts,
                                       displ, comm);
        cstone::scatter(exec, gOctreeAcc.leafToInternalSpan(), allgatherLeafMultipoles.data(),
                        allgatherMultipoles.data());
        upsweepMultipoles(gOctreeAcc.levelRangeSpan(), gOctreeAcc.childOffsets, allgatherCenters.data(),
                          allgatherMultipoles.data());
        if constexpr (cstone::execution::HaveGpu<Exec>{}) { cstone::syncGpu(exec); }
        times[5 * step + 1] = MPI_Wtime() - start;

        /// P2P Global Exchange
        MPI_Barrier(comm);
        start = MPI_Wtime();
        const auto lists =
            createSweepLists(exec, gOctree, assignment, std::span<const cstone::Vec4<double>>(macCenters), box, myRank);
        times[5 * step] = MPI_Wtime() - start;
        sendCenters.resize(lists.sendIdx.size());
        recvCenters.resize(lists.recvIdx.size());
        sendMultipoles.resize(lists.sendIdx.size());
        recvMultipoles.resize(lists.recvIdx.size());

        MPI_Barrier(comm);
        start = MPI_Wtime();
        cstone::scatter(exec, ownedLeavesAcc, gLeafCenters.data(), globCenters.data());
        globalSweep(exec, lists, std::span<Center>(globCenters.data(), globCenters.size()),
                    {sendCenters.data(), sendCenters.size()}, {recvCenters.data(), recvCenters.size()},
                    upsweepCenterNodes, 0, comm);
        times[5 * step + 2] = MPI_Wtime() - start;

        MPI_Barrier(comm);
        start = MPI_Wtime();
        cstone::scatter(exec, ownedLeavesAcc, gLeafMultipoles.data(), globMultipoles.data());
        globalSweep(
            exec, lists, std::span<Multipole>(globMultipoles.data(), globMultipoles.size()),
            {sendMultipoles.data(), sendMultipoles.size()}, {recvMultipoles.data(), recvMultipoles.size()},
            [&](std::span<const TreeNodeIndex> nodes, Multipole* multipoles)
            { upsweepMultipoleNodes(nodes, globCenters.data(), multipoles); }, 1, comm);
        times[5 * step + 3] = MPI_Wtime() - start;
        times[5 * step + 4] = times[5 * step + 2] + times[5 * step + 3];

        const auto& allgatherHostCenters    = cstone::toHost(allgatherCenters);
        const auto& allgatherHostMultipoles = cstone::toHost(allgatherMultipoles);
        const auto& sweepHostCenters        = cstone::toHost(globCenters);
        const auto& sweepHostMultipoles     = cstone::toHost(globMultipoles);
        for (TreeNodeIndex i : checkNodes)
        {
            errors += sweepHostCenters[i] != allgatherHostCenters[i];
            errors += sweepHostMultipoles[i] != allgatherHostMultipoles[i];
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_LONG_LONG_INT, MPI_SUM, comm);
    std::vector<double> rankTimes(myRank == 0 ? numRanks * times.size() : 0);
    MPI_Gather(times.data(), times.size(), MPI_DOUBLE, rankTimes.data(), times.size(), MPI_DOUBLE, 0, comm);
    if (myRank == 0)
    {
        std::printf("sphexa: P %d, %d leaves (%d per rank), bucket %u, theta %.2f, centers %zu B, multipoles %zu B\n",
                    numRanks, gOctree.numLeafNodes, gOctree.numLeafNodes / numRanks, bucketSize, theta, sizeof(Center),
                    sizeof(Multipole));
        std::printf("step | allgather |   setup |   sweep | centers | multipoles\n");
        for (int step = 0; step < steps; ++step)
        {
            const double setup      = medianMs(rankTimes, times.size(), 5 * step, numRanks);
            const double allgather  = medianMs(rankTimes, times.size(), 5 * step + 1, numRanks);
            const double centers    = medianMs(rankTimes, times.size(), 5 * step + 2, numRanks);
            const double multipoles = medianMs(rankTimes, times.size(), 5 * step + 3, numRanks);
            const double sweep      = medianMs(rankTimes, times.size(), 5 * step + 4, numRanks);
            std::printf("%4d | %9.3f | %7.3f | %7.3f | %7.3f | %10.3f\n", step + 1, allgather, setup, sweep, centers,
                        multipoles);
        }
        std::printf("p2p sweep: %s (%lld errors)\n", errors ? "FAIL" : "PASS", errors);
    }
    return errors != 0;
}
} // namespace global_sweep
