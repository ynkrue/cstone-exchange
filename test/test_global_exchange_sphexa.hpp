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
// Gaussian keys with a fixed seed, so every rank builds the same tree.
inline cstone::SfcAssignment<std::uint64_t> makeIrregularTree(int numRanks, std::size_t numKeys, unsigned bucketSize,
                                                              std::vector<std::uint64_t>& globalLeaves)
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

    std::vector<std::uint64_t> keys(numKeys);
    for (auto& key : keys)
    {
        const unsigned ix = coord(), iy = coord(), iz = coord();
        key               = cstone::iHilbert3D<std::uint64_t>(ix, iy, iz);
    }
    std::sort(keys.begin(), keys.end());
    auto [leaves, counts] = cstone::computeOctree<std::uint64_t>(keys, bucketSize);
    globalLeaves          = std::move(leaves);
    return cstone::makeSfcAssignment(numRanks, counts, globalLeaves.data());
}

// Compare the sweep with Allgatherv and a full upsweep for the mass centers and then the multipoles.
template<class Key>
int testGlobalExchangeSphexa(cstone::OctreeView<const Key> gOctree, const cstone::SfcAssignment<Key>& assignment,
                             int steps, MPI_Comm comm)
{
    using Center    = cstone::SourceCenterType<double>;
    using Multipole = ryoanji::CartesianQuadrupole<float>;
    using cstone::TreeNodeIndex;
    constexpr auto exec = cstone::execution::cpu;

    if (steps <= 0) { throw std::invalid_argument("The step count must be positive"); }

    int myRank, numRanks;
    MPI_Comm_rank(comm, &myRank);
    MPI_Comm_size(comm, &numRanks);
    const auto leafCount = assignment.numNodesPerRankConst()[myRank];
    const auto firstLeaf = assignment.treeOffsetsConst()[myRank];

    const cstone::Box<double> box(0, 1, cstone::BoundaryType::periodic);
    const float               invTheta = cstone::invThetaMinMac(1.1f);

    std::vector<cstone::Vec4<double>> macCenters;
    const auto checkNodes  = makeCheckNodes(gOctree, assignment, box, invTheta, myRank, macCenters);
    const auto ownedLeaves = gOctree.leafToInternalSpan().subspan(firstLeaf, leafCount);
    const int* counts      = assignment.numNodesPerRankConst().data();
    const int* displ       = assignment.treeOffsetsConst().data();

    std::vector<Center> leafCenters(leafCount), allgatherLeafCenters(gOctree.numLeafNodes);
    std::vector<Center> allgatherCenters(gOctree.numNodes), globCenters(gOctree.numNodes), sendCenters, recvCenters;
    std::vector<Multipole> leafMultipoles(leafCount), allgatherLeafMultipoles(gOctree.numLeafNodes);
    std::vector<Multipole> allgatherMultipoles(gOctree.numNodes), globMultipoles(gOctree.numNodes);
    std::vector<Multipole> sendMultipoles, recvMultipoles;

    auto upsweepCenters = [&](std::span<const TreeNodeIndex> nodes, Center* centers)
    {
        for (TreeNodeIndex node : nodes)
        {
            centers[node] = cstone::CombineSourceCenter<double>{}(node, gOctree.childOffsets[node], centers);
        }
    };
    auto upsweepMultipoles = [&](std::span<const TreeNodeIndex> nodes, Multipole* multipoles)
    {
        for (TreeNodeIndex node : nodes)
        {
            TreeNodeIndex child = gOctree.childOffsets[node];
            ryoanji::M2M(child, child + 8, globCenters[node], globCenters.data(), multipoles, multipoles[node]);
        }
    };

    // per step setup, Allgather, centers sweep, multipoles sweep and their sum
    std::vector<double> times(5 * steps);
    long long           errors = 0;

    for (int step = 0; step < steps; ++step)
    {
        for (TreeNodeIndex i = 0; i < leafCount; ++i)
        {
            const auto geo = macCenters[ownedLeaves[i]];
            leafCenters[i] = {geo[0], geo[1], geo[2], double(1 + (firstLeaf + i + step) % 5)};
            for (std::size_t k = 0; k < leafMultipoles[i].size(); ++k)
            {
                leafMultipoles[i][k] = float((firstLeaf + i + step + 1) * (k + 1));
            }
        }

        /// Allgather Reference Exchange
        MPI_Barrier(comm);
        double start = MPI_Wtime();
        cstone::mpiAllgathervGpuDirect(exec, leafCenters.data(), leafCount, allgatherLeafCenters.data(), counts,
                                       displ, comm);
        cstone::scatter(exec, gOctree.leafToInternalSpan(), allgatherLeafCenters.data(), allgatherCenters.data());
        cstone::upsweep(gOctree.levelRangeSpan(), gOctree.childOffsets, allgatherCenters.data(),
                        cstone::CombineSourceCenter<double>{});
        cstone::mpiAllgathervGpuDirect(exec, leafMultipoles.data(), leafCount, allgatherLeafMultipoles.data(), counts,
                                       displ, comm);
        cstone::scatter(exec, gOctree.leafToInternalSpan(), allgatherLeafMultipoles.data(), allgatherMultipoles.data());
        ryoanji::upsweepMultipoles(gOctree.levelRangeSpan(), gOctree.childOffsets, allgatherCenters.data(),
                                   allgatherMultipoles.data());
        times[5 * step + 1] = MPI_Wtime() - start;

        /// P2P Global Exchange
        MPI_Barrier(comm);
        start = MPI_Wtime();
        const auto lists = createSweepLists(exec, gOctree, assignment, std::span<const cstone::Vec4<double>>(macCenters),
                                            box, myRank);
        times[5 * step] = MPI_Wtime() - start;
        sendCenters.resize(lists.sendIdx.size());
        recvCenters.resize(lists.recvIdx.size());
        sendMultipoles.resize(lists.sendIdx.size());
        recvMultipoles.resize(lists.recvIdx.size());

        MPI_Barrier(comm);
        start = MPI_Wtime();
        cstone::scatter(exec, ownedLeaves, leafCenters.data(), globCenters.data());
        globalSweep(exec, lists, std::span(globCenters), std::span(sendCenters), std::span(recvCenters),
                    upsweepCenters, 0, comm);
        times[5 * step + 2] = MPI_Wtime() - start;

        MPI_Barrier(comm);
        start = MPI_Wtime();
        cstone::scatter(exec, ownedLeaves, leafMultipoles.data(), globMultipoles.data());
        globalSweep(exec, lists, std::span(globMultipoles), std::span(sendMultipoles), std::span(recvMultipoles),
                    upsweepMultipoles, 1, comm);
        times[5 * step + 3] = MPI_Wtime() - start;
        times[5 * step + 4] = times[5 * step + 2] + times[5 * step + 3];

        for (TreeNodeIndex i : checkNodes)
        {
            errors += globCenters[i] != allgatherCenters[i];
            errors += globMultipoles[i] != allgatherMultipoles[i];
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_LONG_LONG_INT, MPI_SUM, comm);
    std::vector<double> rankTimes(myRank == 0 ? numRanks * times.size() : 0);
    MPI_Gather(times.data(), times.size(), MPI_DOUBLE, rankTimes.data(), times.size(), MPI_DOUBLE, 0, comm);
    if (myRank == 0)
    {
        std::printf("sphexa: P %d, %d leaves, centers %zu B, multipoles %zu B\n", numRanks, gOctree.numLeafNodes,
                    sizeof(Center), sizeof(Multipole));
        std::printf("step | allgather |   setup |   sweep | centers | multipoles\n");
        for (int step = 0; step < steps; ++step)
        {
            const double setup      = medianMs(rankTimes, times.size(), 5 * step, numRanks);
            const double allgather  = medianMs(rankTimes, times.size(), 5 * step + 1, numRanks);
            const double centers    = medianMs(rankTimes, times.size(), 5 * step + 2, numRanks);
            const double multipoles = medianMs(rankTimes, times.size(), 5 * step + 3, numRanks);
            const double sweep      = medianMs(rankTimes, times.size(), 5 * step + 4, numRanks);
            std::printf("%4d | %9.3f | %7.3f | %7.3f | %7.3f | %10.3f\n", step + 1, allgather, setup, sweep,
                        centers, multipoles);
        }
        std::printf("p2p sweep: %s (%lld errors)\n", errors ? "FAIL" : "PASS", errors);
    }
    return errors != 0;
}
} // namespace global_sweep
