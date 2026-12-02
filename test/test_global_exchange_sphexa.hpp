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

    const auto*         childOffsets = gOctree.childOffsets;
    std::vector<Center> localCenters(leafCount), allgatherLeafCenters(gOctree.numLeafNodes);
    std::vector<Center> allgatherCenters(gOctree.numNodes), globCenters(gOctree.numNodes);
    std::vector<Center> sendCenters, recvCenters;
    std::vector<Multipole> localMultipoles(leafCount), allgatherLeafMultipoles(gOctree.numLeafNodes);
    std::vector<Multipole> allgatherMultipoles(gOctree.numNodes), globMultipoles(gOctree.numNodes);
    std::vector<Multipole> sendMultipoles, recvMultipoles;

    auto upsweepCenters = [childOffsets](std::span<const TreeNodeIndex> nodes, Center* centers)
    {
        for (TreeNodeIndex node : nodes)
        {
            centers[node] = cstone::CombineSourceCenter<double>{}(node, childOffsets[node], centers);
        }
    };
    auto upsweepMultipoles = [childOffsets, centers = globCenters.data()](std::span<const TreeNodeIndex> nodes,
                                                                          Multipole*                     multipoles)
    {
        for (TreeNodeIndex node : nodes)
        {
            TreeNodeIndex firstChild = childOffsets[node];
            ryoanji::M2M(firstChild, firstChild + cstone::eightSiblings, centers[node], centers, multipoles,
                         multipoles[node]);
        }
    };

    const int* counts = assignment.numNodesPerRankConst().data();
    const int* displ  = assignment.treeOffsetsConst().data();
    const auto levelRange = gOctree.levelRangeSpan();

    const std::size_t   numSamples = std::size_t(steps);
    std::vector<double> centersAllgatherTime(numSamples), centersSweepTime(numSamples);
    std::vector<double> multipolesAllgatherTime(numSamples), multipolesSweepTime(numSamples);
    std::vector<double> setupTime(numSamples), allgatherTotal(numSamples), sweepTotal(numSamples);
    long long           errors = 0;

    for (int step = 0; step < steps; ++step)
    {
        // leaf centers inside the leaf box with positive mass, multipoles from leaf index and step
        for (TreeNodeIndex i = 0; i < leafCount; ++i)
        {
            const auto   leaf   = firstLeaf + i;
            const auto   geo    = macCenters[ownedLeaves[i]];
            const double edge   = std::sqrt(geo[3]) / invTheta;
            for (int k = 0; k < 3; ++k)
            {
                double offset = double((leaf * 7 + step * 3 + k * 5) % 9) / 9 - 0.5;
                localCenters[i][k] = geo[k] + 0.4 * edge * offset;
            }
            localCenters[i][3] = double(1 + (leaf + step) % 5);
            for (std::size_t k = 0; k < localMultipoles[i].size(); ++k)
            {
                localMultipoles[i][k] = float((leaf + step + 1) * (k + 1));
            }
        }

        /// Allgatherv reference, centers
        MPI_Barrier(comm);
        double start = MPI_Wtime();
        cstone::mpiAllgathervGpuDirect(exec, localCenters.data(), leafCount, allgatherLeafCenters.data(), counts,
                                       displ, comm);
        cstone::scatter(exec, gOctree.leafToInternalSpan(), allgatherLeafCenters.data(), allgatherCenters.data());
        cstone::upsweep(levelRange, gOctree.childOffsets, allgatherCenters.data(),
                        cstone::CombineSourceCenter<double>{});
        centersAllgatherTime[step] = MPI_Wtime() - start;

        /// Allgatherv reference, multipoles
        MPI_Barrier(comm);
        start = MPI_Wtime();
        cstone::mpiAllgathervGpuDirect(exec, localMultipoles.data(), leafCount, allgatherLeafMultipoles.data(), counts,
                                       displ, comm);
        cstone::scatter(exec, gOctree.leafToInternalSpan(), allgatherLeafMultipoles.data(), allgatherMultipoles.data());
        ryoanji::upsweepMultipoles(levelRange, gOctree.childOffsets, allgatherCenters.data(),
                                   allgatherMultipoles.data());
        multipolesAllgatherTime[step] = MPI_Wtime() - start;

        /// P2P Global Exchange, setup
        MPI_Barrier(comm);
        start = MPI_Wtime();
        const auto lists = createSweepLists(exec, gOctree, assignment, std::span<const cstone::Vec4<double>>(macCenters),
                                            box, myRank);
        setupTime[step]  = MPI_Wtime() - start;
        sendCenters.resize(lists.sendIdx.size());
        recvCenters.resize(lists.recvIdx.size());
        sendMultipoles.resize(lists.sendIdx.size());
        recvMultipoles.resize(lists.recvIdx.size());

        /// P2P Global Exchange, centers
        MPI_Barrier(comm);
        start = MPI_Wtime();
        cstone::scatter(exec, ownedLeaves, localCenters.data(), globCenters.data());
        globalSweep(exec, lists, std::span<Center>(globCenters), std::span<Center>(sendCenters),
                    std::span<Center>(recvCenters), upsweepCenters, 0, comm);
        centersSweepTime[step] = MPI_Wtime() - start;

        /// P2P Global Exchange, multipoles
        MPI_Barrier(comm);
        start = MPI_Wtime();
        cstone::scatter(exec, ownedLeaves, localMultipoles.data(), globMultipoles.data());
        globalSweep(exec, lists, std::span<Multipole>(globMultipoles), std::span<Multipole>(sendMultipoles),
                    std::span<Multipole>(recvMultipoles), upsweepMultipoles, 1, comm);
        multipolesSweepTime[step] = MPI_Wtime() - start;

        allgatherTotal[step] = centersAllgatherTime[step] + multipolesAllgatherTime[step];
        sweepTotal[step]     = setupTime[step] + centersSweepTime[step] + multipolesSweepTime[step];

        for (TreeNodeIndex i : checkNodes)
        {
            errors += globCenters[i] != allgatherCenters[i];
            errors += globMultipoles[i] != allgatherMultipoles[i];
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_LONG_LONG_INT, MPI_SUM, comm);
    const std::size_t   sampleCount = myRank == 0 ? numRanks : 0;
    // columns of the step table
    const std::vector<const std::vector<double>*> columns = {&setupTime,
                                                             &centersAllgatherTime,
                                                             &centersSweepTime,
                                                             &multipolesAllgatherTime,
                                                             &multipolesSweepTime,
                                                             &allgatherTotal,
                                                             &sweepTotal};
    std::vector<std::vector<double>> rankTimes(columns.size(), std::vector<double>(sampleCount * steps));
    for (std::size_t c = 0; c < columns.size(); ++c)
    {
        MPI_Gather(columns[c]->data(), steps, MPI_DOUBLE, rankTimes[c].data(), steps, MPI_DOUBLE, 0, comm);
    }
    if (myRank == 0)
    {
        std::printf("tree: P %d, %d leaves, centers %zu B, multipoles %zu B\n", numRanks, gOctree.numLeafNodes,
                    sizeof(Center), sizeof(Multipole));
        std::printf("step | setup | centers Allgather + upsweep | centers sweep | multipoles Allgather + upsweep | "
                    "multipoles sweep | Allgather total | p2p total, max / median [ms]\n");
        for (int step = 0; step < steps; ++step)
        {
            std::printf("%4d", step + 1);
            for (const auto& times : rankTimes)
            {
                std::printf(" | ");
                printMaxMedian(times, steps, step, numRanks);
            }
            std::printf("\n");
        }
        std::printf("p2p sweep: %s (%lld errors)\n", errors ? "FAIL" : "PASS", errors);
    }
    return errors != 0;
}
} // namespace global_sweep
