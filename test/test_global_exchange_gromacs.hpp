#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <vector>

#include "cstone/domain/domaindecomp.hpp"
#include "exchange_global.hpp"
#include "cstone/primitives/mpi_cuda.cuh"
#include "cstone/traversal/macs.hpp"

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

// Print the max and median over ranks of times[rank * stride + step] in ms.
inline void printMaxMedian(const std::vector<double>& times, int stride, int step, int numRanks)
{
    std::vector<double> samples(numRanks);
    for (int rank = 0; rank < numRanks; ++rank)
    {
        samples[rank] = times[rank * stride + step];
    }
    std::sort(samples.begin(), samples.end());
    const auto   middle = samples.size() / 2;
    const double median = (samples[(samples.size() - 1) / 2] + samples[middle]) / 2;
    std::printf("%.3f / %.3f", samples.back() * 1e3, median * 1e3);
}

// MAC centers for the sweep lists and the nodes that markMacs says rank myRank needs, to check the sweep.
template<class Key>
std::vector<cstone::TreeNodeIndex> makeCheckNodes(cstone::OctreeView<const Key> gOctree,
                                                  const cstone::SfcAssignment<Key>& assignment,
                                                  const cstone::Box<double>& box, float invTheta, int myRank,
                                                  std::vector<cstone::Vec4<double>>& macCenters)
{
    const auto leafCount = assignment.numNodesPerRankConst()[myRank];
    const auto firstLeaf = assignment.treeOffsetsConst()[myRank];

    macCenters.resize(gOctree.numNodes);
    for (cstone::TreeNodeIndex i = 0; i < gOctree.numNodes; ++i)
    {
        macCenters[i] = cstone::computeMinMacR2(gOctree.prefixes[i], invTheta, box);
    }
    std::vector<std::uint8_t> macs(gOctree.numNodes, 0);
    cstone::markMacs(gOctree.prefixes, gOctree.childOffsets, gOctree.parents, macCenters.data(), box,
                     gOctree.leaves + firstLeaf, leafCount, false, macs.data());

    const auto                         ownedLeaves = gOctree.leafToInternalSpan().subspan(firstLeaf, leafCount);
    std::vector<cstone::TreeNodeIndex> checkNodes(ownedLeaves.begin(), ownedLeaves.end());
    for (cstone::TreeNodeIndex i = 1; i < gOctree.numNodes; ++i)
    {
        auto [nodeStart, nodeEnd] = cstone::decodePlaceholderBit2K(gOctree.prefixes[i]);
        if (nodeStart < assignment[myRank + 1] && nodeEnd > assignment[myRank]) { continue; }
        if (macs[gOctree.parents[(i - 1) / 8]] && (!macs[i] || gOctree.childOffsets[i] == 0))
        {
            checkNodes.push_back(i);
        }
    }
    return checkNodes;
}

// Compare the sweep with Allgather and a full upsweep.
template<template<class...> class Vector, class Q, class Exec, class Key, class UpsweepFunction, class UpsweepNodes>
int testGlobalExchange(Exec exec, cstone::OctreeView<const Key> gOctree, cstone::OctreeView<const Key> gOctreeAcc,
                       const cstone::SfcAssignment<Key>& assignment, UpsweepFunction upsweepFunction,
                       UpsweepNodes upsweepNodes, int steps, MPI_Comm comm)
{
    if (steps <= 0) { throw std::invalid_argument("The step count must be positive"); }

    int myRank;
    MPI_Comm_rank(comm, &myRank);
    const auto leafCount = assignment.numNodesPerRankConst()[myRank];
    const auto firstLeaf = assignment.treeOffsetsConst()[myRank];

    const cstone::Box<double> box(0, 1, cstone::BoundaryType::periodic);
    const float               invTheta = cstone::invThetaMinMac(1.1f);

    std::vector<cstone::Vec4<double>> macCenters;
    const auto checkNodes = makeCheckNodes(gOctree, assignment, box, invTheta, myRank, macCenters);

    /// Global Exchange
    MPI_Barrier(comm);
    const double setupStart = MPI_Wtime();
    const auto   lists =
        createSweepLists(exec, gOctree, assignment, std::span<const cstone::Vec4<double>>(macCenters), box, myRank);
    double setupTime = MPI_Wtime() - setupStart;

    auto                ownedLeavesAcc = gOctreeAcc.leafToInternalSpan().subspan(firstLeaf, leafCount);
    std::vector<Q>      localLeaves(leafCount);
    Vector<Q>           gLeafQLoc(leafCount), allgatherLeafQ(gOctree.numLeafNodes), allgatherGlobQ(gOctree.numNodes);
    Vector<Q>           globQ(gOctree.numNodes), sendBuf(lists.sendIdx.size()), recvBuf(lists.recvIdx.size());
    std::vector<double> allgatherTime(steps), sweepTime(steps);
    long long           errors = 0;
    constexpr int       tag    = 0;

    for (int step = 0; step < steps; ++step)
    {
        for (std::size_t i = 0; i < localLeaves.size(); ++i)
        {
            for (std::size_t k = 0; k < localLeaves[i].size(); ++k)
            {
                localLeaves[i][k] = double((firstLeaf + i + step + 1) * (k + 1));
            }
        }
        gLeafQLoc = localLeaves;

        /// Allgather Reference Exchange
        MPI_Barrier(comm);
        const double allgatherStart = MPI_Wtime();
        mpiAllgatherGpuDirect(exec, gLeafQLoc.data(), allgatherLeafQ.data(), leafCount, comm);
        cstone::scatter(exec, gOctreeAcc.leafToInternalSpan(), allgatherLeafQ.data(), allgatherGlobQ.data());
        upsweepFunction(gOctreeAcc.levelRangeSpan(), gOctreeAcc.childOffsets, allgatherGlobQ.data());
        if constexpr (cstone::execution::HaveGpu<Exec>{}) { cstone::syncGpu(exec); }
        allgatherTime[step] = MPI_Wtime() - allgatherStart;

        /// P2P Global Exchange
        MPI_Barrier(comm);
        const double sweepStart = MPI_Wtime();
        cstone::scatter(exec, ownedLeavesAcc, gLeafQLoc.data(), globQ.data());
        globalSweep(exec, lists, std::span<Q>(globQ.data(), globQ.size()), {sendBuf.data(), sendBuf.size()},
                    {recvBuf.data(), recvBuf.size()}, upsweepNodes, tag, comm);
        sweepTime[step] = MPI_Wtime() - sweepStart;

        const auto& allgatherHostQ = cstone::toHost(allgatherGlobQ);
        const auto& sweepHostQ     = cstone::toHost(globQ);
        for (cstone::TreeNodeIndex i : checkNodes)
        {
            errors += sweepHostQ[i] != allgatherHostQ[i];
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_LONG_LONG_INT, MPI_SUM, comm);
    int numRanks;
    MPI_Comm_size(comm, &numRanks);
    const std::size_t   sampleCount = myRank == 0 ? numRanks : 0;
    std::vector<double> rankSetupTimes(sampleCount);
    std::vector<double> rankAllgatherTimes(sampleCount * steps), rankSweepTimes(sampleCount * steps);
    MPI_Gather(&setupTime, 1, MPI_DOUBLE, rankSetupTimes.data(), 1, MPI_DOUBLE, 0, comm);
    MPI_Gather(allgatherTime.data(), steps, MPI_DOUBLE, rankAllgatherTimes.data(), steps, MPI_DOUBLE, 0, comm);
    MPI_Gather(sweepTime.data(), steps, MPI_DOUBLE, rankSweepTimes.data(), steps, MPI_DOUBLE, 0, comm);
    if (myRank == 0)
    {
        std::printf("tree: P %d, %d leaves, Q %zu B | sweep setup max / median [ms]: ", numRanks, gOctree.numLeafNodes,
                    sizeof(Q));
        printMaxMedian(rankSetupTimes, 1, 0, numRanks);
        std::printf("\nstep | Allgather + upsweep max / median [ms] | sweep max / median [ms]\n");
        for (int step = 0; step < steps; ++step)
        {
            std::printf("%4d | ", step + 1);
            printMaxMedian(rankAllgatherTimes, steps, step, numRanks);
            std::printf(" | ");
            printMaxMedian(rankSweepTimes, steps, step, numRanks);
            std::printf("\n");
        }
        std::printf("p2p sweep: %s (%lld errors)\n", errors ? "FAIL" : "PASS", errors);
    }
    return errors != 0;
}
} // namespace global_sweep
