/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief Region exchange of the global sweep with NVSHMEM stores of flagged parts of globQ, no MPI and no host sync
 *
 * @author Yannik Rüfenacht <yannik.rue@gmail.com>
 */

#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>
#include <cooperative_groups.h>
#include <mpi.h>
#include <nvshmem.h>

#include "cstone/cuda/errorcheck.cuh"
#include "cstone/primitives/math.hpp"
#include "exchange_global.hpp"

namespace global_sweep
{

//! @brief upper bound of peers per region round (needed for static allocations)
constexpr int maxRegionPeers = 8;

//! @brief remote stores of one region round per peer, by value because the offsets are on the host
struct RegionStores
{
    int                  numPeers;
    const TreeNodeIndex* nodes[maxRegionPeers];
    TreeNodeIndex        numNodes[maxRegionPeers];
    uint64_t*            peerBuffer[maxRegionPeers];
};

/*! @brief one region round in a single cooperative launch
 *
 * A packedPart is 8 bytes, the flag of the round in the upper 32 bits and one 32-bit part of globQ in the lower 32
 * bits. The buffers are indexed like globQ viewed as parts.
 */
template<class Q, class Combine>
__global__ void regionRoundKernel(RegionStores stores, const TreeNodeIndex* waitNodes, TreeNodeIndex numWait,
                                  const TreeNodeIndex* computeNodes, TreeNodeIndex numCompute, Q* globQ,
                                  uint64_t* buffer, uint32_t flag, Combine combine)
{
    static_assert(sizeof(Q) % sizeof(uint32_t) == 0);
    constexpr int partsPerNode = sizeof(Q) / sizeof(uint32_t);

    uint32_t*   globParts = reinterpret_cast<uint32_t*>(globQ);
    std::size_t tid       = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride    = std::size_t(gridDim.x) * blockDim.x;

    // store the parts of the listed nodes, each packed with the flag, into the buffer of each peer
    for (int peer = 0; peer < stores.numPeers; ++peer)
    {
        for (std::size_t i = tid; i < std::size_t(stores.numNodes[peer]) * partsPerNode; i += stride)
        {
            std::size_t node       = stores.nodes[peer][i / partsPerNode];
            std::size_t part       = node * partsPerNode + i % partsPerNode;
            uint64_t    packedPart = uint64_t(flag) << 32 | globParts[part];
            // an aligned 8-byte store is a single access
            *reinterpret_cast<volatile uint64_t*>(stores.peerBuffer[peer] + part) = packedPart;
        }
    }

    // wait until for all requested nodes on the flag
    for (std::size_t i = tid; i < std::size_t(numWait) * partsPerNode; i += stride)
    {
        std::size_t node = waitNodes[i / partsPerNode];
        std::size_t part = node * partsPerNode + i % partsPerNode;
        uint64_t    packedPart;
        do
        {
            packedPart = *reinterpret_cast<const volatile uint64_t*>(buffer + part);
        } while (uint32_t(packedPart >> 32) != flag);
        globParts[part] = uint32_t(packedPart);
    }

    // compute the nodes
    cooperative_groups::this_grid().sync();
    for (std::size_t i = tid; i < std::size_t(numCompute) * Combine::numLanes; i += stride)
    {
        combine(computeNodes[i / Combine::numLanes], i % Combine::numLanes, globQ);
    }
}

/*! @brief exchanges and computes the region rounds of globalSweep with direct stores between the GPUs of a node
 *
 * The ranks of a region share a node and are consecutive in comm, and NVSHMEM runs on the ranks of that node.
 * Every region round has its own buffer in one symmetric scratch allocation. A rank writes the nodes its peers
 * requested straight into their buffers and marks each part with the flag of the round. One cooperative kernel per
 * round stores, waits and computes the round with combine(node, lane, globQ) for each of the Combine::numLanes lanes of
 * a node. Construction and destruction are collective. Consecutive sweeps need a barrier, as the MPI buffers do.
 */
template<class Q, class Combine>
class RegionExchangeGpu
{
    static constexpr int partsPerNode = sizeof(Q) / sizeof(uint32_t);
    static constexpr int numThreads   = 256;

public:
    RegionExchangeGpu(TreeNodeIndex numNodes, MPI_Comm comm, Combine combine)
        : numNodes_(numNodes)
        , combine_(combine)
    {
        // a grid sync needs all blocks of the launch resident at once
        int device, numSms, blocksPerSm;
        checkGpuErrors(cudaGetDevice(&device));
        checkGpuErrors(cudaDeviceGetAttribute(&numSms, cudaDevAttrMultiProcessorCount, device));
        checkGpuErrors(
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm,     <Q, Combine>, numThreads, 0));
        residentBlocks_ = numSms * blocksPerSm;

        int rank, numRanks;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &numRanks);
        // the comm rank of PE 0
        firstPeRank_ = rank - nvshmem_my_pe();
        // every region round at least halves the group, so there are at most log2(numRanks) of them
        int numRegionRounds = std::bit_width(uint32_t(numRanks));
        scratch_            = static_cast<uint64_t*>(
            nvshmem_calloc(std::size_t(numRegionRounds) * numNodes * partsPerNode, sizeof(uint64_t)));
        sweepCounts_.assign(numRegionRounds, 0);
    }

    ~RegionExchangeGpu() { nvshmem_free(scratch_); }

    RegionExchangeGpu(const RegionExchangeGpu&)            = delete;
    RegionExchangeGpu& operator=(const RegionExchangeGpu&) = delete;

    //! @brief stores the requested nodes of the round to the peers, waits for the own ones and computes the round
    template<class Exec>
    void operator()(Exec exec, const SweepLists<Exec>& lists, int round, std::span<Q> globQ,
                    std::span<const TreeNodeIndex> roundCompute)
    {
        // number of region rounds before current round is consistent across ranks
        int      regionRound = round - int(std::count(lists.regionFlags.begin(), lists.regionFlags.begin() + round, 0));
        uint32_t flag        = ++sweepCounts_[regionRound];
        uint64_t* buffer     = scratch_ + std::size_t(regionRound) * numNodes_ * partsPerNode;

        RegionStores  stores{};
        TreeNodeIndex firstPeer = lists.sendRoundOffsets[round];
        stores.numPeers         = lists.sendRoundOffsets[round + 1] - firstPeer;
        if (stores.numPeers > maxRegionPeers) { throw std::logic_error("too many peers in a region round"); }

        std::size_t maxThreads = 1; // threads needed by the largest of the store, wait and compute loops
        for (int peer = 0; peer < stores.numPeers; ++peer)
        {
            TreeNodeIndex listIndex = firstPeer + peer;
            int           peerPe    = lists.sendPeers[listIndex] - firstPeRank_;
            stores.nodes[peer]      = rawPtr(lists.sendIdx) + lists.sendOffsets[listIndex];
            stores.numNodes[peer]   = lists.sendOffsets[listIndex + 1] - lists.sendOffsets[listIndex];
            stores.peerBuffer[peer] = static_cast<uint64_t*>(nvshmem_ptr(buffer, peerPe));
            maxThreads              = std::max(maxThreads, std::size_t(stores.numNodes[peer]) * partsPerNode);
        }

        TreeNodeIndex        waitOffset = lists.recvOffsets[lists.recvRoundOffsets[round]];
        const TreeNodeIndex* waitNodes  = rawPtr(lists.recvIdx) + waitOffset;
        TreeNodeIndex        numWait    = lists.recvOffsets[lists.recvRoundOffsets[round + 1]] - waitOffset;
        TreeNodeIndex        numCompute = roundCompute.size();
        maxThreads =
            std::max({maxThreads, std::size_t(numWait) * partsPerNode, std::size_t(numCompute) * Combine::numLanes});

        // a cooperative launch keeps all blocks resident, which the grid sync needs
        cudaLaunchAttribute cooperative;
        cooperative.id               = cudaLaunchAttributeCooperative;
        cooperative.val.cooperative  = 1;
        unsigned           numBlocks = std::min<std::size_t>(residentBlocks_, iceil(maxThreads, numThreads));
        cudaLaunchConfig_t config{numBlocks, numThreads, 0, exec, &cooperative, 1};
        checkGpuErrors(cudaLaunchKernelEx(&config, regionRoundKernel<Q, Combine>, stores, waitNodes, numWait,
                                          roundCompute.data(), numCompute, globQ.data(), buffer, flag, combine_));
    }

private:
    TreeNodeIndex         numNodes_;
    Combine               combine_;
    int                   residentBlocks_;
    int                   firstPeRank_;
    uint64_t*             scratch_;
    std::vector<uint32_t> sweepCounts_;
};

} // namespace global_sweep
