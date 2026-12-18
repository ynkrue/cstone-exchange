/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief Region exchange of the global sweep with NVSHMEM stores and flagged 8-byte units, no MPI and no host sync
 *
 * @author Yannik Rüfenacht <yannik.rue@gmail.com>
 */

#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <span>
#include <vector>
#include <mpi.h>
#include <nvshmem.h>

#include "cstone/cuda/errorcheck.cuh"
#include "exchange_global.hpp"

namespace global_sweep
{

/*! @brief writes the values of the listed nodes as units of a data word and the epoch into a peer's buffer
 *
 * The buffer holds numNodes * wordsPerNode units. An aligned 8-byte store is a single access, so the receiver
 * sees a data word together with its epoch or sees the old unit.
 */
template<class Q>
__global__ void sendUnitsKernel(const TreeNodeIndex* nodes, TreeNodeIndex numSend, const Q* globQ,
                                unsigned long long* units, unsigned epoch, int peer)
{
    static_assert(sizeof(Q) % sizeof(unsigned) == 0);
    constexpr int wordsPerNode = sizeof(Q) / sizeof(unsigned);

    const unsigned*     src = reinterpret_cast<const unsigned*>(globQ);
    unsigned long long* dst = reinterpret_cast<unsigned long long*>(nvshmem_ptr(units, peer));
    assert(dst);
    long stride = long(gridDim.x) * blockDim.x;
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < long(numSend) * wordsPerNode; i += stride)
    {
        long node = nodes[i / wordsPerNode];
        long word = node * wordsPerNode + i % wordsPerNode;
        *reinterpret_cast<volatile unsigned long long*>(dst + word) =
            (static_cast<unsigned long long>(epoch) << 32) | src[word];
    }
}

//! @brief waits for the units of the listed nodes to carry the epoch and copies their data words into globQ
template<class Q>
__global__ void receiveUnitsKernel(const TreeNodeIndex* nodes, TreeNodeIndex numRecv, Q* globQ,
                                   const unsigned long long* units, unsigned epoch)
{
    constexpr int wordsPerNode = sizeof(Q) / sizeof(unsigned);

    unsigned* dst    = reinterpret_cast<unsigned*>(globQ);
    long      stride = long(gridDim.x) * blockDim.x;
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < long(numRecv) * wordsPerNode; i += stride)
    {
        long               node = nodes[i / wordsPerNode];
        long               word = node * wordsPerNode + i % wordsPerNode;
        unsigned long long unit;
        do
        {
            unit = *reinterpret_cast<const volatile unsigned long long*>(units + word);
        } while (unsigned(unit >> 32) != epoch);
        dst[word] = unsigned(unit);
    }
}

/*! @brief region exchange for globalSweep, the ranks of a region share a node
 *
 * Owns the symmetric unit buffers, one per flagged round. globQ is the span passed to the call. Construction
 * and destruction are collective. A rank stores the nodes its peers requested into the unit buffer of each peer, with
 * the epoch of the round in the upper half of every unit. The receiver kernel waits for the epoch of its requested
 * nodes, writes them into globQ and the compute follows on the stream. There is no fence and no signal. Units of one
 * round are indexed by the global node, which one sender writes per receiver. Rounds use different buffers. The next
 * sweep reuses a buffer, which needs a barrier between sweeps as the other buffers do. NVSHMEM is initialized on the
 * ranks of one node, so that the PE numbers are the ranks of the node. The region is on the node and its ranks are
 * consecutive in comm.
 */
template<class Q>
class RegionExchangeGpu
{
    static constexpr int wordsPerNode = sizeof(Q) / sizeof(unsigned);

public:
    RegionExchangeGpu(TreeNodeIndex numNodes, MPI_Comm comm)
        : numNodes_(numNodes)
    {
        int rank, numRanks;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &numRanks);
        regionFirst_ = rank - nvshmem_my_pe();
        // every flagged round at least halves the group, so there are at most log2(numRanks) of them
        int numFlagged = std::bit_width(unsigned(numRanks));
        units_         = static_cast<unsigned long long*>(
            nvshmem_calloc(std::size_t(numFlagged) * numNodes * wordsPerNode, sizeof(unsigned long long)));
        epochs_.assign(numFlagged, 0);
    }

    ~RegionExchangeGpu() { nvshmem_free(units_); }

    RegionExchangeGpu(const RegionExchangeGpu&)            = delete;
    RegionExchangeGpu& operator=(const RegionExchangeGpu&) = delete;

    /*! @brief sends the requested nodes of the round to the region, receives the own ones and computes the round */
    template<class Exec, class UpsweepNodes>
    void operator()(Exec exec, const SweepLists<Exec>& lists, int round, std::span<Q> globQ,
                    std::span<const TreeNodeIndex> roundCompute, UpsweepNodes&& upsweepNodes)
    {
        // the number of flagged rounds before this one is the same on all ranks, the round index is not
        int k = round - int(std::count(lists.regionFlags.begin(), lists.regionFlags.begin() + round, 0));
        assert(k < int(epochs_.size()));
        unsigned            epoch = ++epochs_[k];
        unsigned long long* units = units_ + std::size_t(k) * numNodes_ * wordsPerNode;

        constexpr int numThreads = 256;
        for (TreeNodeIndex m = lists.sendRoundOffsets[round]; m < lists.sendRoundOffsets[round + 1]; ++m)
        {
            TreeNodeIndex numSend = lists.sendOffsets[m + 1] - lists.sendOffsets[m];
            int           blocks  = (numSend * wordsPerNode + numThreads - 1) / numThreads;
            sendUnitsKernel<<<blocks, numThreads, 0, exec>>>(rawPtr(lists.sendIdx) + lists.sendOffsets[m], numSend,
                                                             globQ.data(), units, epoch,
                                                             lists.sendPeers[m] - regionFirst_);
            checkGpuErrors(cudaGetLastError());
        }

        TreeNodeIndex first = lists.recvOffsets[lists.recvRoundOffsets[round]];
        TreeNodeIndex last  = lists.recvOffsets[lists.recvRoundOffsets[round + 1]];
        if (last > first)
        {
            int blocks = ((last - first) * wordsPerNode + numThreads - 1) / numThreads;
            receiveUnitsKernel<<<blocks, numThreads, 0, exec>>>(rawPtr(lists.recvIdx) + first, last - first,
                                                                globQ.data(), units, epoch);
            checkGpuErrors(cudaGetLastError());
        }
        upsweepNodes(roundCompute, globQ.data());
    }

private:
    TreeNodeIndex         numNodes_;
    int                   regionFirst_;
    unsigned long long*   units_;
    std::vector<unsigned> epochs_;
};

} // namespace global_sweep
