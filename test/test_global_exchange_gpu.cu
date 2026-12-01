/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief GPU driver of the global sweep test
 */

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <nvshmem.h>
#include <nvshmemx.h>
#include "cstone/cuda/cuda_utils.cuh"
#include "cstone/cuda/stream_holder.cuh"
#include "global_exchange.hpp"
#include "global_sweep_gpu.cuh"

namespace
{
constexpr int numComponents = Q{}.size();
constexpr int numThreads    = 128;

//! @brief block b sets node first + b from its children, each thread sums every blockDim.x-th component
__global__ void sumParents(TreeNodeIndex first, const TreeNodeIndex* children, Q* q)
{
    TreeNodeIndex p = first + blockIdx.x;
    if (children[p] == 0) { return; }
    for (int c = threadIdx.x; c < numComponents; c += blockDim.x)
    {
        double sum = 0;
        for (int k = 0; k < 8; ++k)
        {
            sum += q[children[p] + k][c];
        }
        q[p][c] = sum;
    }
}

/*! @brief sync with the node peers if count is not 0, then set the internal nodes of the list in order
 *
 * Each thread reads and writes only its own components, so the nodes need no sync among each other.
 */
__global__ void sumParentsList(const TreeNodeIndex* nodes, int numNodes, const TreeNodeIndex* children, Q* q,
                               uint64_t* signal, const int* pes, int numPeers, uint64_t count)
{
    if (count != 0) { global_sweep::syncPeers(signal, pes, numPeers, count); }
    for (int n = 0; n < numNodes; ++n)
    {
        TreeNodeIndex p = nodes[n];
        for (int c = threadIdx.x; c < numComponents; c += blockDim.x)
        {
            double sum = 0;
            for (int k = 0; k < 8; ++k)
            {
                sum += q[children[p] + k][c];
            }
            q[p][c] = sum;
        }
    }
}
} // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, numRanks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);
    gpuAwareMpiEnabled = true;

    // PE numbers are the world ranks
    nvshmemx_init_attr_t attr  = NVSHMEMX_INIT_ATTR_INITIALIZER;
    MPI_Comm             world = MPI_COMM_WORLD;
    nvshmemx_set_attr_mpi_comm_args(&world, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);

    // sorted, so a rank has the same position in its node on every node
    std::vector<int> nodePeers(nvshmem_team_n_pes(NVSHMEMX_TEAM_NODE));
    for (std::size_t i = 0; i < nodePeers.size(); ++i)
    {
        nodePeers[i] = nvshmem_team_translate_pe(NVSHMEMX_TEAM_NODE, int(i), NVSHMEM_TEAM_WORLD);
    }
    std::sort(nodePeers.begin(), nodePeers.end());
    // one signal slot per PE, so the symmetric allocation has the same size on every PE
    auto* signal = static_cast<uint64_t*>(nvshmem_calloc(numRanks, sizeof(uint64_t)));
    Q*    globQ  = nullptr;

    int status;
    {
        StreamHolder stream;
        auto         exec            = stream.exec();
        auto         upsweepFunction = [&](std::span<const TreeNodeIndex> ranges, const TreeNodeIndex* children, Q* q)
        {
            for (int l = int(ranges.size()) - 2; l >= 0; --l)
            {
                int n = ranges[l + 1] - ranges[l];
                if (n > 0)
                {
                    sumParents<<<n, numThreads, 0, exec>>>(ranges[l], children, q);
                    checkGpuErrors(cudaGetLastError());
                }
            }
        };
        NodePeers<Q> node{{}, nodePeers, {}, signal};
        // with sync the parent kernel first syncs with the node peers, also when the list is empty
        auto upsweepNodes = [&](std::span<const TreeNodeIndex> nodes, const TreeNodeIndex* children, Q* q,
                                bool sync = false)
        {
            uint64_t count = sync && node.pes.size() > 1 ? ++node.numSyncs : 0;
            if (nodes.empty() && count == 0) { return; }
            sumParentsList<<<1, numThreads, 0, exec>>>(nodes.data(), int(nodes.size()), children, q, node.signal,
                                                       node.pes.data(), int(node.pes.size()), count);
            checkGpuErrors(cudaGetLastError());
        };
        auto initNodePeers = [&](std::size_t numNodes, const std::vector<int>& getPeerIdx)
        {
            node.getPeerIdx = getPeerIdx;
            globQ = static_cast<Q*>(nvshmem_calloc(numNodes, sizeof(Q)));
            std::vector<Q*> peerQ;
            for (int pe : nodePeers)
            {
                peerQ.push_back(static_cast<Q*>(nvshmem_ptr(globQ, pe)));
                if (!peerQ.back()) { throw std::runtime_error("node peer not reachable by direct loads and stores"); }
            }
            node.peerQ = peerQ;
            return globQ;
        };
        int steps = argc > 1 ? std::atoi(argv[1]) : 10;
        status    = testGlobalExchange<DeviceVector>(exec, upsweepFunction, upsweepNodes, rank, numRanks, steps,
                                                     nodePeers, &node, initNodePeers);
    }
    nvshmem_free(globQ);
    nvshmem_free(signal);
    nvshmem_finalize();
    MPI_Finalize();
    return status;
}
