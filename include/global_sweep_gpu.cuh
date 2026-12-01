/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief GROMACS isolated global exchange, node peer kernels on GPUs
 *
 * @author Yannik Rüfenacht <yannik.rue@gmail.com>
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <nvshmem.h>
#include <nvshmemx.h>

#include "cstone/cuda/device_vector.h"
#include "cstone/cuda/errorcheck.cuh"
#include "cstone/execution.hpp"
#include "cstone/tree/definitions.h"

namespace global_sweep
{
using namespace cstone;

//! @brief node peers on GPUs, their globQ and the NVSHMEM signals for the node sync
template<class Q>
struct NodePeers
{
    DeviceVector<Q*>  peerQ;       // globQ of each node peer, in node peer order
    DeviceVector<int> pes;         // PE of each node peer
    uint64_t*         signal;      // symmetric, one slot per PE
    uint64_t          numSyncs = 0;
};

/*! @brief signal every node peer and wait for its signal of the same sync, the slots are indexed by PE
 *
 * Needs blockDim.x >= numPeers.
 */
__device__ inline void syncPeers(uint64_t* signal, const int* pes, int numPeers, uint64_t count)
{
    int m  = threadIdx.x;
    int me = nvshmem_my_pe();
    if (m < numPeers && pes[m] != me)
    {
        // nvshmem_fence would also fence the remote proxy, which aborts at P 128
        __threadfence_system();
        nvshmemx_signal_op(signal + me, count, NVSHMEM_SIGNAL_SET, pes[m]);
        nvshmem_signal_wait_until(signal + pes[m], NVSHMEM_CMP_GE, count);
    }
    __threadfence();
    __syncthreads();
}

//! @brief sync with the node peers
static __global__ void syncNodeKernel(uint64_t* signal, const int* pes, int numPeers, uint64_t count)
{
    syncPeers(signal, pes, numPeers, count);
}

//! @brief every block syncs with the node peers, since blocks may not run together, then copies one node
template<class Q>
__global__ void getNodePeersKernel(const int* peerIdx, const TreeNodeIndex* nodes, TreeNodeIndex numNodes,
                                   Q* const* peerQ, Q* globQ, uint64_t* signal, const int* pes, int numPeers,
                                   uint64_t count)
{
    syncPeers(signal, pes, numPeers, count);

    int k = blockIdx.x;
    if (k < numNodes && threadIdx.x < Q{}.size())
    {
        globQ[nodes[k]][threadIdx.x] = peerQ[peerIdx[k]][nodes[k]][threadIdx.x];
    }
}

//! @brief one block per node writes its values into the globQ of all node peers
template<class Q>
__global__ void putNodePeersKernel(const TreeNodeIndex* nodes, const Q* values, Q* const* peerQ, int numPeers)
{
    auto v = values[blockIdx.x][threadIdx.x];
    for (int m = 0; m < numPeers; ++m)
    {
        peerQ[m][nodes[blockIdx.x]][threadIdx.x] = v;
    }
}

//! @brief wait until all node peers have reached this point
template<class Q>
void syncNodePeers(execution::Gpu exec, NodePeers<Q>& node)
{
    int numPeers = int(node.pes.size());
    if (numPeers == 1) { return; }
    syncNodeKernel<<<1, numPeers, 0, exec>>>(node.signal, node.pes.data(), numPeers, ++node.numSyncs);
    checkGpuErrors(cudaGetLastError());
}

//! @brief sync with the node peers, then copy node nodes[k] from the globQ of node peer peerIdx[k]
template<class Q>
void getNodePeers(execution::Gpu exec, NodePeers<Q>& node, const TreeNodeIndex* nodes, const int* peerIdx,
                  TreeNodeIndex numNodes, Q* globQ)
{
    int numPeers = int(node.pes.size());
    if (numPeers == 1) { return; }
    getNodePeersKernel<<<std::max(numNodes, 1), std::max(int(Q{}.size()), numPeers), 0, exec>>>(
        peerIdx, nodes, numNodes, node.peerQ.data(), globQ, node.signal, node.pes.data(), numPeers, ++node.numSyncs);
    checkGpuErrors(cudaGetLastError());
}

//! @brief write the values of the nodes into the globQ of all node peers, this rank included
template<class Q>
void putNodePeers(execution::Gpu exec, const NodePeers<Q>& node, const TreeNodeIndex* nodes, std::size_t numNodes,
                  const Q* values)
{
    putNodePeersKernel<<<numNodes, Q{}.size(), 0, exec>>>(nodes, values, node.peerQ.data(), int(node.pes.size()));
    checkGpuErrors(cudaGetLastError());
}

} // namespace global_sweep
