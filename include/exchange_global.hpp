/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief GROMACS isolated global exchange
 *
 * @author Yannik Rüfenacht <yannik.rue@gmail.com>
 */

#pragma once

#include <algorithm>
#include <span>
#include <type_traits>
#include <vector>
#include <mpi.h>

#include "cstone/cuda/cuda_utils.hpp"
#include "cstone/domain/domaindecomp.hpp"
#include "cstone/primitives/mpi_wrappers.hpp"
#include "cstone/primitives/primitives_acc.hpp"
#include "cstone/sfc/common.hpp"
#include "cstone/tree/octree.hpp"

namespace global_sweep
{
using namespace cstone;

/*! @brief sweep lists, the node indices on exec's memory, counts and offsets on the host
 *
 * Round k has the send, recv and compute list. The send and recv offsets count messages,
 * the compute offsets count nodes.
 */
template<class Exec>
struct SweepLists
{
    template<class V>
    using AccVector = std::conditional_t<execution::HaveGpu<Exec>{}, DeviceVector<V>, std::vector<V>>;

    std::vector<int>           sendPeers, recvPeers;
    std::vector<TreeNodeIndex> sendDispl, recvDispl;
    std::vector<TreeNodeIndex> sendOffsets, recvOffsets, computeOffsets;
    AccVector<TreeNodeIndex>   sendIdx, recvIdx, computeIdx;
};

/*! @brief adds one compute-only round for all node levels in node span
 *
 * Nodes at each level are grouped and appended to the compute list with empty send/recv lists.
 */
template<class Exec, class KeyType>
void addRounds(OctreeView<const KeyType> tree, std::span<const TreeNodeIndex> nodes, SweepLists<Exec>& lists,
               std::vector<TreeNodeIndex>& computeIdx)
{
    auto        level = [&](std::size_t k) { return decodePrefixLength(tree.prefixes[nodes[k]]); };
    std::size_t k     = 0;
    do
    {
        for (std::size_t begin = k; k < nodes.size() && level(k) == level(begin); ++k)
        {
            computeIdx.push_back(nodes[k]);
        }
        lists.sendOffsets.push_back(lists.sendPeers.size());
        lists.recvOffsets.push_back(lists.recvPeers.size());
        lists.computeOffsets.push_back(computeIdx.size());
    } while (k < nodes.size());
}

/*! @brief Build a mixed-radix relay from the global nodes requested by this rank.
 *
 * Each round groups up to eight ranks, or a larger prime factor of the rank count.
 * Walk the rounds backwards. A previous group either owns the node or the node must
 * be computed here. Requests received from peers become sends in the sweep.
 */
template<class Exec, class KeyType>
SweepLists<Exec> createSweepLists(Exec, OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                                  std::span<const TreeNodeIndex> requested, MPI_Comm comm)
{
    int rank, numRanks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &numRanks);

    struct Round
    {
        int                                     stride, myPos;
        std::vector<std::vector<TreeNodeIndex>> send, recv;
        std::vector<TreeNodeIndex>              compute;
    };

    std::vector<Round>         rounds;
    std::vector<TreeNodeIndex> demand(requested.begin(), requested.end()), lowerDemand, children;
    for (int span = numRanks;;)
    {
        // largest divisor of span up to 8, else the smallest prime factor
        int groupSize = std::min(span, 8);
        while (span % groupSize != 0) { --groupSize; }
        if (span > 1 && groupSize == 1)
        {
            for (groupSize = 9; span % groupSize != 0;) { ++groupSize; }
        }
        int   stride    = span / groupSize;
        int   firstRank = rank - rank % span;
        int   myPos     = (rank - firstRank) / stride;
        auto& round     = rounds.emplace_back(Round{stride, myPos, {}, {}, {}});
        round.send.resize(groupSize);
        round.recv.resize(groupSize);

        // Cornerstone numbers nodes by level and SFC key. Visiting parents in index order
        // therefore appends their children in index order too. Merge the two sorted streams.
        std::sort(demand.begin(), demand.end());
        demand.erase(std::unique(demand.begin(), demand.end()), demand.end());
        lowerDemand.clear();
        children.clear();
        std::size_t i = 0, j = 0;
        while (i < demand.size() || j < children.size())
        {
            auto direct    = i < demand.size() ? demand[i] : tree.numNodes;
            auto generated = j < children.size() ? children[j] : tree.numNodes;
            auto node      = std::min(direct, generated);
            if (node == direct) { ++i; }
            if (node == generated) { ++j; }
            TreeNodeIndex child = tree.childOffsets[node];
            if (span > 1)
            {
                auto [start, end] = decodePlaceholderBit2K(tree.prefixes[node]);
                int peerPos       = 0;
                while (peerPos + 1 < groupSize && assignment[firstRank + (peerPos + 1) * stride] <= start)
                {
                    ++peerPos;
                }
                if (end <= assignment[firstRank + (peerPos + 1) * stride])
                {
                    if (peerPos == myPos) { lowerDemand.push_back(node); }
                    else
                    {
                        round.recv[peerPos].push_back(node);
                    }
                    continue;
                }
            }
            if (child)
            {
                round.compute.push_back(node);
                for (int c = 0; c < 8; ++c)
                {
                    children.push_back(child + c);
                }
            }
        }
        std::reverse(round.compute.begin(), round.compute.end());
        if (span == 1) { break; }

        // Post one request list per peer, including empty lists. Its order is the forward wire order.
        std::vector<MPI_Request> requests;
        for (int peerPos = 0; peerPos < groupSize; ++peerPos)
        {
            if (peerPos == myPos) { continue; }
            int peer = rank + (peerPos - myPos) * stride;
            mpiSendAsync(round.recv[peerPos].data(), round.recv[peerPos].size(), peer, 0, requests, comm);
        }
        for (int peerPos = 0; peerPos < groupSize; ++peerPos)
        {
            if (peerPos == myPos) { continue; }
            int        peer = rank + (peerPos - myPos) * stride;
            MPI_Status status;
            MPI_Probe(peer, 0, comm, &status);
            int count;
            mpiGetCount<TreeNodeIndex>(&status, &count);
            auto& send = round.send[peerPos];
            send.resize(count);
            mpiRecvSync(send.data(), count, peer, 0, MPI_STATUS_IGNORE, comm);
            lowerDemand.insert(lowerDemand.end(), send.begin(), send.end());
        }
        MPI_Waitall(int(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
        demand.swap(lowerDemand);
        span = stride;
    }

    SweepLists<Exec>           lists;
    std::vector<TreeNodeIndex> sendIdx, recvIdx, computeIdx;
    lists.sendOffsets = lists.recvOffsets = lists.computeOffsets = lists.sendDispl = lists.recvDispl = {0};
    for (auto it = rounds.rbegin(); it != rounds.rend(); ++it)
    {
        for (int peerPos = 0; peerPos < int(it->send.size()); ++peerPos)
        {
            int peer = rank + (peerPos - it->myPos) * it->stride;
            if (!it->send[peerPos].empty())
            {
                lists.sendPeers.push_back(peer);
                sendIdx.insert(sendIdx.end(), it->send[peerPos].begin(), it->send[peerPos].end());
                lists.sendDispl.push_back(sendIdx.size());
            }
            if (!it->recv[peerPos].empty())
            {
                lists.recvPeers.push_back(peer);
                recvIdx.insert(recvIdx.end(), it->recv[peerPos].begin(), it->recv[peerPos].end());
                lists.recvDispl.push_back(recvIdx.size());
            }
        }
        addRounds(tree, it->compute, lists, computeIdx);
    }
    lists.sendIdx    = std::move(sendIdx);
    lists.recvIdx    = std::move(recvIdx);
    lists.computeIdx = std::move(computeIdx);
    return lists;
}

/*! @brief exchange and compute the global nodes of this rank round by round
 *
 * Each round sends its messages, receives its messages and computes its nodes.
 * The local rounds only compute.
 *
 * @param[inout] globQ           values of all global nodes, own leaves already set
 * @param[in]    upsweepNodes    computes nodes based on their children
 */
template<class Exec, class Q, class UpsweepNodes>
void globalSweep(Exec exec, const SweepLists<Exec>& lists, std::span<Q> globQ, std::span<Q> sendBuf,
                 std::span<Q> recvBuf, UpsweepNodes&& upsweepNodes, int tag, MPI_Comm comm)
{
    std::span<const TreeNodeIndex> sendIdx(rawPtr(lists.sendIdx), lists.sendIdx.size());
    std::span<const TreeNodeIndex> recvIdx(rawPtr(lists.recvIdx), lists.recvIdx.size());
    std::span<const TreeNodeIndex> computeIdx(rawPtr(lists.computeIdx), lists.computeIdx.size());
    int                            numRounds = int(lists.sendOffsets.size()) - 1;

    // post all receives first
    std::vector<MPI_Request> recvRequests, sendRequests;
    for (std::size_t m = 0; m < lists.recvPeers.size(); ++m)
    {
        mpiRecvAsync(recvBuf.data() + lists.recvDispl[m], lists.recvDispl[m + 1] - lists.recvDispl[m],
                     lists.recvPeers[m], tag, recvRequests, comm);
    }

    for (int round = 0; round < numRounds; ++round)
    {
        // the messages of a round are contiguous
        TreeNodeIndex sendFirst = lists.sendOffsets[round], sendLast = lists.sendOffsets[round + 1];
        if (sendFirst != sendLast)
        {
            TreeNodeIndex first = lists.sendDispl[sendFirst];
            TreeNodeIndex count = lists.sendDispl[sendLast] - first;
            gather(exec, sendIdx.subspan(first, count), globQ.data(), sendBuf.data() + first);
            if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
            for (TreeNodeIndex m = sendFirst; m < sendLast; ++m)
            {
                mpiSendAsync(sendBuf.data() + lists.sendDispl[m], lists.sendDispl[m + 1] - lists.sendDispl[m],
                             lists.sendPeers[m], tag, sendRequests, comm);
            }
        }

        TreeNodeIndex recvFirst = lists.recvOffsets[round], recvLast = lists.recvOffsets[round + 1];
        if (recvFirst != recvLast)
        {
            TreeNodeIndex first = lists.recvDispl[recvFirst];
            TreeNodeIndex count = lists.recvDispl[recvLast] - first;
            MPI_Waitall(recvLast - recvFirst, recvRequests.data() + recvFirst, MPI_STATUSES_IGNORE);
            scatter(exec, recvIdx.subspan(first, count), recvBuf.data() + first, globQ.data());
        }

        TreeNodeIndex first = lists.computeOffsets[round];
        TreeNodeIndex count = lists.computeOffsets[round + 1] - first;
        upsweepNodes(computeIdx.subspan(first, count), globQ.data());
    }

    // Finish device access before the next sweep reuses the buffers.
    if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
    MPI_Waitall(int(sendRequests.size()), sendRequests.data(), MPI_STATUSES_IGNORE);
}

} // namespace global_sweep
