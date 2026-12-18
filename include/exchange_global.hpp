/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief Point-to-point global exchange with a k-ary butterfly relay
 *
 * @author Yannik Rüfenacht <yannik.rue@gmail.com>
 */

#pragma once

#include <algorithm>
#include <cassert>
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

/*! @brief sweep lists, the node indices on exec's memory, the offsets on the host
 *
 * The send and recv offsets map each message to its contiguous set of nodes.
 * The round offsets are indexed by round and point to its messages,
 * or to its nodes for the compute list.
 */
template<class Exec>
struct SweepLists
{
    template<class V>
    using AccVector = std::conditional_t<execution::HaveGpu<Exec>{}, DeviceVector<V>, std::vector<V>>;

    std::vector<int>           sendPeers, recvPeers;
    std::vector<TreeNodeIndex> sendOffsets, recvOffsets;
    std::vector<TreeNodeIndex> sendRoundOffsets, recvRoundOffsets, computeRoundOffsets;
    AccVector<TreeNodeIndex>   sendIdx, recvIdx, computeIdx;
};

//! @brief closes one setup round in sweep order and splits compute nodes by tree level
template<class Exec, class KeyType>
void addRounds(OctreeView<const KeyType> tree, std::span<const TreeNodeIndex> nodes, SweepLists<Exec>& lists,
               std::vector<TreeNodeIndex>& computeIdx)
{
    auto        level = [&](std::size_t k) { return decodePrefixLength(tree.prefixes[nodes[k]]); };
    std::size_t k     = 0;
    do
    {
        // group by level to enforce the child-parent dependencies of the upsweep
        for (std::size_t begin = k; k < nodes.size() && level(k) == level(begin); ++k)
        {
            computeIdx.push_back(nodes[k]);
        }
        lists.sendRoundOffsets.push_back(lists.sendPeers.size());
        lists.recvRoundOffsets.push_back(lists.recvPeers.size());
        lists.computeRoundOffsets.push_back(computeIdx.size());
    } while (k < nodes.size());
}

/*! @brief Build a round based k-ary butterfly relay from the global nodes requested by this rank.
 *
 * @param[in]  tree     fully linked global octree, on the host
 * @param[in]  targets  global node indices requested by this rank
 * @param[out] lists    sweep lists, reuses the capacity of the previous lists
 *
 * Builds the lists backwards from targets, grouping ranks into rounds of up to 8 groups,
 * so each rank has up to about 8 partners per round.
 * A node must either be requested from its owner or computed locally. Requests received during
 * setup become sends during the sweep.
 */
template<class Exec, class KeyType>
void createSweepLists(Exec, OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                      std::span<const TreeNodeIndex> targets, SweepLists<Exec>& lists, MPI_Comm comm)
{
    int rank, numRanks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &numRanks);

    struct Round
    {
        int                                     stride, myIndex;
        std::vector<std::vector<TreeNodeIndex>> send, recv;
        std::vector<TreeNodeIndex>              compute;
    };

    std::vector<Round>         rounds;
    std::vector<TreeNodeIndex> needed(targets.begin(), targets.end()), nextNeeded, children;
    std::sort(needed.begin(), needed.end());
    int groupSize = numRanks;
    while (true)
    {
        // largest divisor of groupSize up to 8, else the smallest prime factor
        int numGroups = std::min(groupSize, 8);
        while (groupSize % numGroups != 0)
        {
            --numGroups;
        }
        if (groupSize > 1 && numGroups == 1)
        {
            for (numGroups = 9; groupSize % numGroups != 0;)
            {
                ++numGroups;
            }
        }
        int   stride     = groupSize / numGroups;
        int   groupStart = rank - rank % groupSize;
        int   myIndex    = (rank - groupStart) / stride;
        auto& round      = rounds.emplace_back(Round{stride, myIndex, {}, {}, {}});
        round.send.resize(numGroups);
        round.recv.resize(numGroups);

        // Merge the two index sorted (level, sfc) streams of nodes and children.
        needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
        nextNeeded.clear();
        children.clear();
        std::size_t i = 0, j = 0;
        while (i < needed.size() || j < children.size())
        {
            auto fromNeeded   = i < needed.size() ? needed[i] : tree.numNodes;
            auto fromChildren = j < children.size() ? children[j] : tree.numNodes;
            auto node         = std::min(fromNeeded, fromChildren);
            if (node == fromNeeded) { ++i; }
            if (node == fromChildren) { ++j; }
            TreeNodeIndex firstChild = tree.childOffsets[node];
            auto [keyStart, keyEnd]  = decodePlaceholderBit2K(tree.prefixes[node]);
            assert(assignment[groupStart] <= keyStart);
            assert(keyEnd <= assignment[groupStart + groupSize]);
            if (groupSize > 1)
            {
                int peerIndex = (assignment.findRank(keyStart) - groupStart) / stride;
                if (keyEnd <= assignment[groupStart + (peerIndex + 1) * stride])
                {
                    if (peerIndex == myIndex) { nextNeeded.push_back(node); }
                    else
                    {
                        round.recv[peerIndex].push_back(node);
                    }
                    continue;
                }
            }
            if (firstChild)
            {
                round.compute.push_back(node);
                for (int c = 0; c < 8; ++c)
                {
                    children.push_back(firstChild + c);
                }
            }
        }
        std::reverse(round.compute.begin(), round.compute.end());
        if (groupSize == 1) { break; } // the last round is local, no requests to exchange

        // one request list per peer
        std::vector<MPI_Request> mpiRequests;
        for (int peerIndex = 0; peerIndex < numGroups; ++peerIndex)
        {
            if (peerIndex == myIndex) { continue; }
            int peer = rank + (peerIndex - myIndex) * stride;
            mpiSendAsync(round.recv[peerIndex].data(), round.recv[peerIndex].size(), peer, 0, mpiRequests, comm);
        }
        // Merge each received request into the sorted next needed nodes
        for (int peerIndex = 0; peerIndex < numGroups; ++peerIndex)
        {
            if (peerIndex == myIndex) { continue; }
            int        peer = rank + (peerIndex - myIndex) * stride;
            MPI_Status status;
            MPI_Probe(peer, 0, comm, &status);
            int count;
            mpiGetCount<TreeNodeIndex>(&status, &count);
            auto& request = round.send[peerIndex];
            request.resize(count);
            mpiRecvSync(request.data(), count, peer, 0, MPI_STATUS_IGNORE, comm);
            nextNeeded.insert(nextNeeded.end(), request.begin(), request.end());
            std::inplace_merge(nextNeeded.begin(), nextNeeded.end() - count, nextNeeded.end());
        }
        MPI_Waitall(int(mpiRequests.size()), mpiRequests.data(), MPI_STATUSES_IGNORE);
        needed.swap(nextNeeded);
        groupSize = stride;
    }

    // build the lists for the sweep
    std::vector<TreeNodeIndex> sendIdx, recvIdx, computeIdx;
    lists.sendPeers.clear();
    lists.recvPeers.clear();
    lists.sendOffsets = lists.recvOffsets = {0};
    lists.sendRoundOffsets = lists.recvRoundOffsets = lists.computeRoundOffsets = {0};
    for (auto it = rounds.rbegin(); it != rounds.rend(); ++it)
    {
        for (int peerIndex = 0; peerIndex < int(it->send.size()); ++peerIndex)
        {
            int peer = rank + (peerIndex - it->myIndex) * it->stride;
            if (!it->send[peerIndex].empty())
            {
                lists.sendPeers.push_back(peer);
                sendIdx.insert(sendIdx.end(), it->send[peerIndex].begin(), it->send[peerIndex].end());
                lists.sendOffsets.push_back(sendIdx.size());
            }
            if (!it->recv[peerIndex].empty())
            {
                lists.recvPeers.push_back(peer);
                recvIdx.insert(recvIdx.end(), it->recv[peerIndex].begin(), it->recv[peerIndex].end());
                lists.recvOffsets.push_back(recvIdx.size());
            }
        }
        addRounds(tree, it->compute, lists, computeIdx);
    }
    lists.sendIdx    = std::move(sendIdx);
    lists.recvIdx    = std::move(recvIdx);
    lists.computeIdx = std::move(computeIdx);
}

/*! @brief exchange and compute the global nodes of this rank round by round
 *
 * @param[inout] globQ         values of all global nodes, own leaves already set
 * @param[in]    upsweepNodes  computes nodes from their children
 *
 * Each round sends its messages, receives its messages and then computes its nodes.
 * All receives are posted up front. The compute-only rounds have no messages.
 */
template<class Exec, class Q, class UpsweepNodes>
void globalSweep(Exec exec, const SweepLists<Exec>& lists, std::span<Q> globQ, std::span<Q> sendBuf,
                 std::span<Q> recvBuf, UpsweepNodes&& upsweepNodes, int tag, MPI_Comm comm)
{
    assert(sendBuf.size() >= lists.sendIdx.size());
    assert(recvBuf.size() >= lists.recvIdx.size());

    std::span<const TreeNodeIndex> sendIdx(rawPtr(lists.sendIdx), lists.sendIdx.size());
    std::span<const TreeNodeIndex> recvIdx(rawPtr(lists.recvIdx), lists.recvIdx.size());
    std::span<const TreeNodeIndex> computeIdx(rawPtr(lists.computeIdx), lists.computeIdx.size());
    int                            numRounds = int(lists.sendRoundOffsets.size()) - 1;

    // the entries [first, last) of a list with the given offsets, as an offset and a count
    auto range = [](const std::vector<TreeNodeIndex>& offsets, TreeNodeIndex first, TreeNodeIndex last)
    { return std::pair{offsets[first], offsets[last] - offsets[first]}; };

    // post all receives first
    std::vector<MPI_Request> recvRequests, sendRequests;
    for (std::size_t m = 0; m < lists.recvPeers.size(); ++m)
    {
        auto [offset, count] = range(lists.recvOffsets, m, m + 1);
        mpiRecvAsync(recvBuf.data() + offset, count, lists.recvPeers[m], tag, recvRequests, comm);
    }

    for (int round = 0; round < numRounds; ++round)
    {
        // the messages of a round are contiguous
        TreeNodeIndex sendFirst = lists.sendRoundOffsets[round], sendLast = lists.sendRoundOffsets[round + 1];
        if (sendFirst != sendLast)
        {
            auto [offset, count] = range(lists.sendOffsets, sendFirst, sendLast);
            gather(exec, sendIdx.subspan(offset, count), globQ.data(), sendBuf.data() + offset);
            if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
            for (TreeNodeIndex m = sendFirst; m < sendLast; ++m)
            {
                auto [mOffset, mCount] = range(lists.sendOffsets, m, m + 1);
                mpiSendAsync(sendBuf.data() + mOffset, mCount, lists.sendPeers[m], tag, sendRequests, comm);
            }
        }

        TreeNodeIndex recvFirst = lists.recvRoundOffsets[round], recvLast = lists.recvRoundOffsets[round + 1];
        if (recvFirst != recvLast)
        {
            auto [offset, count] = range(lists.recvOffsets, recvFirst, recvLast);
            MPI_Waitall(recvLast - recvFirst, recvRequests.data() + recvFirst, MPI_STATUSES_IGNORE);
            scatter(exec, recvIdx.subspan(offset, count), recvBuf.data() + offset, globQ.data());
        }

        auto [offset, count] = range(lists.computeRoundOffsets, round, round + 1);
        upsweepNodes(computeIdx.subspan(offset, count), globQ.data());
    }

    // Finish device access before the next sweep reuses the buffers.
    if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
    MPI_Waitall(int(sendRequests.size()), sendRequests.data(), MPI_STATUSES_IGNORE);
}

} // namespace global_sweep
