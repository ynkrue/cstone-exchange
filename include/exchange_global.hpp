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
#include <deque>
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
 * A region flag marks a round whose messages stay inside a region, handled by the region exchange.
 */
template<class Exec>
struct SweepLists
{
    template<class V>
    using AccVector = std::conditional_t<execution::HaveGpu<Exec>{}, DeviceVector<V>, std::vector<V>>;

    std::vector<int>           sendPeers, recvPeers;
    std::vector<TreeNodeIndex> sendOffsets, recvOffsets;
    std::vector<TreeNodeIndex> sendRoundOffsets, recvRoundOffsets, computeRoundOffsets;
    std::vector<char>          regionFlags;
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

/*! @brief merges a sorted list into the sorted nodes and removes duplicates
 *
 * The split point is kept as an offset: insert may reallocate and invalidate iterators into nodes.
 */
inline void mergeInto(std::vector<TreeNodeIndex>& nodes, std::span<const TreeNodeIndex> list)
{
    auto middle = nodes.size();
    nodes.insert(nodes.end(), list.begin(), list.end());
    std::inplace_merge(nodes.begin(), nodes.begin() + middle, nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
}

//! @brief sends one list to each peer, also if it is empty, and receives one list from each peer
inline void exchangeLists(const std::vector<int>& peers, const std::vector<std::vector<TreeNodeIndex>>& sendLists,
                          std::vector<std::vector<TreeNodeIndex>>& recvLists, MPI_Comm comm)
{
    std::vector<MPI_Request> mpiRequests;
    for (std::size_t k = 0; k < peers.size(); ++k)
    {
        mpiSendAsync(sendLists[k].data(), sendLists[k].size(), peers[k], 0, mpiRequests, comm);
    }
    recvLists.resize(peers.size());
    for (std::size_t k = 0; k < peers.size(); ++k)
    {
        MPI_Status status;
        MPI_Probe(peers[k], 0, comm, &status);
        int count;
        mpiGetCount<TreeNodeIndex>(&status, &count);
        recvLists[k].resize(count);
        mpiRecvSync(recvLists[k].data(), count, peers[k], 0, MPI_STATUS_IGNORE, comm);
    }
    MPI_Waitall(int(mpiRequests.size()), mpiRequests.data(), MPI_STATUSES_IGNORE);
}

/*! @brief Build a round based k-ary butterfly relay from the global nodes requested by this rank.
 *
 * @param[in]  tree             fully linked global octree, on the host
 * @param[in]  targets          global node indices requested by this rank
 * @param[out] lists            sweep lists, reuses the capacity of the previous lists
 * @param[in]  regionSize       ranks per region, the ranks of a region are consecutive
 *
 * Builds the lists backwards from targets, grouping ranks into rounds of up to 8 groups, or of up to
 * 8 * regionSize regions when aggregating per region, so each rank has up to about 8 partners per round.
 * A node must either be requested from its owner or computed locally. Requests received during
 * setup become sends during the sweep. Optionally, requests can be aggregated per region (e.g. over
 * faster network layers). Ranks first combine and deduplicate requests within each region. They
 * then exchange the requested nodes between distinct regions, with each exchange serving all ranks
 * in the region.
 */
template<class Exec, class KeyType>
void createSweepLists(Exec, OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                      std::span<const TreeNodeIndex> targets, SweepLists<Exec>& lists, int regionSize, MPI_Comm comm)
{
    int rank, numRanks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &numRanks);
    assert(numRanks % regionSize == 0);

    struct Round
    {
        std::vector<int>                        peers;
        std::vector<std::vector<TreeNodeIndex>> send, recv;
        std::vector<TreeNodeIndex>              compute;
        char                                    regionFlag = 0;
    };

    std::deque<Round>          rounds; // keeps references valid when the exchange round is added
    std::vector<TreeNodeIndex> needed(targets.begin(), targets.end()), nextNeeded, children;
    std::sort(needed.begin(), needed.end());
    needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
    int groupSize = numRanks;
    while (true)
    {
        bool aggregated     = regionSize > 1 && groupSize > regionSize;
        int  regionsInGroup = aggregated ? groupSize / regionSize : groupSize;
        int  maxNumGroups   = aggregated ? 8 * regionSize : 8;
        // largest divisor of regionsInGroup up to maxNumGroups, else the smallest factor above it
        int numGroups = std::min(regionsInGroup, maxNumGroups);
        while (regionsInGroup % numGroups != 0)
        {
            --numGroups;
        }
        if (regionsInGroup > 1 && numGroups == 1)
        {
            for (numGroups = maxNumGroups + 1; regionsInGroup % numGroups != 0;)
            {
                ++numGroups;
            }
        }
        int  stride     = groupSize / numGroups;
        int  groupStart = rank - rank % groupSize;
        int  myIndex    = (rank - groupStart) / stride;
        auto peerRank   = [&](int peerIndex) { return rank + (peerIndex - myIndex) * stride; };
        auto subgroupOf = [&](TreeNodeIndex node)
        {
            return (assignment.findRank(util::get<0>(decodePlaceholderBit2K(tree.prefixes[node]))) - groupStart) /
                   stride;
        };
        auto& round = rounds.emplace_back();
        // Rounds whose messages stay inside a region, the intra-region round of an aggregated round or a round
        // with a group inside one region. A group of one rank has no messages.
        round.regionFlag = regionSize > 1 && groupSize > 1;

        // One request list per peer.
        std::vector<std::vector<TreeNodeIndex>> requests(numGroups);

        // Merge the two index sorted (level, sfc) streams of nodes and children.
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
                int peerIndex = subgroupOf(node);
                if (keyEnd <= assignment[groupStart + (peerIndex + 1) * stride])
                {
                    if (peerIndex == myIndex) { nextNeeded.push_back(node); }
                    else
                    {
                        requests[peerIndex].push_back(node);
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

        int localRank = rank % regionSize;
        if (aggregated)
        {
            // Intra-region round where local rank j % regionSize collects the requests of the region to subgroup j.
            std::vector<std::vector<TreeNodeIndex>> toLocalRank(regionSize);
            for (int peerIndex = 0; peerIndex < numGroups; ++peerIndex)
            {
                mergeInto(toLocalRank[peerIndex % regionSize], requests[peerIndex]);
            }
            auto handled = std::move(toLocalRank[localRank]);
            toLocalRank.erase(toLocalRank.begin() + localRank);
            for (int peerLocalRank = 0; peerLocalRank < regionSize; ++peerLocalRank)
            {
                if (peerLocalRank != localRank) { round.peers.push_back(rank - localRank + peerLocalRank); }
            }
            exchangeLists(round.peers, toLocalRank, round.send, comm);
            round.recv = std::move(toLocalRank);

            // The requests are those of the whole region to the subgroups this rank handles.
            for (const auto& list : round.send)
            {
                mergeInto(handled, list);
            }
            for (auto& list : requests)
            {
                list.clear();
            }
            for (auto node : handled)
            {
                requests[subgroupOf(node)].push_back(node);
            }
        }

        // Exchange the requests with the partners.
        auto& exchange = aggregated ? rounds.emplace_back() : rounds.back();
        for (int peerIndex = 0; peerIndex < numGroups; ++peerIndex)
        {
            if (peerIndex == myIndex || (aggregated && peerIndex % regionSize != localRank)) { continue; }
            int partner = aggregated ? peerRank(peerIndex) - localRank + myIndex % regionSize : peerRank(peerIndex);
            exchange.peers.push_back(partner);
            exchange.recv.push_back(std::move(requests[peerIndex]));
        }
        exchangeLists(exchange.peers, exchange.recv, exchange.send, comm);
        for (const auto& list : exchange.send)
        {
            mergeInto(nextNeeded, list); // relay the requested nodes to later rounds
        }
        needed.swap(nextNeeded);
        groupSize = stride;
    }

    // build the lists for the sweep
    std::vector<TreeNodeIndex> sendIdx, recvIdx, computeIdx;
    lists.sendPeers.clear();
    lists.recvPeers.clear();
    lists.sendOffsets = lists.recvOffsets = {0};
    lists.sendRoundOffsets = lists.recvRoundOffsets = lists.computeRoundOffsets = {0};
    lists.regionFlags.clear();
    for (auto it = rounds.rbegin(); it != rounds.rend(); ++it)
    {
        for (int peerIndex = 0; peerIndex < int(it->peers.size()); ++peerIndex)
        {
            int peer = it->peers[peerIndex];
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
        lists.regionFlags.push_back(it->regionFlag); // the messages go with the first sweep round
        addRounds(tree, it->compute, lists, computeIdx);
        lists.regionFlags.resize(lists.computeRoundOffsets.size() - 1, 0);
    }

    lists.sendIdx    = std::move(sendIdx);
    lists.recvIdx    = std::move(recvIdx);
    lists.computeIdx = std::move(computeIdx);
}

/*! @brief exchange and compute the global nodes of this rank round by round
 *
 * @param[inout] globQ           values of all global nodes, own leaves already set
 * @param[in]    upsweepNodes    computes nodes from their children
 * @param[in]    regionExchange  replaces a flagged round, exchanges and computes, called as
 *                               (exec, lists, round, globQ, roundCompute, upsweepNodes),
 *                               may be nullptr, then flagged rounds use the normal MPI path
 *
 * Each round sends its messages, receives its messages and then computes its nodes.
 * All receives are posted up front. The compute-only rounds have no messages.
 * Flagged rounds post no MPI receives, the region exchange delivers their nodes.
 */
template<class Exec, class Q, class UpsweepNodes, class RegionExchange>
void globalSweep(Exec exec, const SweepLists<Exec>& lists, std::span<Q> globQ, std::span<Q> sendBuf,
                 std::span<Q> recvBuf, UpsweepNodes&& upsweepNodes, RegionExchange&& regionExchange, int tag,
                 MPI_Comm comm)
{
    assert(sendBuf.size() >= lists.sendIdx.size());
    assert(recvBuf.size() >= lists.recvIdx.size());

    std::span<const TreeNodeIndex> sendIdx(rawPtr(lists.sendIdx), lists.sendIdx.size());
    std::span<const TreeNodeIndex> recvIdx(rawPtr(lists.recvIdx), lists.recvIdx.size());
    std::span<const TreeNodeIndex> computeIdx(rawPtr(lists.computeIdx), lists.computeIdx.size());
    int                            numRounds = int(lists.computeRoundOffsets.size()) - 1;

    constexpr bool haveRegionExchange = !std::is_same_v<std::decay_t<RegionExchange>, std::nullptr_t>;

    // the entries [first, last) of a list with the given offsets, as an offset and a count
    auto range = [](const std::vector<TreeNodeIndex>& offsets, TreeNodeIndex first, TreeNodeIndex last)
    { return std::pair{offsets[first], offsets[last] - offsets[first]}; };

    // post all receives first
    std::vector<MPI_Request> recvRequests, sendRequests;
    for (int round = 0; round < numRounds; ++round)
    {
        for (TreeNodeIndex m = lists.recvRoundOffsets[round]; m < lists.recvRoundOffsets[round + 1]; ++m)
        {
            auto [offset, count] = range(lists.recvOffsets, m, m + 1);
            if (haveRegionExchange && lists.regionFlags[round])
            {
                recvRequests.push_back(MPI_REQUEST_NULL); // null request to keep message mapping
            }
            else
            {
                mpiRecvAsync(recvBuf.data() + offset, count, lists.recvPeers[m], tag, recvRequests, comm);
            }
        }
    }

    for (int round = 0; round < numRounds; ++round)
    {
        TreeNodeIndex sendFirst = lists.sendRoundOffsets[round], sendLast = lists.sendRoundOffsets[round + 1];
        TreeNodeIndex recvFirst = lists.recvRoundOffsets[round], recvLast = lists.recvRoundOffsets[round + 1];
        auto [computeOffset, computeCount] = range(lists.computeRoundOffsets, round, round + 1);
        auto roundCompute                  = computeIdx.subspan(computeOffset, computeCount);
        if constexpr (haveRegionExchange)
        {
            if (lists.regionFlags[round])
            {
                regionExchange(exec, lists, round, globQ, roundCompute, upsweepNodes);
                continue;
            }
        }

        // the messages of a round are contiguous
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
        if (recvFirst != recvLast)
        {
            auto [offset, count] = range(lists.recvOffsets, recvFirst, recvLast);
            MPI_Waitall(recvLast - recvFirst, recvRequests.data() + recvFirst, MPI_STATUSES_IGNORE);
            scatter(exec, recvIdx.subspan(offset, count), recvBuf.data() + offset, globQ.data());
        }
        upsweepNodes(roundCompute, globQ.data());
    }

    // Finish device access before the next sweep reuses the buffers.
    if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
    MPI_Waitall(int(sendRequests.size()), sendRequests.data(), MPI_STATUSES_IGNORE);
}

} // namespace global_sweep
