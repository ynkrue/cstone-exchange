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
#include <bit>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include <mpi.h>

#include "cstone/cuda/cuda_utils.hpp"
#include "cstone/cuda/device_vector.h"
#include "cstone/execution.hpp"
#include "cstone/domain/domaindecomp.hpp"
#include "cstone/primitives/mpi_wrappers.hpp"
#include "cstone/primitives/primitives_acc.hpp"
#include "cstone/sfc/common.hpp"
#include "cstone/traversal/boxoverlap.hpp"
#include "cstone/traversal/macs.hpp"
#include "cstone/tree/octree.hpp"

namespace global_sweep
{
using namespace cstone;

//! @brief node peers on GPUs, defined in global_sweep_gpu.cuh
template<class Q>
struct NodePeers;

/*! @brief true if node prefix fails the min-distance MAC against target, with the squared radius scaled by macScale */
template<class KeyType, class T>
bool macFails(KeyType prefix, const IBox& target, float invThetaEff, T macScale, const Box<T>& box)
{
    Vec4<T> c     = computeMinMacR2(prefix, invThetaEff, box);
    auto [tc, ts] = centerAndSize<KeyType>(target, box);
    return evaluateMacPbc(makeVec3(c), c[3] * macScale, tc, ts, box);
}

/*! @brief boxes of the ranks that get the data of rank after the round with low low bits, rank included
 *
 * The ranks agree with rank in the bits from nodeBits to low. The bits below nodeBits are free, since the whole node
 * receives a bundle.
 */
template<class KeyType>
std::vector<IBox> receiverBoxes(const SfcAssignment<KeyType>& assignment, int rank, int nodeBits, int low)
{
    int               fixed = (1 << low) - (1 << nodeBits);
    std::vector<IBox> boxes;
    for (int r = 0; r < assignment.numRanks(); ++r)
    {
        if (((r ^ rank) & fixed) == 0) { boxes.push_back(assignmentIBox(assignment[r], assignment[r + 1])); }
    }
    return boxes;
}

/*! @brief true if some target needs node prefix
 *
 * The target does not overlap the node, the parent of the node fails the MAC for it and the node passes or is a leaf.
 */
template<class KeyType, class T>
bool needs(KeyType prefix, bool isLeaf, std::span<const IBox> targets, float invThetaEff, T tol, const Box<T>& box)
{
    unsigned level       = decodePrefixLength(prefix) / 3;
    KeyType  nodeStart   = decodePlaceholderBit(prefix);
    KeyType  parentStart = enclosingBoxCode(nodeStart, level - 1);
    KeyType  parent      = encodePlaceholderBit(parentStart, 3 * (level - 1));
    IBox     nodeBox     = sfcIBox(sfcKey(nodeStart), level);

    for (const IBox& t : targets)
    {
        if (overlap<KeyType>(nodeBox, t)) { continue; }
        if (!macFails(parent, t, invThetaEff, T(1) + tol, box)) { continue; }
        if (isLeaf || !macFails(prefix, t, invThetaEff, T(1) - tol, box)) { return true; }
    }
    return false;
}

/*! @brief number of rank bits known after each round, entry 0 is the node block (empty without node peers)
 *
 * Every round adds 3 bits, so a rank has at most 7 partners per round and each round completes one tree level. The
 * first round adds 3 - log2(leavesPerRank) bits to align the later rounds with the levels. With nodeBits > 0 the
 * rounds add up to 3 + nodeBits bits, since the partner nodes of a round are shared by the 2^nodeBits ranks of a node,
 * which gives again about 8 partners per rank. The earlier rounds take the remainder.
 */
inline std::vector<int> roundBits(int numRanks, int nodeBits, int leavesPerRank)
{
    if (!std::has_single_bit(unsigned(numRanks)) || (leavesPerRank != 1 && leavesPerRank != 2 && leavesPerRank != 4))
    {
        throw std::runtime_error("the sweep needs a power of two of ranks and 1, 2 or 4 leaves per rank");
    }
    int              rankBits = std::countr_zero(unsigned(numRanks));
    std::vector<int> bits{nodeBits};
    if (nodeBits == 0)
    {
        for (int low = 3 - std::countr_zero(unsigned(leavesPerRank));; low += 3)
        {
            bits.push_back(std::min(low, rankBits));
            if (low >= rankBits) { break; }
        }
        return bits;
    }

    int rest      = rankBits - nodeBits;
    int numRounds = (rest + 3 + nodeBits - 1) / (3 + nodeBits);
    for (int r = 0; r < numRounds; ++r)
    {
        bits.push_back(bits.back() + rest / numRounds + (r < rest % numRounds ? 1 : 0));
    }
    return bits;
}

/*! @brief log2 of the number of ranks of the node, throws if the node is not an aligned block of SFC ranks
 *
 * All nodes must give the same result, otherwise the ranks compute different schedules.
 */
inline int nodeBits(std::span<const int> nodePeers, int rank)
{
    int  n  = int(nodePeers.size());
    bool ok = std::has_single_bit(unsigned(n));
    for (int i = 0; ok && i < n; ++i)
    {
        ok = nodePeers[i] == (rank & ~(n - 1)) + i;
    }
    if (!ok) { throw std::runtime_error("the ranks of the node are not an aligned block of SFC ranks"); }
    return std::countr_zero(unsigned(n));
}

/*! @brief true if the node or one of its ancestors is needed by some receiver */
template<class KeyType, class T>
bool covered(KeyType prefix, bool isLeaf, std::span<const IBox> receivers, float invThetaEff, T tol, const Box<T>& box)
{
    if (needs(prefix, isLeaf, receivers, invThetaEff, tol, box)) { return true; }

    KeyType nodeStart = decodePlaceholderBit(prefix);
    for (int level = decodePrefixLength(prefix) / 3 - 1; level >= 1; --level)
    {
        KeyType ancestor = encodePlaceholderBit(enclosingBoxCode(nodeStart, level), 3 * level);
        if (needs(ancestor, false, receivers, invThetaEff, tol, box)) { return true; }
    }
    return false;
}

/*! @brief nodes src sends in the round after which prevLow rank bits are known, sorted and unique
 *
 * The nodes of the cover of src needed by the receivers, which are the boxes of the ranks behind dst,
 * plus the cover nodes that the receivers need or compute from an ancestor. The cover is the maximal tree nodes of the
 * aligned block of 2^prevLow ranks of src.
 */
template<class KeyType, class T>
std::vector<TreeNodeIndex> messageNodes(OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                                        int src, int prevLow, std::span<const IBox> receivers, float invThetaEff, T tol,
                                        const Box<T>& box)
{
    int     firstRank  = src & ~((1 << prevLow) - 1);
    KeyType coverStart = assignment[firstRank];
    KeyType coverEnd   = assignment[firstRank + (1 << prevLow)];
    int     level      = 0;
    while (nodeRange<KeyType>(level) > coverEnd - coverStart)
    {
        ++level;
    }

    // cover of src in this round, the nodes it knows
    std::vector<TreeNodeIndex> cover;
    for (KeyType key = coverStart; key < coverEnd; key += nodeRange<KeyType>(level))
    {
        cover.push_back(locateNode(encodePlaceholderBit(key, 3 * level), tree.prefixes, tree.levelRange));
    }

    // descend while the node fails for some rank behind dst
    std::vector<TreeNodeIndex> nodes, stack = cover;
    while (!stack.empty())
    {
        TreeNodeIndex i = stack.back();
        stack.pop_back();
        bool isLeaf = tree.childOffsets[i] == 0;
        if (needs(tree.prefixes[i], isLeaf, receivers, invThetaEff, tol, box)) { nodes.push_back(i); }
        auto fails = [&](const IBox& t) { return macFails(tree.prefixes[i], t, invThetaEff, T(1) + tol, box); };
        if (!isLeaf && std::any_of(receivers.begin(), receivers.end(), fails))
        {
            for (int c = 0; c < 8; ++c)
            {
                stack.push_back(tree.childOffsets[i] + c);
            }
        }
    }

    for (TreeNodeIndex i : cover)
    {
        if (covered(tree.prefixes[i], tree.childOffsets[i] == 0, receivers, invThetaEff, tol, box))
        {
            nodes.push_back(i);
        }
    }

    std::sort(nodes.begin(), nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    return nodes;
}

/*! @brief internal nodes rank computes in the round that ends with low known bits, deepest first
 *
 * These are the nodes inside the aligned block of 2^low ranks of rank that are larger than the block of 2^prevLow
 * ranks and needed by the receivers or implied by a needed ancestor. The root is never needed.
 */
template<class KeyType, class T>
std::vector<TreeNodeIndex> computeNodes(OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                                        int rank, int prevLow, int low, std::span<const IBox> receivers,
                                        float invThetaEff, T tol, const Box<T>& box)
{
    int     firstRank  = rank & ~((1 << low) - 1);
    KeyType blockStart = assignment[firstRank];
    KeyType blockEnd   = assignment[firstRank + (1 << low)];
    KeyType prevRange  = (assignment[1] - assignment[0]) << prevLow;

    std::vector<TreeNodeIndex> nodes;
    for (int level = maxTreeLevel<KeyType>{}; level >= 1; --level)
    {
        KeyType range = nodeRange<KeyType>(level);
        if (range <= prevRange || range > blockEnd - blockStart) { continue; }
        for (KeyType key = blockStart; key < blockEnd; key += range)
        {
            TreeNodeIndex i = locateNode(encodePlaceholderBit(key, 3 * level), tree.prefixes, tree.levelRange);
            if (covered(tree.prefixes[i], false, receivers, invThetaEff, tol, box)) { nodes.push_back(i); }
        }
    }
    return nodes;
}

/*! @brief send, receive and compute lists of one rank, grouped by round
 *
 * Round 0 is the node block, round t the network round t.
 */
template<class Exec>
struct SweepLists
{
    template<class T>
    using AccVector = std::conditional_t<execution::HaveGpu<Exec>{}, DeviceVector<T>, std::vector<T>>;

    std::vector<int>           sendPeers, recvPeers; // peer rank of each message, all rounds
    std::vector<TreeNodeIndex> sendDispl, recvDispl; // range of each message in sendIdx or recvIdx, numMsgs + 1 entries
    std::vector<TreeNodeIndex> sendOffsets, recvOffsets; // first message of each round, numRounds + 1 entries
    AccVector<TreeNodeIndex>   sendIdx, recvIdx;         // node indices of all messages
    std::vector<TreeNodeIndex> computeOffsets;           // first compute node of each round, numRounds + 1 entries
    AccVector<TreeNodeIndex>   computeIdx;               // parents computed at the end of each round
    AccVector<int>             getPeerIdx; // node peer position of each node of the node block, aligned with recvIdx
};

/*! @brief relay shuffle lists of myRank
 *
 * Assumes P a power of two, 1, 2 or 4 leaves per rank, equal SFC segments, and the ranks of a node as the aligned block
 * of the lowest 2^nodeBits ranks, with the same nodeBits on every node. Nodes of one rank (nodeBits 0) are the plain
 * rank relay.
 *
 * @param[in] bits  rank bits known after each round from roundBits, bits[0] is the node bits
 */
template<class Exec, class KeyType, class T>
SweepLists<Exec> createSweepLists(OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                                  std::span<const int> bits, float invThetaEff, T tol, const Box<T>& box, int myRank)
{
    int nodeBits = bits[0];
    int numPeers = 1 << nodeBits;
    int myPos    = myRank & (numPeers - 1);

    SweepLists<Exec> lists;
    lists.sendOffsets = lists.recvOffsets = lists.computeOffsets = lists.sendDispl = lists.recvDispl = {0};

    // the index arrays are built on the host and uploaded once at the end
    std::vector<TreeNodeIndex> sendIdx, recvIdx, computeIdx;
    std::vector<int>           getPeerIdx;

    for (int t = 0; t < int(bits.size()); ++t)
    {
        // partners differ from myRank only in the rank bits of this round, round 0 is the node block
        int prevLow = t > 0 ? bits[t - 1] : 0;
        int low     = bits[t];
        int group   = (1 << low) - (1 << prevLow);
        int base    = myRank & ~group;

        auto myReceivers = receiverBoxes(assignment, myRank, nodeBits, low);

        for (int peer = base; peer <= (base | group); peer += 1 << prevLow)
        {
            if (peer == myRank) { continue; }

            // the handler position follows from the bits in which the pair differs, so both sides agree
            if (t > 0 && (((peer ^ myRank) >> prevLow) - 1) % numPeers != myPos) { continue; }

            if (t > 0)
            {
                auto sendNodes = messageNodes(tree, assignment, myRank, prevLow,
                                              receiverBoxes(assignment, peer, nodeBits, low), invThetaEff, tol, box);
                if (!sendNodes.empty())
                {
                    lists.sendPeers.push_back(peer);
                    sendIdx.insert(sendIdx.end(), sendNodes.begin(), sendNodes.end());
                    lists.sendDispl.push_back(sendIdx.size());
                }
            }
            auto recvNodes = messageNodes(tree, assignment, peer, prevLow, myReceivers, invThetaEff, tol, box);
            if (!recvNodes.empty())
            {
                lists.recvPeers.push_back(peer);
                recvIdx.insert(recvIdx.end(), recvNodes.begin(), recvNodes.end());
                lists.recvDispl.push_back(recvIdx.size());
                if (t == 0) { getPeerIdx.insert(getPeerIdx.end(), recvNodes.size(), peer & (numPeers - 1)); }
            }
        }
        lists.sendOffsets.push_back(lists.sendPeers.size());
        lists.recvOffsets.push_back(lists.recvPeers.size());

        auto parents = computeNodes(tree, assignment, myRank, prevLow, low, myReceivers, invThetaEff, tol, box);
        computeIdx.insert(computeIdx.end(), parents.begin(), parents.end());
        lists.computeOffsets.push_back(computeIdx.size());
    }
    lists.sendIdx    = std::move(sendIdx);
    lists.recvIdx    = std::move(recvIdx);
    lists.computeIdx = std::move(computeIdx);
    lists.getPeerIdx = std::move(getPeerIdx);
    return lists;
}

/*! @brief exchange the needed nodes of this rank round by round and compute the parents in between
 *
 * @param[inout] globQ           values of all global nodes, own leaves set by the caller
 * @param[in]    upsweepNodes    upsweepNodes(nodes, globQ) sets nodes from their children,
 *                               on GPUs a third argument true syncs with the node peers first
 * @param[inout] node            node peers on GPUs, unused on CPUs
 */
template<class Exec, class Q, class UpsweepNodes>
void globalSweep(Exec exec, const SweepLists<Exec>& lists, std::span<Q> globQ, std::span<Q> sendBuf,
                 std::span<Q> recvBuf, UpsweepNodes&& upsweepNodes, int tag, MPI_Comm comm,
                 NodePeers<Q>* node = nullptr)
{
    std::span<const TreeNodeIndex> sendIdx(lists.sendIdx.data(), lists.sendIdx.size());
    std::span<const TreeNodeIndex> recvIdx(lists.recvIdx.data(), lists.recvIdx.size());
    int                            numRounds = int(lists.sendOffsets.size()) - 1;

    // post all receives of the network rounds first, one request per message
    TreeNodeIndex            netFirst = lists.recvOffsets[1];
    std::vector<MPI_Request> recvRequests, sendRequests;
    for (std::size_t m = netFirst; m < lists.recvPeers.size(); ++m)
    {
        mpiRecvAsync(recvBuf.data() + lists.recvDispl[m], lists.recvDispl[m + 1] - lists.recvDispl[m],
                     lists.recvPeers[m], tag, recvRequests, comm);
    }

    // The get waits until the node peers have set their leaves. It reads their ranges, which later puts do not
    // touch, so it needs no second sync. The node block messages come first in recvIdx.
    if constexpr (execution::HaveGpu<Exec>{})
    {
        getNodePeers(exec, *node, recvIdx.data(), lists.getPeerIdx.data(), TreeNodeIndex(lists.getPeerIdx.size()),
                     globQ.data());
    }
    std::span blockNodes(lists.computeIdx.data(), lists.computeIdx.data() + lists.computeOffsets[1]);
    upsweepNodes(blockNodes, globQ.data());

    for (int round = 1; round < numRounds; ++round)
    {
        // the messages of a round are contiguous, so one gather and one scatter per round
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
            MPI_Waitall(recvLast - recvFirst, recvRequests.data() + recvFirst - netFirst, MPI_STATUSES_IGNORE);
            if constexpr (execution::HaveGpu<Exec>{})
            {
                // bundles of different partner nodes are disjoint, so the puts need no sync among themselves
                putNodePeers(exec, *node, recvIdx.data() + first, count, recvBuf.data() + first);
            }
            else
            {
                scatter(exec, recvIdx.subspan(first, count), recvBuf.data() + first, globQ.data());
            }
        }

        std::span nodes(lists.computeIdx.data() + lists.computeOffsets[round],
                        lists.computeIdx.data() + lists.computeOffsets[round + 1]);
        // wait until the node peers have put their bundles into this rank
        if constexpr (execution::HaveGpu<Exec>{}) { upsweepNodes(nodes, globQ.data(), true); }
        else
        {
            upsweepNodes(nodes, globQ.data());
        }
    }

    // without network rounds no later sync keeps the peers from starting the next sweep while this rank still reads
    if constexpr (execution::HaveGpu<Exec>{})
    {
        if (numRounds == 1) { syncNodePeers(exec, *node); }
    }

    // the last scatter must finish before the next sweep receives into recvBuf
    if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
    MPI_Waitall(int(sendRequests.size()), sendRequests.data(), MPI_STATUSES_IGNORE);
}

} // namespace global_sweep
