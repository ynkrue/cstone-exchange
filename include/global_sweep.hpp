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
#include <functional>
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

//! @brief boxes of the ranks that agree with rank in the bits of mask, rank included
template<class KeyType>
std::vector<IBox> receiverBoxes(const SfcAssignment<KeyType>& assignment, int rank, int mask)
{
    unsigned          free = (assignment.numRanks() - 1) & ~mask;
    std::vector<IBox> boxes;
    unsigned          sub = 0;
    do
    {
        int r = (rank & mask) | sub;
        boxes.push_back(assignmentIBox(assignment[r], assignment[r + 1]));
        sub = (sub - free) & free;
    } while (sub != 0);
    return boxes;
}

//! @brief 0, 1 or 2 if none, some or all ranks of node prefix agree with rank outside the bits of mask
template<class KeyType>
int knownRanks(const SfcAssignment<KeyType>& assignment, KeyType prefix, int rank, int mask)
{
    auto [start, end] = decodePlaceholderBit2K(prefix);
    int lo            = assignment.findRank(start);
    int block         = assignment.findRank(end - 1) - lo;
    if ((lo ^ rank) & ~mask & ~block) { return 0; }
    return (block & ~mask) ? 1 : 2;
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

/*! @brief rank bits known after each round of the rank relay, the first mask is 0
 *
 * Every round adds 3 bits, so a rank has at most 7 partners per round and each round completes one tree level. The
 * first round adds 3 - log2(leavesPerRank) bits to align the later rounds with the levels.
 */
inline std::vector<int> levelMasks(int numRanks, int leavesPerRank)
{
    if (leavesPerRank != 1 && leavesPerRank != 2 && leavesPerRank != 4)
    {
        throw std::runtime_error("the rank relay needs 1, 2 or 4 leaves per rank");
    }
    int              rankBits = std::countr_zero(unsigned(numRanks));
    std::vector<int> masks{0};
    for (int bits = 3 - std::countr_zero(unsigned(leavesPerRank));; bits += 3)
    {
        masks.push_back((1 << std::min(bits, rankBits)) - 1);
        if (bits >= rankBits) { break; }
    }
    return masks;
}

/*! @brief rank bits known after each round of the node relay, the first mask is unitMask
 *
 * The other bits follow lowest first, spread evenly over the fewest rounds of at most 3 + popcount(unitMask) bits.
 * With 4 ranks per node that is up to 31 partner nodes per round, about 8 per rank, as many as in the rank relay.
 */
inline std::vector<int> roundMasks(int numRanks, int unitMask)
{
    int maxBits   = 3 + std::popcount(unsigned(unitMask));
    int rest      = (numRanks - 1) & ~unitMask;
    int numBits   = std::popcount(unsigned(rest));
    int numRounds = (numBits + maxBits - 1) / maxBits;

    std::vector<int> masks{unitMask};
    for (int r = 0; r < numRounds; ++r)
    {
        int mask = masks.back();
        for (int b = 0; b < numBits / numRounds + (r < numBits % numRounds ? 1 : 0); ++b)
        {
            mask |= rest & -rest;
            rest &= rest - 1;
        }
        masks.push_back(mask);
    }
    return masks;
}

/*! @brief rank bits that differ within the node of rank, throws if the node is not an aligned block of ranks
 *
 * The ranks of the node must be exactly the ranks that agree with rank outside the mask. All nodes must give the same
 * mask, otherwise the ranks compute different schedules. The job layout ensures this with the same number of ranks on
 * every node, placed in blocks.
 */
inline int nodeMask(std::span<const int> nodePeers, int rank)
{
    int mask = 0;
    for (int r : nodePeers)
    {
        mask |= r ^ rank;
    }
    bool ascending = std::ranges::adjacent_find(nodePeers, std::greater_equal{}) == nodePeers.end();
    bool contained = std::ranges::binary_search(nodePeers, rank);
    if (!ascending || !contained || int(nodePeers.size()) != 1 << std::popcount(unsigned(mask)))
    {
        throw std::runtime_error("the ranks of the node are not an aligned block of SFC ranks");
    }
    return mask;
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

//! @brief maximal tree nodes known to rank when it agrees with the ranks of the nodes outside the bits of mask
template<class KeyType>
std::vector<TreeNodeIndex> coverNodes(OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                                      int rank, int mask)
{
    std::vector<TreeNodeIndex> cover, stack{0};
    while (!stack.empty())
    {
        TreeNodeIndex i = stack.back();
        stack.pop_back();
        int known = knownRanks(assignment, tree.prefixes[i], rank, mask);
        if (known == 2) { cover.push_back(i); }
        else if (known == 1)
        {
            for (int c = 0; c < 8; ++c)
            {
                stack.push_back(tree.childOffsets[i] + c);
            }
        }
    }
    return cover;
}

//! @brief internal nodes rank computes at the end of round t, deepest first, round -1 is the local upsweep
template<class KeyType, class T>
std::vector<TreeNodeIndex> computeNodes(OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                                        std::span<const int> masks, int t, int rank, std::span<const IBox> receivers,
                                        float invThetaEff, T tol, const Box<T>& box)
{
    int prevMask = t > 0 ? masks[t - 1] : 0;

    std::vector<TreeNodeIndex> nodes, stack = coverNodes(tree, assignment, rank, t < 0 ? 0 : masks[t]);
    while (!stack.empty())
    {
        TreeNodeIndex i = stack.back();
        stack.pop_back();
        KeyType prefix = tree.prefixes[i];
        if (tree.childOffsets[i] == 0) { continue; }
        int first = assignment.findRank(decodePlaceholderBit(prefix));
        if (t >= 0 && knownRanks(assignment, prefix, first, prevMask) == 2) { continue; }

        // the root has no parent for the MAC test and nobody needs it
        if (i != 0 && covered(prefix, false, receivers, invThetaEff, tol, box)) { nodes.push_back(i); }
        for (int c = 0; c < 8; ++c)
        {
            stack.push_back(tree.childOffsets[i] + c);
        }
    }

    // tree nodes are ordered by level, so descending indices are deepest first
    std::sort(nodes.rbegin(), nodes.rend());
    return nodes;
}

//! @brief nodes in or below the cover of src that the receivers need, plus cover nodes with a needed ancestor
template<class KeyType, class T>
std::vector<TreeNodeIndex> messageNodes(OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                                        int src, int prevMask, std::span<const IBox> receivers, float invThetaEff,
                                        T tol, const Box<T>& box)
{
    auto cover = coverNodes(tree, assignment, src, prevMask);

    // descend while the node fails for some receiver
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

/*! @brief send, receive and compute lists of one rank, grouped by phase
 *
 * Phase 0 is the local upsweep, phase 1 the node block and phase t + 1 network round t.
 */
template<class Exec>
struct SweepLists
{
    template<class T>
    using AccVector = std::conditional_t<execution::HaveGpu<Exec>{}, DeviceVector<T>, std::vector<T>>;

    std::vector<int>           sendPeers, recvPeers; // peer rank of each message, all phases
    std::vector<TreeNodeIndex> sendDispl, recvDispl; // range of each message in sendIdx or recvIdx, numMsgs + 1 entries
    std::vector<TreeNodeIndex> sendOffsets, recvOffsets; // first message of each phase, numPhases + 1 entries
    AccVector<TreeNodeIndex>   sendIdx, recvIdx;         // node indices of all messages
    std::vector<TreeNodeIndex> computeOffsets;           // first compute node of each phase, numPhases + 1 entries
    AccVector<TreeNodeIndex>   computeIdx;               // parents computed at the end of each phase
    AccVector<int>             getPeerIdx; // node peer position of each node of the node block, aligned with recvIdx
};

/*! @brief node relay lists of myRank, requires P a power of two
 *
 * Phase 0 is the local upsweep, phase 1 the node block (round 0) and phase t + 1 network round t.
 *
 * @param[in] masks      rank bits known after each round, the first one is nodeMask(nodePeers, myRank)
 * @param[in] nodePeers  ranks of the node of myRank, ascending
 */
template<class Exec, class KeyType, class T>
SweepLists<Exec> createSweepLists(OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                                  std::span<const int> masks, std::span<const int> nodePeers, float invThetaEff, T tol,
                                  const Box<T>& box, int myRank)
{
    // tree nodes cover aligned blocks of ranks only with a power of two of equal SFC segments
    int  numRanks = assignment.numRanks();
    bool equal    = std::has_single_bit(unsigned(numRanks));
    for (int r = 0; r < numRanks; ++r)
    {
        equal = equal && assignment[r] == KeyType(r) * (nodeRange<KeyType>(0) / KeyType(numRanks));
    }
    if (!equal) { throw std::runtime_error("the sweep needs a power of two of ranks with equal SFC segments"); }
    int numPeers = nodePeers.size();
    int myPos    = int(std::ranges::lower_bound(nodePeers, myRank) - nodePeers.begin());

    SweepLists<Exec> lists;
    lists.sendOffsets = lists.recvOffsets = lists.computeOffsets = lists.sendDispl = lists.recvDispl = {0};

    // the index arrays are built on the host and uploaded once at the end
    std::vector<TreeNodeIndex> sendIdx, recvIdx, computeIdx;
    std::vector<int>           getPeerIdx;

    // phase 0 is the local upsweep
    computeIdx =
        computeNodes(tree, assignment, masks, -1, myRank, receiverBoxes(assignment, myRank, 0), invThetaEff, tol, box);
    lists.sendOffsets.push_back(0);
    lists.recvOffsets.push_back(0);
    lists.computeOffsets.push_back(computeIdx.size());

    // round 0 is the node block, the node peers load its nodes directly, so it has receive lists only
    for (int t = 0; t < int(masks.size()); ++t)
    {
        // partners differ from myRank only in the new bits of this round
        int  prevMask    = t > 0 ? masks[t - 1] : 0;
        int  fresh       = masks[t] & ~prevMask;
        int  recvMask    = masks[t] & ~masks[0];
        auto myReceivers = receiverBoxes(assignment, myRank, recvMask);

        // node peer p handles the partners p, p + numPeers, ... and puts the received nodes into all node peers.
        // Partners have the same node position since they differ only outside the node mask.
        int k = 0;
        for (unsigned j = fresh & -fresh; j != 0; j = (j - fresh) & fresh)
        {
            if (t > 0 && k++ % numPeers != myPos) { continue; }
            int peer = myRank ^ int(j);
            if (t > 0)
            {
                auto sendNodes = messageNodes(tree, assignment, myRank, prevMask,
                                              receiverBoxes(assignment, peer, recvMask), invThetaEff, tol, box);
                if (!sendNodes.empty())
                {
                    lists.sendPeers.push_back(peer);
                    sendIdx.insert(sendIdx.end(), sendNodes.begin(), sendNodes.end());
                    lists.sendDispl.push_back(sendIdx.size());
                }
            }
            auto recvNodes = messageNodes(tree, assignment, peer, prevMask, myReceivers, invThetaEff, tol, box);
            if (!recvNodes.empty())
            {
                lists.recvPeers.push_back(peer);
                recvIdx.insert(recvIdx.end(), recvNodes.begin(), recvNodes.end());
                lists.recvDispl.push_back(recvIdx.size());
                if (t == 0)
                {
                    int peerPos = int(std::ranges::lower_bound(nodePeers, peer) - nodePeers.begin());
                    getPeerIdx.insert(getPeerIdx.end(), recvNodes.size(), peerPos);
                }
            }
        }
        lists.sendOffsets.push_back(lists.sendPeers.size());
        lists.recvOffsets.push_back(lists.recvPeers.size());

        auto parents = computeNodes(tree, assignment, masks, t, myRank, myReceivers, invThetaEff, tol, box);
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
 * @param[in]    lists         index arrays and message lists from createSweepLists
 * @param[inout] globQ         values of all global nodes, own leaves set by the caller
 * @param[in]    upsweepNodes  upsweepNodes(nodes, globQ) sets the nodes from their children,
 *                             on GPUs a third argument true syncs with the node peers first
 * @param[inout] node          node peers on GPUs, unused on CPUs
 */
template<class Exec, class Q, class UpsweepNodes>
void globalSweep(Exec exec, const SweepLists<Exec>& lists, std::span<Q> globQ, std::span<Q> sendBuf,
                 std::span<Q> recvBuf, UpsweepNodes&& upsweepNodes, int tag, MPI_Comm comm,
                 NodePeers<Q>* node = nullptr)
{
    std::span<const TreeNodeIndex> sendIdx(lists.sendIdx.data(), lists.sendIdx.size());
    std::span<const TreeNodeIndex> recvIdx(lists.recvIdx.data(), lists.recvIdx.size());
    std::span<const TreeNodeIndex> computeIdx(lists.computeIdx.data(), lists.computeIdx.size());

    int  numPhases = int(lists.sendOffsets.size()) - 1;
    auto parents   = [&](int phase)
    {
        return computeIdx.subspan(lists.computeOffsets[phase],
                                  lists.computeOffsets[phase + 1] - lists.computeOffsets[phase]);
    };

    // post all receives of the network rounds first, one request per message
    TreeNodeIndex            netFirst = lists.recvOffsets[2];
    std::vector<MPI_Request> recvRequests, sendRequests;
    for (std::size_t m = netFirst; m < lists.recvPeers.size(); ++m)
    {
        mpiRecvAsync(recvBuf.data() + lists.recvDispl[m], lists.recvDispl[m + 1] - lists.recvDispl[m],
                     lists.recvPeers[m], tag, recvRequests, comm);
    }

    upsweepNodes(parents(0), globQ.data());

    // The get waits until the node peers have finished their local upsweep. It reads their ranges, which later puts
    // do not touch, so it needs no second sync. The node block messages come first in recvIdx.
    if constexpr (execution::HaveGpu<Exec>{})
    {
        getNodePeers(exec, *node, recvIdx.data(), lists.getPeerIdx.data(), TreeNodeIndex(lists.getPeerIdx.size()),
                     globQ.data());
    }
    upsweepNodes(parents(1), globQ.data());
    // without network rounds no later sync keeps the peers from starting the next sweep while this rank still reads
    if constexpr (execution::HaveGpu<Exec>{})
    {
        if (numPhases == 2) { syncNodePeers(exec, *node); }
    }

    for (int phase = 2; phase < numPhases; ++phase)
    {
        // the messages of a phase are contiguous, so one gather and one scatter per phase
        TreeNodeIndex sendFirst = lists.sendOffsets[phase], sendLast = lists.sendOffsets[phase + 1];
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

        TreeNodeIndex recvFirst = lists.recvOffsets[phase], recvLast = lists.recvOffsets[phase + 1];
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
            else { scatter(exec, recvIdx.subspan(first, count), recvBuf.data() + first, globQ.data()); }
        }

        // wait until the node peers have put their bundles into this rank
        if constexpr (execution::HaveGpu<Exec>{}) { upsweepNodes(parents(phase), globQ.data(), true); }
        else { upsweepNodes(parents(phase), globQ.data()); }
    }

    // the last scatter must finish before the next sweep receives into recvBuf
    if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
    MPI_Waitall(int(sendRequests.size()), sendRequests.data(), MPI_STATUSES_IGNORE);
}

} // namespace global_sweep
