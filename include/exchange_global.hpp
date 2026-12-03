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
#include <cassert>
#include <span>
#include <type_traits>
#include <vector>
#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cstone/cuda/cuda_utils.hpp"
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

/*! @brief keys of the nodes that span the key range [a, b), followed by b, written into keys */
template<class KeyType>
void spanKeys(KeyType a, KeyType b, std::vector<KeyType>& keys)
{
    keys.resize(spanSfcRange(a, b) + 1);
    spanSfcRange(a, b, keys.data());
    keys.back() = b;
}

/*! @brief integer box of the node with start key and level
 *
 * The sphexa fork takes the box axes, needed for boxes that are not cubes. The gromacs fork has cube boxes only.
 */
template<class KeyType, class T>
IBox nodeIBox(KeyType start, unsigned level, const Box<T>& box)
{
    if constexpr (requires { box.getBoxDimBits(0u); })
    {
        return sfcIBox(sfcKey(start), level, box.getBoxDimBits(maxTreeLevel<KeyType>{}));
    }
    else { return sfcIBox(sfcKey(start), level); }
}

/*! @brief boxes of the span nodes of all ranks, those of rank r in [offsets[r], offsets[r+1])
 *
 * The first box of a rank bounds the others. Most tests are settled by it alone.
 */
template<class T>
struct RankBoxes
{
    std::vector<IBox>          boxes;
    std::vector<Vec3<T>>       centers, sizes;
    std::vector<TreeNodeIndex> offsets;
};

//! @brief span node boxes of all ranks, each rank led by its bounding box
template<class KeyType, class T>
RankBoxes<T> rankBoxes(const SfcAssignment<KeyType>& assignment, const Box<T>& box)
{
    RankBoxes<T>         rb;
    std::vector<KeyType> keys;
    rb.offsets.push_back(0);
    for (int r = 0; r < assignment.numRanks(); ++r)
    {
        spanKeys(assignment[r], assignment[r + 1], keys);
        // slot of the bounding box, set after the span boxes
        IBox bound = nodeIBox(keys[0], treeLevel(keys[1] - keys[0]), box);
        rb.boxes.push_back(bound);
        for (std::size_t i = 0; i + 1 < keys.size(); ++i)
        {
            IBox b = nodeIBox(keys[i], treeLevel(keys[i + 1] - keys[i]), box);
            bound  = IBox(std::min(bound.xmin(), b.xmin()), std::max(bound.xmax(), b.xmax()),
                          std::min(bound.ymin(), b.ymin()), std::max(bound.ymax(), b.ymax()),
                          std::min(bound.zmin(), b.zmin()), std::max(bound.zmax(), b.zmax()));
            rb.boxes.push_back(b);
        }
        rb.boxes[rb.offsets.back()] = bound;
        rb.offsets.push_back(rb.boxes.size());
    }
    for (const IBox& b : rb.boxes)
    {
        auto [center, size] = centerAndSize<KeyType>(b, box);
        rb.centers.push_back(center);
        rb.sizes.push_back(size);
    }
    return rb;
}

/*! @brief true if mac, a center and squared radius, fails for a span node of rank r
 *
 * A mac that passes the bounding box passes every span node inside it.
 */
template<class T>
bool macFails(Vec4<T> mac, const RankBoxes<T>& rb, int r, const Box<T>& box)
{
    auto fails = [&](TreeNodeIndex k)
    { return evaluateMacPbc(makeVec3(mac), mac[3], rb.centers[k], rb.sizes[k], box); };
    TreeNodeIndex first = rb.offsets[r];
    if (!fails(first)) { return false; }
    for (TreeNodeIndex k = first + 1; k < rb.offsets[r + 1]; ++k)
    {
        if (fails(k)) { return true; }
    }
    return false;
}

/*! @brief true if some receiver needs node i
 *
 * The receivers are the ranks r with r equal to rank in the low bits, rank included. A receiver does not overlap the
 * node, the parent of the node fails the MAC for it and the node passes or is a leaf.
 */
template<class KeyType, class T>
bool needs(OctreeView<const KeyType> tree, TreeNodeIndex i, bool isLeaf, std::span<const Vec4<T>> macCenters,
           const RankBoxes<T>& rb, int rank, int low, const Box<T>& box)
{
    KeyType prefix    = tree.prefixes[i];
    Vec4<T> parentMac = macCenters[tree.parents[(i - 1) / 8]];
    IBox    nodeBox   = nodeIBox(decodePlaceholderBit(prefix), decodePrefixLength(prefix) / 3, box);
    auto    overlaps  = [&](const IBox& t) { return overlap<KeyType>(nodeBox, t); };

    int numRanks = int(rb.offsets.size()) - 1;
    for (int r = rank & ((1 << low) - 1); r < numRanks; r += 1 << low)
    {
        TreeNodeIndex first = rb.offsets[r], last = rb.offsets[r + 1];
        if (overlaps(rb.boxes[first]) && std::any_of(rb.boxes.begin() + first + 1, rb.boxes.begin() + last, overlaps))
        {
            continue;
        }
        if (!macFails(parentMac, rb, r, box)) { continue; }
        if (isLeaf || !macFails(macCenters[i], rb, r, box)) { return true; }
    }
    return false;
}

//! @brief true if a receiver needs node parent or one of its ancestors, so the rank computes the parent
template<class KeyType, class T>
bool computesParent(OctreeView<const KeyType> tree, TreeNodeIndex parent, std::span<const Vec4<T>> macCenters,
                    const RankBoxes<T>& rb, int rank, int low, const Box<T>& box)
{
    for (TreeNodeIndex ancestor = parent; ancestor != 0; ancestor = tree.parents[(ancestor - 1) / 8])
    {
        if (needs(tree, ancestor, false, macCenters, rb, rank, low, box)) { return true; }
    }
    return false;
}

/*! @brief nodes src sends to dst in a round, sorted and unique
 *
 * The known range of src is the key range of the 2^first ranks it knows. Src sends the nodes of its known range that
 * the receivers of dst need, and the span nodes of its known range whose parent dst computes in this or a later round.
 */
template<class KeyType, class T>
std::vector<TreeNodeIndex> messageNodes(OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                                        int src, int first, std::span<const Vec4<T>> macCenters, const RankBoxes<T>& rb,
                                        int dst, int low, const Box<T>& box)
{
    int                  mask = (1 << first) - 1;
    std::vector<KeyType> keys;
    spanKeys(assignment[src & ~mask], assignment[(src | mask) + 1], keys);
    std::vector<TreeNodeIndex> spanNodes;
    for (std::size_t i = 0; i + 1 < keys.size(); ++i)
    {
        spanNodes.push_back(locateNode(keys[i], keys[i + 1], tree.prefixes, tree.levelRange));
    }

    // descend while the node fails for some rank behind dst
    std::vector<TreeNodeIndex> nodes, stack = spanNodes;
    while (!stack.empty())
    {
        TreeNodeIndex i = stack.back();
        stack.pop_back();
        bool isLeaf = tree.childOffsets[i] == 0;
        if (needs(tree, i, isLeaf, macCenters, rb, dst, low, box)) { nodes.push_back(i); }
        bool descend = false;
        for (int r = dst & ((1 << low) - 1); !isLeaf && !descend && r < int(rb.offsets.size()) - 1; r += 1 << low)
        {
            descend = macFails(macCenters[i], rb, r, box);
        }
        if (descend)
        {
            for (int c = 0; c < 8; ++c)
            {
                stack.push_back(tree.childOffsets[i] + c);
            }
        }
    }

    for (TreeNodeIndex c : spanNodes)
    {
        if (computesParent(tree, tree.parents[(c - 1) / 8], macCenters, rb, dst, low, box)) { nodes.push_back(c); }
    }

    std::sort(nodes.begin(), nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    return nodes;
}

/*! @brief internal nodes of the key range [lo, hi) that do not lie inside one known range, deepest first
 *
 * The known ranges are given by their boundary keys, none for all internal nodes of the range.
 */
template<class KeyType>
std::vector<TreeNodeIndex> newNodes(OctreeView<const KeyType> tree, KeyType lo, KeyType hi,
                                    std::span<const KeyType> peerBounds)
{
    std::vector<KeyType> keys;
    spanKeys(lo, hi, keys);
    std::vector<TreeNodeIndex> nodes, stack;
    for (std::size_t i = 0; i + 1 < keys.size(); ++i)
    {
        stack.push_back(locateNode(keys[i], keys[i + 1], tree.prefixes, tree.levelRange));
    }
    while (!stack.empty())
    {
        TreeNodeIndex i = stack.back();
        stack.pop_back();
        KeyType start  = decodePlaceholderBit(tree.prefixes[i]);
        KeyType end    = start + nodeRange<KeyType>(decodePrefixLength(tree.prefixes[i]) / 3);
        auto    next   = std::upper_bound(peerBounds.begin(), peerBounds.end(), start);
        bool    inPeer = next != peerBounds.end() && end <= *next;
        if (tree.childOffsets[i] == 0 || inPeer) { continue; }
        nodes.push_back(i);
        for (int c = 0; c < 8; ++c)
        {
            stack.push_back(tree.childOffsets[i] + c);
        }
    }
    // node indices ascend with the level
    std::sort(nodes.rbegin(), nodes.rend());
    return nodes;
}

/*! @brief sweep lists, the node indices on the execution side, counts and offsets on the host
 *
 * Round k has the send, recv and compute list [xOffsets[k], xOffsets[k+1]) of each kind. The sendOffsets and
 * recvOffsets count messages, the computeOffsets count nodes.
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

/*! @brief ends the current round with the deepest level of nodes as compute list
 *
 * Each further level adds a round with empty send and recv lists. The nodes come deepest first.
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

/*! @brief relay shuffle lists of myRank, local rounds first and then the network rounds
 *
 * The send and recv lists are both computed locally, without communication. Requires P a power of two.
 */
template<class Exec, class KeyType, class T>
SweepLists<Exec> createSweepLists(Exec, OctreeView<const KeyType> gOctree, const SfcAssignment<KeyType>& assignment,
                                  std::span<const Vec4<T>> macCenters, const Box<T>& box, int myRank)
{
    int numBits = std::countr_zero(unsigned(assignment.numRanks()));
    assert(std::has_single_bit(unsigned(assignment.numRanks())));

    const auto rb = rankBoxes(assignment, box);

    SweepLists<Exec>           lists;
    std::vector<TreeNodeIndex> sendIdx, recvIdx, computeIdx;
    lists.sendOffsets = lists.recvOffsets = lists.computeOffsets = lists.sendDispl = lists.recvDispl = {0};

    // local rounds, one per level of the own key range
    addRounds(gOctree, newNodes<KeyType>(gOctree, assignment[myRank], assignment[myRank + 1], {}), lists, computeIdx);

    // The peers of a round are all ranks that differ in [first, low), shifted 3 bits per round (radix 8)
    // All ranks start alike from the smallest leaf count, so that with equal counts the first round merges a group
    // into one node. The known range of a rank is then one node.
    auto counts    = assignment.numNodesPerRankConst();
    int  minLeaves = *std::min_element(counts.begin(), counts.begin() + assignment.numRanks());
    int  first = 0, low = std::min(std::clamp(4 - int(std::bit_width(unsigned(minLeaves))), 1, 3), numBits);
    for (; first < numBits; first = low, low = std::min(low + 3, numBits))
    {
        int mask  = (1 << low) - 1;
        int group = mask & ~((1 << first) - 1);
        int base  = myRank & ~group;

        std::vector<KeyType> peerBounds;
        for (int r = myRank & ~mask; r <= (myRank | mask) + 1; r += 1 << first)
        {
            peerBounds.push_back(assignment[r]);
        }
        std::vector<TreeNodeIndex> computeNodes;
        for (TreeNodeIndex i : newNodes<KeyType>(gOctree, peerBounds.front(), peerBounds.back(), peerBounds))
        {
            if (computesParent(gOctree, i, macCenters, rb, myRank, low, box)) { computeNodes.push_back(i); }
        }

        std::vector<int> peers;
        for (int peer = base; peer <= (base | group); peer += 1 << first)
        {
            if (peer != myRank) { peers.push_back(peer); }
        }

        // compute message exchange with all peers, with 7 threads (the most peers of a round) in every round because a
        // changing team size makes OpenMP create threads again
        std::vector<std::vector<TreeNodeIndex>> sendNodes(peers.size()), recvNodes(peers.size());
// #pragma omp parallel for schedule(static) num_threads(std::min(7, omp_get_max_threads()))
        for (size_t i = 0; i < peers.size(); ++i)
        {
            sendNodes[i] = messageNodes(gOctree, assignment, myRank, first, macCenters, rb, peers[i], low, box);
            recvNodes[i] = messageNodes(gOctree, assignment, peers[i], first, macCenters, rb, myRank, low, box);
        }
        for (size_t i = 0; i < peers.size(); ++i)
        {
            if (!sendNodes[i].empty())
            {
                lists.sendPeers.push_back(peers[i]);
                sendIdx.insert(sendIdx.end(), sendNodes[i].begin(), sendNodes[i].end());
                lists.sendDispl.push_back(sendIdx.size());
            }
            if (!recvNodes[i].empty())
            {
                lists.recvPeers.push_back(peers[i]);
                recvIdx.insert(recvIdx.end(), recvNodes[i].begin(), recvNodes[i].end());
                lists.recvDispl.push_back(recvIdx.size());
            }
        }
        addRounds(gOctree, computeNodes, lists, computeIdx);
    }

    // upload on the GPU
    lists.sendIdx    = std::move(sendIdx);
    lists.recvIdx    = std::move(recvIdx);
    lists.computeIdx = std::move(computeIdx);
    return lists;
}

/*! @brief exchange the needed nodes of this rank round by round and compute nodes in between
 *
 * Each round sends its messages, receives its messages and computes its nodes. The local rounds only compute.
 *
 * @param[inout] globQ           values of all global nodes, own leaves set by the caller
 * @param[in]    upsweepNodes    upsweepNodes(nodes, globQ) sets nodes from their children
 */
template<class Exec, class Q, class UpsweepNodes>
void globalSweep(Exec exec, const SweepLists<Exec>& lists, std::span<Q> globQ, std::span<Q> sendBuf,
                 std::span<Q> recvBuf, UpsweepNodes&& upsweepNodes, int tag, MPI_Comm comm)
{
    std::span<const TreeNodeIndex> sendIdx(rawPtr(lists.sendIdx), lists.sendIdx.size());
    std::span<const TreeNodeIndex> recvIdx(rawPtr(lists.recvIdx), lists.recvIdx.size());
    std::span<const TreeNodeIndex> computeIdx(rawPtr(lists.computeIdx), lists.computeIdx.size());
    int                            numRounds = int(lists.sendOffsets.size()) - 1;

    // post all receives first, one request per message
    std::vector<MPI_Request> recvRequests, sendRequests;
    for (std::size_t m = 0; m < lists.recvPeers.size(); ++m)
    {
        mpiRecvAsync(recvBuf.data() + lists.recvDispl[m], lists.recvDispl[m + 1] - lists.recvDispl[m],
                     lists.recvPeers[m], tag, recvRequests, comm);
    }

    for (int round = 0; round < numRounds; ++round)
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
            MPI_Waitall(recvLast - recvFirst, recvRequests.data() + recvFirst, MPI_STATUSES_IGNORE);
            scatter(exec, recvIdx.subspan(first, count), recvBuf.data() + first, globQ.data());
        }

        TreeNodeIndex first = lists.computeOffsets[round];
        TreeNodeIndex count = lists.computeOffsets[round + 1] - first;
        upsweepNodes(computeIdx.subspan(first, count), globQ.data());
    }

    // Finish device access before the next sweep reuses the receive buffer.
    if constexpr (execution::HaveGpu<Exec>{}) { syncGpu(exec); }
    MPI_Waitall(int(sendRequests.size()), sendRequests.data(), MPI_STATUSES_IGNORE);
}

} // namespace global_sweep
