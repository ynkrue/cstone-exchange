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
        IBox bound = sfcIBox(sfcKey(keys[0]), sfcKey(keys[1]));
        rb.boxes.push_back(bound);
        for (std::size_t i = 0; i + 1 < keys.size(); ++i)
        {
            IBox b = sfcIBox(sfcKey(keys[i]), sfcKey(keys[i + 1]));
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

/*! @brief true if mac, a center and squared radius scaled by macScale, fails for a span node of rank r
 *
 * A mac that passes the bounding box passes every span node inside it.
 */
template<class T>
bool macFails(Vec4<T> mac, const RankBoxes<T>& rb, int r, T macScale, const Box<T>& box)
{
    T    macSq = mac[3] * macScale;
    auto fails = [&](TreeNodeIndex k) { return evaluateMacPbc(makeVec3(mac), macSq, rb.centers[k], rb.sizes[k], box); };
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
           const RankBoxes<T>& rb, int rank, int low, T tol, const Box<T>& box)
{
    KeyType prefix    = tree.prefixes[i];
    Vec4<T> parentMac = macCenters[tree.parents[(i - 1) / 8]];
    IBox    nodeBox   = sfcIBox(sfcKey(decodePlaceholderBit(prefix)), decodePrefixLength(prefix) / 3);
    auto    overlaps  = [&](const IBox& t) { return overlap<KeyType>(nodeBox, t); };

    int numRanks = int(rb.offsets.size()) - 1;
    for (int r = rank & ((1 << low) - 1); r < numRanks; r += 1 << low)
    {
        TreeNodeIndex first = rb.offsets[r], last = rb.offsets[r + 1];
        if (overlaps(rb.boxes[first]) && std::any_of(rb.boxes.begin() + first + 1, rb.boxes.begin() + last, overlaps))
        {
            continue;
        }
        if (!macFails(parentMac, rb, r, T(1) + tol, box)) { continue; }
        if (isLeaf || !macFails(macCenters[i], rb, r, T(1) - tol, box)) { return true; }
    }
    return false;
}

//! @brief true if a receiver needs node parent or one of its ancestors, so the rank computes the parent
template<class KeyType, class T>
bool computesParent(OctreeView<const KeyType> tree, TreeNodeIndex parent, std::span<const Vec4<T>> macCenters,
                    const RankBoxes<T>& rb, int rank, int low, T tol, const Box<T>& box)
{
    for (TreeNodeIndex ancestor = parent; ancestor != 0; ancestor = tree.parents[(ancestor - 1) / 8])
    {
        if (needs(tree, ancestor, false, macCenters, rb, rank, low, tol, box)) { return true; }
    }
    return false;
}

/*! @brief nodes src sends to dst in a round, sorted and unique
 *
 * The nodes of the cover of src needed by the receivers, which are the ranks behind dst, plus the cover if dst
 * computes the common parent. The cover is the span nodes of the 2^first ranks that src knows, its leaves in the first
 * round.
 */
template<class KeyType, class T>
std::vector<TreeNodeIndex> messageNodes(OctreeView<const KeyType> tree, const SfcAssignment<KeyType>& assignment,
                                        int src, int first, std::span<const Vec4<T>> macCenters,
                                        const RankBoxes<T>& rb, int dst, int low, bool dstComputesParent, T tol,
                                        const Box<T>& box)
{
    int                        mask = (1 << first) - 1;
    std::vector<KeyType>       keys;
    spanKeys(assignment[src & ~mask], assignment[(src | mask) + 1], keys);
    std::vector<TreeNodeIndex> cover;
    for (std::size_t i = 0; i + 1 < keys.size(); ++i)
    {
        cover.push_back(locateNode(keys[i], keys[i + 1], tree.prefixes, tree.levelRange));
    }

    // descend while the node fails for some rank behind dst
    std::vector<TreeNodeIndex> nodes, stack = cover;
    while (!stack.empty())
    {
        TreeNodeIndex i = stack.back();
        stack.pop_back();
        bool isLeaf = tree.childOffsets[i] == 0;
        if (needs(tree, i, isLeaf, macCenters, rb, dst, low, tol, box)) { nodes.push_back(i); }
        bool descend = false;
        for (int r = dst & ((1 << low) - 1); !isLeaf && !descend && r < int(rb.offsets.size()) - 1; r += 1 << low)
        {
            descend = macFails(macCenters[i], rb, r, T(1) + tol, box);
        }
        if (descend)
        {
            for (int c = 0; c < 8; ++c)
            {
                stack.push_back(tree.childOffsets[i] + c);
            }
        }
    }

    if (dstComputesParent) { nodes.insert(nodes.end(), cover.begin(), cover.end()); }

    std::sort(nodes.begin(), nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    return nodes;
}

template<class Exec>
struct SweepLists
{
    std::vector<int>                   sendPeers, recvPeers;
    std::vector<cstone::TreeNodeIndex> sendDispl, recvDispl;
    std::vector<cstone::TreeNodeIndex> sendOffsets, recvOffsets;
    std::vector<cstone::TreeNodeIndex> sendIdx, recvIdx;
    std::vector<cstone::TreeNodeIndex> computeOffsets, computeIdx;
};

//! @brief relay shuffle lists of myRank, requires P a power of two and 1, 2 or 4 leaves per rank
template<class Exec, class KeyType, class T>
SweepLists<Exec> createSweepLists(Exec, OctreeView<const KeyType> gOctree, const SfcAssignment<KeyType>& assignment,
                                  std::span<const Vec4<T>> macCenters, const Box<T>& box, T tol, int myRank)
{
    const auto offsets       = assignment.treeOffsetsConst();
    int        leavesPerRank = offsets[myRank + 1] - offsets[myRank];
    int        numBits       = std::countr_zero(unsigned(assignment.numRanks()));
    assert(std::has_single_bit(unsigned(assignment.numRanks())) &&
           (leavesPerRank == 1 || leavesPerRank == 2 || leavesPerRank == 4));

    const auto rb = rankBoxes(assignment, box);

    SweepLists<Exec> lists;
    lists.sendOffsets = lists.recvOffsets = lists.computeOffsets = lists.sendDispl = lists.recvDispl = {0};

    // Partners of a round differ from myRank only in rank bits [first, low). 3 bits per round (radix 8) is the time
    // optimum of the rank relay in the LogGP model and coincides with one tree level per round (model.md Prop. 2).
    int first = 0, low = 3 - std::countr_zero(unsigned(leavesPerRank));
    for (; first < numBits; first = low, low = std::min(low + 3, numBits))
    {
        int mask  = (1 << low) - 1;
        int group = mask & ~((1 << first) - 1);
        int base  = myRank & ~group;

        // node of the 2^low ranks that agree with myRank above the low bits, myRank computes it with them
        KeyType parent = encodePlaceholderBit2K(assignment[myRank & ~mask], assignment[(myRank | mask) + 1]);
        TreeNodeIndex parentIdx = locateNode(parent, gOctree.prefixes, gOctree.levelRange);

        bool myParent = computesParent(gOctree, parentIdx, macCenters, rb, myRank, low, tol, box);

        std::vector<int> peers;
        for (int peer = base; peer <= (base | group); peer += 1 << first)
        {
            if (peer != myRank) { peers.push_back(peer); }
        }

        // peers are independent, the lists are appended in peer order afterwards
        std::vector<std::vector<TreeNodeIndex>> sendNodes(peers.size()), recvNodes(peers.size());
#pragma omp parallel for schedule(static) num_threads(std::max(1, std::min(int(peers.size()), omp_get_max_threads())))
        for (size_t i = 0; i < peers.size(); ++i)
        {
            int  peer       = peers[i];
            bool peerParent = computesParent(gOctree, parentIdx, macCenters, rb, peer, low, tol, box);
            sendNodes[i]    = messageNodes(gOctree, assignment, myRank, first, macCenters, rb, peer, low, peerParent,
                                           tol, box);
            recvNodes[i]    = messageNodes(gOctree, assignment, peer, first, macCenters, rb, myRank, low, myParent,
                                           tol, box);
        }

        for (size_t i = 0; i < peers.size(); ++i)
        {
            if (!sendNodes[i].empty())
            {
                lists.sendPeers.push_back(peers[i]);
                lists.sendIdx.insert(lists.sendIdx.end(), sendNodes[i].begin(), sendNodes[i].end());
                lists.sendDispl.push_back(lists.sendIdx.size());
            }
            if (!recvNodes[i].empty())
            {
                lists.recvPeers.push_back(peers[i]);
                lists.recvIdx.insert(lists.recvIdx.end(), recvNodes[i].begin(), recvNodes[i].end());
                lists.recvDispl.push_back(lists.recvIdx.size());
            }
        }
        lists.sendOffsets.push_back(lists.sendPeers.size());
        lists.recvOffsets.push_back(lists.recvPeers.size());

        if (myParent) { lists.computeIdx.push_back(parentIdx); }
        lists.computeOffsets.push_back(lists.computeIdx.size());
    }
    return lists;
}

/*! @brief exchange the needed nodes of this rank round by round and compute the parents in between
 *
 * @param[inout] globQ           values of all global nodes, own leaves set by the caller
 * @param[in]    upsweepNodes    upsweepNodes(nodes, globQ) sets nodes from their children
 */
template<class Exec, class Q, class UpsweepNodes>
void globalSweep(Exec exec, const SweepLists<Exec>& lists, std::span<const TreeNodeIndex> sendIdx,
                 std::span<const TreeNodeIndex> recvIdx, std::span<Q> globQ, std::span<Q> sendBuf, std::span<Q> recvBuf,
                 UpsweepNodes&& upsweepNodes, int tag, MPI_Comm comm)
{
    std::span<const TreeNodeIndex> computeIdx(lists.computeIdx);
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
