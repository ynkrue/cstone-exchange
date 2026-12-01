/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief CPU driver of the global sweep test
 */

#include "global_exchange.hpp"

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, numRanks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);
    auto upsweepFunction = [](std::span<const TreeNodeIndex> ranges, const TreeNodeIndex* children, Q* q)
    { cstone::upsweep(ranges, children, q, cstone::SumCombination<Q>{}); };
    auto upsweepNodes = [](std::span<const TreeNodeIndex> nodes, const TreeNodeIndex* children, Q* q)
    {
        for (TreeNodeIndex n : nodes)
        {
            q[n] = cstone::SumCombination<Q>{}(n, children[n], q);
        }
    };
    std::vector<Q> hostQ;
    auto           allocGlobQ = [&](std::size_t numNodes)
    {
        hostQ.assign(numNodes, Q{});
        return hostQ.data();
    };
    int steps  = argc > 1 ? std::atoi(argv[1]) : 10;
    int status = testGlobalExchange<std::vector>(execution::cpu, upsweepFunction, upsweepNodes, allocGlobQ, rank,
                                                 numRanks, steps);
    MPI_Finalize();
    return status;
}
