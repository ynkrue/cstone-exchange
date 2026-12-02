#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "cstone/util/array.hpp"

#include "gromacs_fixture.hpp"
#include "test_global_exchange.hpp"

int main(int argc, char** argv)
{
    using Key = unsigned;
    using Q   = util::array<double, 98>;
    using cstone::TreeNodeIndex;

    MPI_Init(&argc, &argv);
    int myRank, numRanks;
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    
    const int steps  = argc > 1 ? std::atoi(argv[1]) : 10;
    int       status = EXIT_FAILURE;
    try
    {
        std::vector<Key> globalLeaves;
        auto             assignment = global_sweep::makeEqualSegmentTree(numRanks, globalLeaves);
        cstone::OctreeData<Key, cstone::execution::Cpu> gOctree;
        gOctree.resize(cstone::nNodes(globalLeaves));
        cstone::updateInternalTree<Key>(globalLeaves, gOctree.data());
        
        auto gOctreeView   = gOctree.cdata();
        gOctreeView.leaves = globalLeaves.data();

        auto upsweepFunction =
            [](std::span<const TreeNodeIndex> levelOffset, const TreeNodeIndex* childOffsets, Q* quantities)
        { cstone::upsweep(levelOffset, childOffsets, quantities, cstone::SumCombination<Q>{}); };
        
        auto upsweepNodes =
            [childOffsets = gOctreeView.childOffsets](std::span<const TreeNodeIndex> nodes, Q* quantities)
        {
            for (TreeNodeIndex node : nodes)
            {
                quantities[node] = cstone::SumCombination<Q>{}(node, childOffsets[node], quantities);
            }
        };
        status = global_sweep::testGlobalExchange<std::vector, Q>(cstone::execution::cpu, gOctreeView, gOctreeView,
                                                                  assignment, upsweepFunction, upsweepNodes, steps,
                                                                  MPI_COMM_WORLD);
    }
    catch (const std::logic_error& error)
    {
        if (myRank == 0) { std::fprintf(stderr, "%s\n", error.what()); }
    }
    MPI_Finalize();
    return status;
}
