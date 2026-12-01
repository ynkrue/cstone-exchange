#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "cstone/util/array.hpp"

#include "gromacs_fixture.hpp"
#include "global_exchange.hpp"

int main(int argc, char** argv)
{
    using Key = unsigned;
    using Q   = util::array<double, 98>;
    using cstone::TreeNodeIndex;

    MPI_Init(&argc, &argv);
    int rank, numRanks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    auto upsweep = [](std::span<const TreeNodeIndex> ranges, const TreeNodeIndex* children, Q* values)
    { cstone::upsweep(ranges, children, values, cstone::SumCombination<Q>{}); };
    auto upsweepNodes = [](std::span<const TreeNodeIndex> nodes, const TreeNodeIndex* children, Q* values)
    {
        for (TreeNodeIndex node : nodes)
        {
            values[node] = cstone::SumCombination<Q>{}(node, children[node], values);
        }
    };

    const int steps  = argc > 1 ? std::atoi(argv[1]) : 10;
    int       status = EXIT_FAILURE;
    try
    {
        std::vector<Key> leaves;
        auto             assignment = global_sweep::makeEqualSegmentTree(numRanks, leaves);
        cstone::OctreeData<Key, cstone::execution::Cpu> tree;
        tree.resize(cstone::nNodes(leaves));
        cstone::updateInternalTree<Key>(leaves, tree.data());

        status = global_sweep::testGlobalExchange<Q>(cstone::execution::cpu, tree.cdata(), std::span<const Key>(leaves),
                                                     assignment, upsweep, upsweepNodes, steps, MPI_COMM_WORLD);
    }
    catch (const std::logic_error& error)
    {
        if (rank == 0) { std::fprintf(stderr, "%s\n", error.what()); }
    }
    MPI_Finalize();
    return status;
}
