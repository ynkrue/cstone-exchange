#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "test_global_exchange_sphexa.hpp"

int main(int argc, char** argv)
{
    using Key = std::uint64_t;

    MPI_Init(&argc, &argv);
    int myRank, numRanks;
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    const int         steps      = argc > 1 ? std::atoi(argv[1]) : 10;
    const std::size_t numKeys    = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : std::size_t(1) << 20;
    const unsigned    bucketSize = argc > 3 ? unsigned(std::atoi(argv[3])) : 1024;
    int               status     = EXIT_FAILURE;
    try
    {
        std::vector<Key> globalLeaves;
        auto             assignment = global_sweep::makeIrregularTree(numRanks, numKeys, bucketSize, globalLeaves);
        cstone::OctreeData<Key, cstone::execution::Cpu> gOctree;
        gOctree.resize(cstone::nNodes(globalLeaves));
        cstone::updateInternalTree<Key>(globalLeaves, gOctree.data());

        auto gOctreeView   = gOctree.cdata();
        gOctreeView.leaves = globalLeaves.data();

        status = global_sweep::testGlobalExchangeSphexa<Key>(gOctreeView, assignment, steps, MPI_COMM_WORLD);
    }
    catch (const std::logic_error& error)
    {
        if (myRank == 0) { std::fprintf(stderr, "%s\n", error.what()); }
    }
    MPI_Finalize();
    return status;
}
