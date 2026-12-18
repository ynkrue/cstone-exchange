#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "test_global_exchange_sphexa.hpp"

int main(int argc, char** argv)
{
    using Key    = std::uint64_t;
    using Center = cstone::SourceCenterType<double>;
    using cstone::TreeNodeIndex;

    MPI_Init(&argc, &argv);
    int myRank, numRanks;
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    const int         steps       = argc > 1 ? std::atoi(argv[1]) : 10;
    const std::size_t keysPerRank = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : std::size_t(1) << 16;
    const unsigned    bucketSize  = global_sweep::sphexaBucketSize(keysPerRank);
    int               status      = EXIT_FAILURE;
    try
    {
        std::vector<Key> globalLeaves;
        auto             assignment = global_sweep::makeIrregularTree(numRanks, keysPerRank, bucketSize, globalLeaves);
        cstone::OctreeData<Key, cstone::execution::Cpu> gOctree;
        gOctree.resize(cstone::nNodes(globalLeaves));
        cstone::updateInternalTree<Key>(globalLeaves, gOctree.data());

        auto gOctreeView   = gOctree.cdata();
        gOctreeView.leaves = globalLeaves.data();

        auto upsweepCenters =
            [](std::span<const TreeNodeIndex> levelRange, const TreeNodeIndex* childOffsets, Center* centers)
        { cstone::upsweep(levelRange, childOffsets, centers, cstone::CombineSourceCenter<double>{}); };
        auto upsweepCenterNodes =
            [childOffsets = gOctreeView.childOffsets](std::span<const TreeNodeIndex> nodes, Center* centers)
        {
            for (TreeNodeIndex node : nodes)
            {
                centers[node] = cstone::CombineSourceCenter<double>{}(node, childOffsets[node], centers);
            }
        };
        status = global_sweep::testGlobalExchangeSphexa<std::vector>(cstone::execution::cpu, gOctreeView, gOctreeView,
                                                                     assignment, bucketSize, upsweepCenters,
                                                                     upsweepCenterNodes, steps, MPI_COMM_WORLD);
    }
    catch (const std::logic_error& error)
    {
        if (myRank == 0) { std::fprintf(stderr, "%s\n", error.what()); }
    }
    MPI_Finalize();
    return status;
}
