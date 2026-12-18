#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "cstone/cuda/stream_holder.cuh"
#include "cstone/focus/source_center_gpu.h"
#include "cstone/primitives/math.hpp"

#include "region_exchange_gpu.cuh"
#include "test_global_exchange_sphexa.hpp"

namespace
{
using Center = cstone::SourceCenterType<double>;
using cstone::TreeNodeIndex;

constexpr int numThreads = 256;

// Combines the center of a node from its children, one lane per node.
struct CombineCenterNode
{
    static constexpr int numLanes = 1;

    const TreeNodeIndex* childOffsets;

    __device__ void operator()(TreeNodeIndex node, int, Center* centers) const
    { centers[node] = cstone::CombineSourceCenter<double>{}(node, childOffsets[node], centers); }
};

// Same as upsweepCentersKernel of cstone, for the nodes of an index list.
__global__ void upsweepCenterNodesKernel(const TreeNodeIndex* nodes, TreeNodeIndex numNodes,
                                         const TreeNodeIndex* childOffsets, Center* centers)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numNodes) return;

    CombineCenterNode{childOffsets}(nodes[i], 0, centers);
}

} // namespace

int main(int argc, char** argv)
{
    using Key    = std::uint64_t;
    using Center = cstone::SourceCenterType<double>;
    using cstone::TreeNodeIndex;

    MPI_Init(&argc, &argv);
    int myRank, numRanks;
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    // every node is its own NVSHMEM job, the PE numbers are the ranks of the node
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, myRank, MPI_INFO_NULL, &nodeComm);
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_mpi_comm_args(&nodeComm, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);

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

        cstone::StreamHolder                            stream;
        auto                                            exec = stream.exec();
        cstone::OctreeData<Key, cstone::execution::Gpu> gOctreeAcc;
        gOctreeAcc.resize(gOctree.numLeafNodes);
        gOctreeAcc.prefixes       = gOctree.prefixes;
        gOctreeAcc.childOffsets   = gOctree.childOffsets;
        gOctreeAcc.parents        = gOctree.parents;
        gOctreeAcc.levelRange     = gOctree.levelRange;
        gOctreeAcc.d_levelRange   = gOctree.d_levelRange;
        gOctreeAcc.internalToLeaf = gOctree.internalToLeaf;
        gOctreeAcc.leafToInternal = gOctree.leafToInternal;
        auto gOctreeAccView       = gOctreeAcc.cdata();

        auto upsweepCenters =
            [exec](std::span<const TreeNodeIndex> levelRange, const TreeNodeIndex* childOffsets, Center* centers)
        { cstone::upsweepCentersGpu(exec, int(levelRange.size()) - 1, levelRange.data(), childOffsets, centers); };
        auto upsweepCenterNodes =
            [exec, childOffsets = gOctreeAccView.childOffsets](std::span<const TreeNodeIndex> nodes, Center* centers)
        {
            if (nodes.empty()) { return; }
            upsweepCenterNodesKernel<<<cstone::iceil(nodes.size(), numThreads), numThreads, 0, exec>>>(
                nodes.data(), nodes.size(), childOffsets, centers);
            checkGpuErrors(cudaGetLastError());
        };
        global_sweep::RegionExchangeGpu<Center, CombineCenterNode> centerExchange(gOctreeView.numNodes, MPI_COMM_WORLD,
                                                                                  {gOctreeAccView.childOffsets});
        status = global_sweep::testGlobalExchangeSphexa<cstone::DeviceVector>(
            exec, gOctreeView, gOctreeAccView, assignment, bucketSize, upsweepCenters, upsweepCenterNodes,
            centerExchange, steps, MPI_COMM_WORLD);
    }
    catch (const std::logic_error& error)
    {
        if (myRank == 0) { std::fprintf(stderr, "%s\n", error.what()); }
    }
    nvshmem_finalize();
    MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return status;
}
