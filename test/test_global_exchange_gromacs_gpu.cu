#include <bit>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "cstone/cuda/stream_holder.cuh"
#include "cstone/util/array.hpp"

#include "region_exchange_gpu.cuh"
#include "test_global_exchange_gromacs.hpp"

namespace
{
using Q = util::array<double, 98>;
using cstone::TreeNodeIndex;

constexpr int numComponents = Q{}.size();
constexpr int numThreads    = std::bit_ceil(unsigned(numComponents));

// Sums one component of the children of a node, the lanes are the components.
struct SumParentsNode
{
    static constexpr int numLanes = numComponents;

    const TreeNodeIndex* childOffsets;

    __device__ void operator()(TreeNodeIndex node, int component, Q* quantities) const
    {
        TreeNodeIndex firstChild = childOffsets[node];
        if (firstChild == 0) { return; }

        double sum = 0;
        for (int child = 0; child < 8; ++child)
        {
            sum += quantities[firstChild + child][component];
        }
        quantities[node][component] = sum;
    }
};

// Each block sums the children of node first + blockIdx.x, or of nodes[blockIdx.x] if nodes is given, one thread per
// component.
__global__ void sumParents(TreeNodeIndex first, const TreeNodeIndex* nodes, const TreeNodeIndex* childOffsets,
                           Q* quantities)
{
    if (threadIdx.x >= numComponents) { return; }
    SumParentsNode{childOffsets}(nodes ? nodes[blockIdx.x] : first + blockIdx.x, threadIdx.x, quantities);
}
} // namespace

int main(int argc, char** argv)
{
    using Key = unsigned;
    using Q   = util::array<double, 98>;
    using cstone::TreeNodeIndex;

    MPI_Init(&argc, &argv);
    int myRank, numRanks;
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);
    cstone::gpuAwareMpiEnabled = true;

    // every node is its own NVSHMEM job, the PE numbers are the ranks of the node
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, myRank, MPI_INFO_NULL, &nodeComm);
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_mpi_comm_args(&nodeComm, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);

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

        auto upsweepFunction =
            [exec](std::span<const TreeNodeIndex> levelOffset, const TreeNodeIndex* childOffsets, Q* quantities)
        {
            for (int level = int(levelOffset.size()) - 2; level >= 0; --level)
            {
                auto numNodes = levelOffset[level + 1] - levelOffset[level];
                if (numNodes > 0)
                {
                    sumParents<<<numNodes, numThreads, 0, exec>>>(levelOffset[level], nullptr, childOffsets,
                                                                  quantities);
                    checkGpuErrors(cudaGetLastError());
                }
            }
        };
        auto upsweepNodes =
            [exec, childOffsets = gOctreeAccView.childOffsets](std::span<const TreeNodeIndex> nodes, Q* quantities)
        {
            if (nodes.empty()) { return; }
            sumParents<<<nodes.size(), numThreads, 0, exec>>>(0, nodes.data(), childOffsets, quantities);
            checkGpuErrors(cudaGetLastError());
        };
        global_sweep::RegionExchangeGpu<Q, SumParentsNode> regionExchange(gOctreeView.numNodes, MPI_COMM_WORLD,
                                                                          {gOctreeAccView.childOffsets});
        status = global_sweep::testGlobalExchange<cstone::DeviceVector, Q>(exec, gOctreeView, gOctreeAccView,
                                                                           assignment, upsweepFunction, upsweepNodes,
                                                                           regionExchange, steps, MPI_COMM_WORLD);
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
