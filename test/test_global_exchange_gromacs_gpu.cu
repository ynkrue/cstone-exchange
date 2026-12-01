#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "cstone/cuda/stream_holder.cuh"
#include "cstone/util/array.hpp"

#include "gromacs_fixture.hpp"
#include "global_exchange.hpp"

namespace
{
using Q = util::array<double, 98>;
using cstone::TreeNodeIndex;

constexpr int numComponents = Q{}.size();

// Each block sums one parent's children, with one thread per component.
__global__ void sumParents(TreeNodeIndex first, const TreeNodeIndex* childOffsets, Q* quantities)
{
    TreeNodeIndex node       = first + blockIdx.x;
    TreeNodeIndex firstChild = childOffsets[node];
    if (firstChild == 0) { return; }

    const double* childQuantities = reinterpret_cast<const double*>(quantities);
    double        sum             = 0;
    for (int child = 0; child < 8; ++child)
    {
        sum += childQuantities[std::size_t(firstChild + child) * numComponents + threadIdx.x];
    }
    reinterpret_cast<double*>(quantities)[std::size_t(node) * numComponents + threadIdx.x] = sum;
}
} // namespace

int main(int argc, char** argv)
{
    using Key = unsigned;

    MPI_Init(&argc, &argv);
    int myRank, numRanks;
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);
    cstone::gpuAwareMpiEnabled = true;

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
                    sumParents<<<numNodes, numComponents, 0, exec>>>(levelOffset[level], childOffsets, quantities);
                    checkGpuErrors(cudaGetLastError());
                }
            }
        };
        auto upsweepNodes =
            [exec, childOffsets = gOctreeAccView.childOffsets](std::span<const TreeNodeIndex> nodes, Q* quantities)
        {
            for (TreeNodeIndex node : nodes)
            {
                sumParents<<<1, numComponents, 0, exec>>>(node, childOffsets, quantities);
                checkGpuErrors(cudaGetLastError());
            }
        };
        status = global_sweep::testGlobalExchange<cstone::DeviceVector, Q>(
            exec, gOctreeView, gOctreeAccView, assignment, upsweepFunction, upsweepNodes, steps, MPI_COMM_WORLD);
    }
    catch (const std::logic_error& error)
    {
        if (myRank == 0) { std::fprintf(stderr, "%s\n", error.what()); }
    }
    MPI_Finalize();
    return status;
}
