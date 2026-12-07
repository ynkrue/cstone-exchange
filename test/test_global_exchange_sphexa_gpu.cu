#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "cstone/cuda/stream_holder.cuh"
#include "cstone/focus/source_center_gpu.h"
#include "cstone/primitives/math.hpp"
#include "cstone/primitives/warpscan.cuh"
#include "ryoanji/nbody/upsweep_gpu.h"

#include "test_global_exchange_sphexa.hpp"

namespace
{
using Center    = cstone::SourceCenterType<double>;
using Multipole = ryoanji::CartesianQuadrupole<float>;
using cstone::TreeNodeIndex;

constexpr int numThreads = 256;

// Same as upsweepCentersKernel of cstone, for the nodes of an index list.
__global__ void upsweepCenterNodesKernel(const TreeNodeIndex* nodes, TreeNodeIndex numNodes,
                                         const TreeNodeIndex* childOffsets, Center* centers)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numNodes) return;

    TreeNodeIndex node = nodes[i];
    centers[node]      = cstone::CombineSourceCenter<double>{}(node, childOffsets[node], centers);
}

// Same as upsweepMultipolesKernel of ryoanji, for the nodes of an index list. All 8 lanes of a node take part in the
// shuffles, so lanes past the end of the list run with firstChild zero instead of returning.
__global__ void upsweepMultipoleNodesKernel(const TreeNodeIndex* nodes, TreeNodeIndex numNodes,
                                            const TreeNodeIndex* childOffsets, const Center* centers,
                                            Multipole* multipoles)
{
    TreeNodeIndex tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const int     nodeIdx = tid / 8;

    TreeNodeIndex node = 0, firstChild = 0;
    if (nodeIdx < numNodes)
    {
        node       = nodes[nodeIdx];
        firstChild = childOffsets[node];
    }

    Multipole Mout;
    Mout = 0;

    if (firstChild)
    {
        int child = firstChild + threadIdx.x % 8;

        auto Mi = multipoles[child];
        auto dX = util::makeVec3(centers[node] - centers[child]);
        ryoanji::addQuadrupole(Mout, dX, Mi);
    }

#pragma unroll
    for (int offset = 1; offset < 8; offset *= 2)
    {
        constexpr int mpNumElements = Mout.size();
#pragma unroll
        for (int mi = 0; mi < mpNumElements; ++mi)
            Mout[mi] += cstone::shflDownSync(Mout[mi], offset);
    }

    if (firstChild && threadIdx.x % 8 == 0) { multipoles[node] = Mout; }
}
} // namespace

int main(int argc, char** argv)
{
    using Key = std::uint64_t;
    using Center    = cstone::SourceCenterType<double>;
    using Multipole = ryoanji::CartesianQuadrupole<float>;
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
        // ryoanji::upsweepMultipoles launches on the default stream, so the stream is synced before and after
        auto upsweepMultipoles = [exec](std::span<const TreeNodeIndex> levelRange, const TreeNodeIndex* childOffsets,
                                        const Center* centers, Multipole* multipoles)
        {
            cstone::syncGpu(exec);
            for (int level = int(levelRange.size()) - 2; level >= 0; --level)
            {
                ryoanji::upsweepMultipoles(levelRange[level], levelRange[level + 1], childOffsets, centers, multipoles);
            }
            checkGpuErrors(cudaStreamSynchronize(0));
        };
        auto upsweepCenterNodes =
            [exec, childOffsets = gOctreeAccView.childOffsets](std::span<const TreeNodeIndex> nodes, Center* centers)
        {
            if (nodes.empty()) { return; }
            upsweepCenterNodesKernel<<<cstone::iceil(nodes.size(), numThreads), numThreads, 0, exec>>>(
                nodes.data(), nodes.size(), childOffsets, centers);
            checkGpuErrors(cudaGetLastError());
        };
        auto upsweepMultipoleNodes =
            [exec, childOffsets = gOctreeAccView.childOffsets](std::span<const TreeNodeIndex> nodes,
                                                               const Center* centers, Multipole* multipoles)
        {
            if (nodes.empty()) { return; }
            upsweepMultipoleNodesKernel<<<cstone::iceil(8 * nodes.size(), numThreads), numThreads, 0, exec>>>(
                nodes.data(), nodes.size(), childOffsets, centers, multipoles);
            checkGpuErrors(cudaGetLastError());
        };
        status = global_sweep::testGlobalExchangeSphexa<cstone::DeviceVector>(
            exec, gOctreeView, gOctreeAccView, assignment, bucketSize, upsweepCenters, upsweepMultipoles,
            upsweepCenterNodes, upsweepMultipoleNodes, steps, MPI_COMM_WORLD);
    }
    catch (const std::logic_error& error)
    {
        if (myRank == 0) { std::fprintf(stderr, "%s\n", error.what()); }
    }
    MPI_Finalize();
    return status;
}
