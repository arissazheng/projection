// Minimal C-ABI bridge. Occupancy updates and queries are upstream OctoMap.
#include <octomap/octomap.h>
#include <cstddef>
#include <limits>

extern "C" void score_octomap(double resolution, const float* origins,
                               const float* endpoints, const std::size_t* counts,
                               const float* queries, std::size_t nqueries, float* output) {
    octomap::OcTree tree(resolution);
    for (unsigned view = 0; view < 4; ++view) {
        const octomap::point3d origin(origins[0], origins[1], origins[2]);
        origins += 3;
        octomap::Pointcloud scan;
        scan.reserve(counts[view]);
        for (std::size_t n = 0; n < counts[view]; ++n) {
            scan.push_back(endpoints[0], endpoints[1], endpoints[2]);
            endpoints += 3;
        }
        // A whole measured depth image is one scan. Keep default hit/miss and
        // clamping; retain original endpoints, and finalize lazy updates before search.
        tree.insertPointCloud(scan, origin, -1., true, false);
        if (view == 1 || view == 3) {
            tree.updateInnerOccupancy();
            const float* p = queries;
            for (std::size_t n = 0; n < nqueries; ++n, p += 3) {
                const auto* node = tree.search(p[0], p[1], p[2]);
                *output++ = node ? node->getOccupancy() : std::numeric_limits<float>::quiet_NaN();
            }
        }
    }
}
