# Upstream OctoMap as a free-space comparator

We ran Hornung et al.'s [OctoMap](https://www.arminhornung.de/Research/pub/hornung13auro.pdf) through the upstream C++ library (`v1.10.0`, `007a0b5b6e4d3bb6c54f2c65a12234e03adcd72f`). The published Table 1 reports scan-cell agreement of 96.00% on held-out FR-079 corridor scans at 5 cm, and 95.80% and 98.46% on Freiburg campus and New College at 10 cm. Those values use a different endpoint. Our experiment is a transfer comparison, not a reproduction of Table 1 or a state-of-the-art benchmark.

We constructed a fresh map per anchor at 10 mm resolution, using the same two or four candidate witness images as the pointwise ray methods. OctoMap updated the map with one point cloud per witness through `insertPointCloud`, using its native hit, miss and clamping settings. Querying an unknown voxel produced no decision, and the unknown remained in the denominator. The map integrated measured endpoints every four or eight pixels per dimension from phase zero. The controls query the full depth image locally, so only the witness image budget and query set are matched. The matched resolution/stride comparison used four selected anchors per TUM recording and the same GraspNet sensor-stream inputs across strides.

| Four-view policy | Interior false-free | Interior detection | Boundary false-free | Boundary detection |
| --- | ---: | ---: | ---: | ---: |
| OctoMap, stride 4, probability <0.50 | 18.77% | 85.01% | 46.90% | 78.18% |
| OctoMap, stride 8, probability <0.50 | 20.27% | 79.81% | 25.94% | 44.70% |
| Two clean votes, no surface hit, 15 mm | 1.72% | 66.89% | 14.26% | 50.13% |

These are pooled probe rates on the matched small confirmation sample. Surface false-free calls are disagreements with the held-out reference sensor. Detection is the fraction of the 20/30/40/60 mm offsets classified as free. Different default cutoffs operate at different points on the risk–detection trade-off. Denser endpoints increased boundary detection but also increased the observed boundary false-free rate in this configuration. A stringent illustrative development constraint (≤0.5% surface false-free) selected a no-free-call policy at boundaries for both OctoMap strides and the direct ray comparators over the tested cutoff grids. That gives no useful boundary comparison at that risk. At interiors the consensus policy selected a 60 mm cutoff and transferred at 0.064% false-free and 13.5% detection in this sample. No superiority claim follows for other voxel widths, sampling, scene distributions, or endpoints.

## Reproduce

Obtain the public inputs listed in [the main benchmark](depth_observability.md). From the repository root:

```sh
git clone --depth 1 --single-branch --branch v1.10.0 https://github.com/OctoMap/octomap.git /tmp/workshop-octomap-v1.10.0
OCTO=/tmp/workshop-octomap-v1.10.0/octomap
W=examples/workshop
g++ -O3 -std=c++14 -fPIC -shared -I "$OCTO/include" "$W/octomap_probe.cpp" \
  "$OCTO/src/AbstractOcTree.cpp" "$OCTO/src/AbstractOccupancyOcTree.cpp" \
  "$OCTO/src/Pointcloud.cpp" "$OCTO/src/ScanGraph.cpp" "$OCTO/src/OcTree.cpp" \
  "$OCTO/src/OcTreeNode.cpp" "$OCTO/src/math/Vector3.cpp" \
  "$OCTO/src/math/Quaternion.cpp" "$OCTO/src/math/Pose6D.cpp" \
  -o /tmp/workshop_octomap_probe.so
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
for stride in 4 8; do
  R=/tmp/occupancy_stride_$stride
  python "$W/octomap_observability.py" --library /tmp/workshop_octomap_probe.so \
    --tum "$TUM/rgbd_dataset_freiburg1_desk" "$TUM/rgbd_dataset_freiburg2_desk" \
    "$TUM/rgbd_dataset_freiburg3_cabinet" "$TUM/rgbd_dataset_freiburg3_long_office_household" \
    --graspnet "$GRASPNET" --refs 4 --stride "$stride" --resolution .01 --out "$R"
  python "$W/octomap_observability_summary.py" "$R" --match-direct
done
```

The two `octomap_stride*_pooled.csv` tables store the fixed and development-selected summary operating points. They contain no individual images, poses or raw depth.
