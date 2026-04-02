from __future__ import annotations

import os
import logging
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
import trimesh
from torch_scatter import scatter_sum, scatter_mean
from omegaconf import OmegaConf
from pycut_pursuit.cp_d0_dist import cp_d0_dist
from grid_graph import edge_list_to_forward_star

from src.transforms import Transform
from src.data import Data, NAG, Cluster, InstanceData
from src.utils import (
    xy_partition, 
    xyz_partition, 
    compute_edge_distances_batch,
    available_cpu_count)

from src.utils.components import merge_components_by_contour_prior_on_data
from src.nn import CatFusion


__all__ = [
    'CutPursuitPartition',
    'GridPartition',
    'GreedyContourPriorPartition',
    'MeshComponentPartition',
    'MeshHierarchyPartition']


log = logging.getLogger(__name__)

class CutPursuitPartition(Transform):
    """Partition a graph contained in a `Data` object using cut-pursuit.

    The input `Data` object is assumed to hold the following attributes:
      - `pos` carrying node spatial coordinates
      - `x` carrying node features
      - `edge_index` carrying the adjacency graph edges in Pytorch
         Geometric format (typically generated with `AdjacencyGraph`)
      - `edge_attr` carrying the scalar edge weights in Pytorch
         Geometric format (typically generated with `AdjacencyGraph`)

    The input `Data` object is assumed to be the atomic level. This means
    that the outputed `NAG` object `has_atoms `is set to `True`. This parameter
    is used in particular when the network is in “nano” mode.

    The quality of a partition may be assessed in terms of efficiency
    (how much it simplifies the input graph) and accuracy (how well it
    respects the semantic boundaries). We provide two tools for
    assessing these: `NAG.level_ratios` which computes the ratio of the
    number of elements between successive partition levels, and
    `Data.semantic_segmentation_oracle()` which computes the semantic
    segmentation metrics of a hypothetical oracle model capable of
    predicting the majority label for each superpoint. See our
    Superpoint Transformer tutorial
    `notebooks/superpoint_transformer_tutorial.ipynb` for more on this.

    :param regularization: float or List(float)
        Regularization strength used for each partition level. This is
        the primary parameter for adjusting cut-pursuit partitions. The
        larger the regularization, the coarser the partition, the fewer
        the superpoints, the bigger the superpoints, the lower their
        semantic purity (ie superpoints are more likely to bleed across
        semantic object boundaries). And vice versa. If a list is
        passed, the values are assumed to be increasing
    :param spatial_weight: float or List(float)
        Weight used to mitigate the impact of the point position in the
        partition. The smaller, the less spatial coordinates matter.
        This can be loosely interpreted as the inverse of a maximum
        superpoint radius. It typically affects the size of superpoints
        in geometrically/radiometrically homogeneous regions such as the
        ground, walls, or ceilings. Setting a large `spatial_weight`
        will have a "voronoi tessellation" effect on the superpoint
        partition, preventing too-large superpoints from being
        constructed in these otherwise-homogeneous regions. Inversely,
        setting a small `spatial_weight` will encourage cut-pursuit to
        create superpoints as large as possible, so long as the features
        of the points inside are homogeneous. In an extreme case: the
        entire floor would then be a single superpoint. If a list is
        passed, it must match the length of `regularization`
    :param cutoff: float or List(float)
        Minimum number of points in each superpoint. The output
        partition will not contain any superpoint smaller than `cutoff`.
        If a list is passed, it must match the length of
        `regularization`
    :param parallel: bool
        Whether cut-pursuit should run in parallel (ie on multiple CPU
        threads)
    :param iterations: int
        Maximum number of iterations for the cut-pursuit algorithm. The
        higher, the longer the processing. A value in $[10, 15]$ is
        usually sufficient
    :param k_adjacency: int
        When a node is isolated after a partition, we connect it to the
        nearest nodes. This rules the number of neighbors it should be
        connected to
    :param edge_reduce: str
        How to reduce duplicate edges when merging components.
        Options: 'add', 'mean', 'max', 'min', 'mul'. Default: 'add'.
        Especially useful for hierarchical partition, when trimming the 
        graph obtained after computing a partition.
    :param verbose: bool
    """

    _IN_TYPE = Data
    _OUT_TYPE = NAG
    _MAX_NUM_EDGES = 4294967295
    _NO_REPR = ['verbose', 'parallel']

    def __init__(
            self,
            regularization=5e-2,
            spatial_weight=1,
            cutoff=10,
            parallel=True,
            iterations=10,
            k_adjacency=5,
            edge_reduce='add',
            verbose=False):
        self.regularization = regularization
        self.spatial_weight = spatial_weight
        self.cutoff = cutoff
        self.parallel = parallel
        self.iterations = iterations
        self.k_adjacency = k_adjacency
        self.edge_reduce = edge_reduce
        self.verbose = verbose

    def _process(self, data):
        # Sanity checks
        assert data.has_edges, \
            "Cannot compute partition, no edges in Data"
        assert data.num_nodes < np.iinfo(np.uint32).max, \
            "Too many nodes for `uint32` indices"
        assert data.num_edges < np.iinfo(np.uint32).max, \
            "Too many edges for `uint32` indices"
        assert isinstance(self.regularization, (int, float, list)), \
            "Expected a scalar or a List"
        assert isinstance(self.cutoff, (int, list)), \
            "Expected an int or a List"
        assert isinstance(self.spatial_weight, (int, float, list)), \
            "Expected a scalar or a List"

        # Keep track of the input device
        device = data.device

        # Trim the graph
        # TODO: calling this on the level-0 adjacency graph is a bit sluggish
        #  but still saves partition time overall. May be worth finding a
        #  quick way of removing self loops and redundant edges...
        data = data.to_trimmed(reduce=self.edge_reduce)

        # Initialize the hierarchical partition parameters. In particular,
        # prepare the output as list of Data objects that will be stored in
        # a NAG structure
        num_threads = available_cpu_count() if self.parallel else 1
        data.node_size = torch.ones(
            data.num_nodes,
            device=data.device,
            dtype=torch.long)  # level-0 points all have the same importance
        data_list = [data]
        regularization = self.regularization
        if not isinstance(regularization, list):
            regularization = [regularization]
        cutoff = self.cutoff
        if isinstance(cutoff, int):
            cutoff = [cutoff] * len(regularization)
        spatial_weight = self.spatial_weight
        if isinstance(spatial_weight, (float, int)):
            spatial_weight = [spatial_weight] * len(regularization)
        assert len(regularization) == len(cutoff) == len(spatial_weight)
        n_dim = data.pos.shape[1]
        n_feat = data.x.shape[1] if data.x is not None else 0

        # Iteratively run the partition on the previous partition level
        for level, (reg, cut, sw) in enumerate(zip(
                regularization, cutoff, spatial_weight)):

            if self.verbose:
                print(
                    f'Launching partition level={level} reg={reg}, '
                    f'cutoff={cut}')

            # Recover the Data object on which we will run the partition
            d1 = data_list[level]

            # Exit if the graph contains only one node
            if d1.num_nodes < 2:
                break

            # User warning if the number of edges exceeds uint32 limits
            if d1.edge_index.shape[1] > self._MAX_NUM_EDGES and self.verbose:
                print(
                    f"WARNING: number of edges {d1.edge_index.shape[1]} "
                    f"exceeds the uint32 limit {self._MAX_NUM_EDGES}. Please"
                    f"update the cut-pursuit source code to accept a larger "
                    f"data type for `index_t`.")

            # Convert edges to forward-star (or CSR) representation
            source_csr, target, reindex = edge_list_to_forward_star(
                d1.num_nodes,
                d1.edge_index.T.contiguous().cpu().numpy())
            source_csr = source_csr.astype('uint32')
            target = target.astype('uint32')
            edge_weights = d1.edge_attr.cpu().numpy()[reindex] * reg \
                if d1.edge_attr is not None else reg

            # Recover attributes features from Data object
            pos_offset = d1.pos.mean(dim=0)
            if d1.x is not None:
                x = torch.cat((d1.pos - pos_offset, d1.x), dim=1)
            else:
                x = d1.pos - pos_offset
            x = np.asfortranarray(x.cpu().numpy().T)
            node_size = d1.node_size.float().cpu().numpy()
            coor_weights = np.ones(n_dim + n_feat, dtype=np.float32)
            coor_weights[:n_dim] *= sw

            # Partition computation
            super_index, x_c, cluster, edges, times = cp_d0_dist(
                n_dim + n_feat,
                x,
                source_csr,
                target,
                edge_weights=edge_weights,
                vert_weights=node_size,
                coor_weights=coor_weights,
                min_comp_weight=cut,
                cp_dif_tol=1e-2,
                cp_it_max=self.iterations,
                split_damp_ratio=0.7,
                verbose=self.verbose,
                max_num_threads=num_threads,
                balance_parallel_split=True,
                compute_Time=True,
                compute_List=True,
                compute_Graph=True)

            if self.verbose:
                delta_t = (times[1:] - times[:-1]).round(2)
                print(f'Level {level} iteration times: {delta_t}')
                print(f'partition {level} done')

            # Save the super_index for the i-level
            super_index = torch.from_numpy(super_index.astype('int64'))
            d1.super_index = super_index

            # Save cluster information in another Data object. Convert
            # cluster-to-point indices in a CSR format
            size = torch.tensor([c.shape[0] for c in cluster], dtype=torch.long)
            pointer = torch.cat([
                torch.tensor([0], dtype=torch.long),
                size.cumsum(dim=0)])
            value = torch.cat([
                torch.from_numpy(x.astype('int64')) for x in cluster])
            pos = torch.from_numpy(x_c[:n_dim].T) + pos_offset.cpu()
            x = torch.from_numpy(x_c[n_dim:].T)
            s = torch.arange(edges[0].shape[0] - 1).repeat_interleave(
                torch.from_numpy((edges[0][1:] - edges[0][:-1]).astype("int64")))
            t = torch.from_numpy(edges[1].astype("int64"))
            edge_index = torch.vstack((s, t))
            edge_attr = torch.from_numpy(edges[2] / reg)
            node_size = torch.from_numpy(node_size)
            node_size_new = scatter_sum(
                node_size.cuda(),
                super_index.cuda(), dim=0).cpu().long()
            d2 = Data(
                pos=pos,
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                sub=Cluster(pointer, value),
                node_size=node_size_new)

            # Merge the lower level's instance annotations, if any
            if d1.obj is not None and isinstance(d1.obj, InstanceData):
                d2.obj = d1.obj.merge(d1.super_index.to(d1.obj.device))

            # Trim the graph
            d2 = d2.to_trimmed(reduce=self.edge_reduce)

            # If some nodes are isolated in the graph, connect them to
            # their nearest neighbors, so their absence of connectivity
            # does not "pollute" higher levels of partition
            if d2.num_nodes > 1:
                d2 = d2.connect_isolated(k=self.k_adjacency)

            # Aggregate some point attributes into the clusters. This
            # is not performed dynamically since not all attributes can
            # be aggregated (e.g. 'neighbor_index', 'neighbor_distance',
            # 'edge_index', 'edge_attr'...)
            if 'y' in d1.keys:
                assert d1.y.dim() == 2, \
                    "Expected Data.y to hold `(num_nodes, num_classes)` " \
                    "histograms, not single labels"
                d2.y = scatter_sum(
                    d1.y.cuda(), d1.super_index.cuda(), dim=0).cpu()
                torch.cuda.empty_cache()

            if 'semantic_pred' in d1.keys:
                assert d1.semantic_pred.dim() == 2, \
                    "Expected Data.semantic_pred to hold `(num_nodes, num_classes)` " \
                    "histograms, not single labels"
                d2.semantic_pred = scatter_sum(
                    d1.semantic_pred.cuda(), d1.super_index.cuda(), dim=0).cpu()
                torch.cuda.empty_cache()

            # TODO: aggregate other attributes ?

            # TODO: if scatter operations are bottleneck, use scatter_csr

            # Add the l+1-level Data object to data_list and update the
            # l-level after super_index has been changed
            data_list[level] = d1
            data_list.append(d2)

            if self.verbose:
                print('\n' + '-' * 64 + '\n')

        # Create the NAG object
        nag = NAG(data_list, start_i_level = 0).to(device)

        return nag


class GridPartition(Transform):
    """XY(Z)-grid-based hierarchical partition of Data. The nodes are
    aggregated based on their coordinates in a grid of step `size`.

    The input `Data` object is assumed to be the atomic level. This
    means that the outputed `NAG` object `has_atoms `is set to `True`.
    This parameter is used in particular when the network is in “nano”
    mode.

    :param size: int or List(int)
    :param dim: int
        Dimension of the grid.
            2 for XY partitoin,
            3 for XYZ partition
    """

    _IN_TYPE = Data
    _OUT_TYPE = NAG

    def __init__(self, size=2, dim=2):
        self.size = size
        self.dim = dim

    def _process(self, data):
        # Sanity checks
        assert data.num_nodes < np.iinfo(np.uint32).max, \
            "Too many nodes for `uint32` indices"
        assert data.num_edges < np.iinfo(np.uint32).max, \
            "Too many edges for `uint32` indices"
        assert isinstance(self.size, (int, float, list)), \
            "Expected a scalar or a List"

        # Initialize the partition data
        size = self.size
        if not isinstance(size, list):
            size = [size]
        data_list = [data]

        # XY(Z)-grid partitions
        for w in size:
            # Compute a "manual" partition based on the grid coordinates
            d = data_list[-1]
            if self.dim == 2:
                super_index = xy_partition(d.pos, w, consecutive=True)
            elif self.dim == 3:
                super_index = xyz_partition(d.pos, w, consecutive=True)

            # Compute the superpoint centroids and Cluster object
            pos = scatter_mean(d.pos, super_index, dim=0)
            cluster = Cluster(
                super_index, torch.arange(d.num_nodes, device=d.device), dense=True)

            # TODO: support more Data attributes and more advanced
            #  grouping, probably by interfacing with
            #  src.transforms.sampling._group_data()

            # Update the super_index of the previous level and create
            # the Data object for the new level
            data_list[-1].super_index = super_index
            data_list.append(Data(pos=pos, sub=cluster))

        # Create the NAG object
        nag = NAG(data_list, start_i_level = 0)

        return nag


class GreedyContourPriorPartition(Transform):
    """Computes a hierarchical partition of 3D points cloud based.
        The objective function is an energy-based function with a contour
        prior. The algorithm uses a greedy approach to efficiently merge
        components based on the energy function. It starts with all points
        being its own node, and iteratively merges nodes based on the
        objective function and the min_size parameter.

        The method assumes the Data object has the following attributes:
            - `pos` : the point coordinates (if k>0)
            - `x` : the point features
            - `edge_index` : the edge index

        `x` and a graph (defined by `edge_index`) are explicitly used
        in the definition of the objective energy function.

        :param reg: float or List[float]
            Regularization strenght used for each partition level,
            ruling the importance of edges in the energy.
            Larger values result in more coarser partitions.
            Typical values tested on DALES, S3DIS and KITTI-360 :  2e-2.

        :param min_size: int or List[int]
            Minimum number of points (voxels) in each component for each
            level. This is the main parameter to control the partition
            granularity. Typical values : [5, 30, 90].
            This means that first level of the partition will be composed of
            superpoints of at least 5 points, the second level of at least
            30 points, and the third level of at least 90 points.

        :param spatial_weight: None or float
            If None, the position of the points is not concatenated to the
            point features. This is parametrization of EZ-SP.
            If a float is provided, the position of the points is weighted
            by the `spatial_weight` and concatenated to the point features.
            Briefly, x <- [x, spatial_weight * pos]

        :param edge_weight_mode: str
            Mode to compute the edge weights.
            See docstring of the `edge_weights` method.
        :param d_0: float
            Reference distance used to compute the edge weights.
            See docstring of the `edge_weights` method.
        :param edge_reduce: str
            How to reduce duplicate edges when merging components.
            Options: 'add', 'mean', 'max', 'min', 'mul'. Default: 'add'.
            Especially useful for hierarchical partition, when trimming the
            graph obtained after computing a partition.

        :param k : int
            Number of neighbors to connect isolated nodes to.
        :param w_adjacency: float
            Scalar used to modulate the newly created edge weights when
            `k > 0`.

        :param max_iterations: int
            Maximum number of merging iterations.
            If `max_iterations <= 0`, the algorithm will run until the
            min_size requirements are met.

        :param verbose: bool
            Whether to print verbose information.
        :param sharding: int, float
            Allows mitigating memory use. If `sharding > 1`,
            `edge_index` will be processed into chunks of `sharding` during
            the bottleneck of the algorithm. If `0 < sharding < 1`, then
            `edge_index` will be divided into parts of
            `edge_index.shape[1] * sharding` or less
        """

    _IN_TYPE = Data
    _OUT_TYPE = NAG
    _NO_REPR = ['verbose', 'sharding']
    _EDGE_WEIGHT_MODES = [
        'unit',
        'inverse_distance',
        'exp_neg_distance',
        'exp_neg_latent_distance',
        'affinity_latent_distance',
        'affinity_latent_distance_exp_neg']

    def __init__(
            self,
            reg,
            min_size,
            spatial_weight=None,
            edge_weight_mode='unit',
            d_0=None,
            edge_reduce='add',
            k=0,
            w_adjacency=0,
            max_iterations=-1,
            verbose=False,
            sharding=None):

        # Basic parameters setting
        self.spatial_weight = spatial_weight
        self.edge_weight_mode = edge_weight_mode
        self.d_0 = d_0
        self.edge_reduce = edge_reduce
        self.k = k
        self.w_adjacency = w_adjacency
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.sharding = sharding

        self.feature_fusion = CatFusion()
        assert edge_weight_mode in self._EDGE_WEIGHT_MODES, \
            (f"Invalid edge weight mode: {edge_weight_mode}.\n"
             f"Valid options are: {self._EDGE_WEIGHT_MODES}")

        # Initialize the hierarchical partition parameters : reg and min_size
        if isinstance(min_size, list) or OmegaConf.is_list(min_size):
            num_levels = len(min_size)
        elif isinstance(reg, list) or OmegaConf.is_list(reg):
            num_levels = len(reg)
        else:
            num_levels = 1

        assert isinstance(reg, (int, float, list)) or OmegaConf.is_list(reg), \
            "`reg` parameter expected a scalar or a List"
        self.reg = reg \
            if (isinstance(reg, list) or OmegaConf.is_list(reg)) \
            else [reg]*num_levels

        assert isinstance(min_size, (int, list)) or OmegaConf.is_list(min_size), \
            "`min_size` parameter expected an int or a List"
        self.min_size = min_size \
            if (isinstance(min_size, list) or OmegaConf.is_list(min_size)) \
            else [min_size]*num_levels

        assert len(self.reg) == len(self.min_size), \
            "Expected the same number of `reg` and `min_size` parameters"

    def _process(self, data):
        data_list = [data]

        for level, (reg, min_size) in enumerate(zip(self.reg, self.min_size)):
            # Recover the Data object on which we will run the partition
            d1 = data_list[level]

            d1 = self.edge_weights(d1, d1.edge_index)
            d1 = self.concatenate_pos_to_x(d1)

            d1, (X_merged, S_merged, E_cp, W_cp, P_merged, sub) = \
                merge_components_by_contour_prior_on_data(
                    d1,
                    reg,
                    min_size,
                    False,
                    self.k,
                    self.w_adjacency,
                    self.max_iterations,
                    self.sharding,
                    self.edge_reduce,
                    self.verbose)

            # We give the Data object the computed super_index attribute
            data_list[level] = d1

            d2 = Data(
                pos=P_merged,
                node_size=S_merged,
                sub=sub,
                x=X_merged,
                edge_index=E_cp,
                edge_attr=W_cp)

            # No need to trim the graph, as the
            # `merge_components_by_contour_prior_on_data`
            # function already does it.
            # d2 = d2.to_trimmed()

            # Isolated nodes are also managed in the
            # `merge_components_by_contour_prior_on_data`
            # function. See argument `self.k` and `self.w_adjacency`.

            # Aggregate some point attributes into the clusters. This
            # is not performed dynamically since not all attributes can
            # be aggregated (c.f. self._EDGE_WEIGHT_MODES)
            if 'y' in d1.keys:
                assert d1.y.dim() == 2, \
                    "Expected Data.y to hold `(num_nodes, num_classes)` " \
                    "histograms, not single labels"
                d2.y = scatter_sum(
                    d1.y, d1.super_index, dim=0)
                torch.cuda.empty_cache()

            if 'semantic_pred' in d1.keys:
                assert d1.semantic_pred.dim() == 2, \
                    ("Expected Data.semantic_pred to hold `(num_nodes, "
                     "num_classes)` histograms, not single labels")
                d2.semantic_pred = scatter_sum(
                    d1.semantic_pred, d1.super_index, dim=0)
                torch.cuda.empty_cache()

            data_list.append(d2)

        nag = NAG(data_list, start_i_level = 0)

        return nag

    def edge_weights(self, data: Data, edge_index: torch.Tensor) -> Data:
        """
        Compute the edge weights for the graph.

        self.edge_weight_mode:
         - `unit` : 1
         - `inverse_distance` : 1 / (1 + distance / d_0)
         - `exp_neg_distance` : exp(-distance / d_0)
         - `exp_neg_latent_distance` : exp(-latent_distance / d_0)
         - `affinity_latent_distance` :
                d_neg_exp / (1 - d_neg_exp + self.epsilon_edge_weight)
                with d_neg_exp = exp(-latent_distance / d_0)
        """
        data.edge_index = edge_index

        # First, compute the distance or latent distance of all edges
        if self.edge_weight_mode == 'unit':
            pass
        elif self.edge_weight_mode in ['inverse_distance', 'exp_neg_distance']:
            #TODO : the distance was already computed in the `KNN` transform.
            # To avoid recomputing the distance, we could update `AdjacencyGraph`
            # so that it can store the raw neighbor_distance (and not a
            # transformation of the neighbor_distance) and remove the
            # `NAGRemoveKeys('edge_attr')` in the transforms
            distance = compute_edge_distances_batch(
                data.pos,
                edge_index,
                self.sharding)
            d_0 = distance.mean() if self.d_0 is None else self.d_0
        else :
            latent_distance = compute_edge_distances_batch(
                data.x,
                edge_index,
                self.sharding)
            d_0 = latent_distance.mean() if self.d_0 is None else self.d_0

        # Then, computes the edge weights
        if self.edge_weight_mode == 'unit':
            data.edge_attr = torch.ones_like(edge_index[0])
        elif self.edge_weight_mode == 'inverse_distance':
            data.edge_attr = 1 / (1 + distance / d_0)
        elif self.edge_weight_mode == 'exp_neg_distance':
            data.edge_attr = torch.exp(-distance / d_0)
        elif self.edge_weight_mode == 'exp_neg_latent_distance':
            data.edge_attr = torch.exp(-latent_distance / d_0)
        elif self.edge_weight_mode == 'affinity_latent_distance':
            print(f"epsilon_edge_weight: {self.epsilon_edge_weight}")
            d_neg_exp = torch.exp(-latent_distance / d_0)
            data.edge_attr = (
                    d_neg_exp / (1 - d_neg_exp + self.epsilon_edge_weight))
        else:
            raise ValueError(
                f"Invalid edge weight mode: {self.edge_weight_mode}.\n"
                f"Valid options are: {self._EDGE_WEIGHT_MODES}")

        return data

    def concatenate_pos_to_x(self, data: Data) -> Data:
        """Concatenate the position of the points to the point features
        weighted by the `self.spatial_weight`.

        Briefly, x <- [x, self.spatial_weight * pos]
        """
        if (self.spatial_weight is None) or (self.spatial_weight == 0):
            return data

        data.x = self.feature_fusion(data.x, data.pos * self.spatial_weight)

        return data


class MeshComponentPartition(Transform):
    """Partition a point cloud using CoACD mesh decomposition while
    preserving all original point features.

    Each point is assigned to its nearest CoACD convex component.
    An intermediate sub-partition level is created within each component
    using spatial grid quantization, producing a 3-level NAG compatible
    with transformer architectures that require hierarchical input.

    Output NAG levels:
      - Level 0: Original points with all features
      - Level 1: Grid-based sub-partitions within each component
      - Level 2: CoACD convex components

    :param coacd_output_dir: str or Path
        Directory containing per-object CoACD outputs.
        Expected structure: <coacd_output_dir>/<object_id>/<mesh_filename>
    :param coacd_mesh_filename: str
        Name of the CoACD mesh file within each object directory.
    :param sub_voxel: float
        Grid cell size for creating sub-partitions within each
        component.  Larger values produce fewer, larger superpoints.
    :param verbose: bool
        Whether to log progress information.
    """

    _IN_TYPE = Data
    _OUT_TYPE = NAG

    def __init__(
            self,
            coacd_output_dir=None,
            coacd_mesh_filename='coacd_hulls.glb',
            sub_voxel=0.05,
            gap_eps=1e-3,
            verbose=False):
        default_dir = Path('data') / 'partnet' / 'coacd_out'
        self.coacd_output_dir = (
            Path(coacd_output_dir) if coacd_output_dir else default_dir)
        self.coacd_mesh_filename = coacd_mesh_filename
        self.sub_voxel = sub_voxel
        self.gap_eps = gap_eps
        self.verbose = verbose

    def _process(self, data):
        device = data.device

        # Load and split the CoACD mesh
        mesh_path = self._infer_mesh_path(data)
        if mesh_path is None:
            raise ValueError(
                "Cannot find CoACD mesh for cloud_id_int="
                f"{getattr(data, 'cloud_id_int', None)}")

        mesh = self._load_mesh(mesh_path)
        components = mesh.split(only_watertight=False)
        if len(components) == 0:
            raise ValueError("CoACD mesh has no components")

        if self.verbose:
            log.info(
                "Loaded %d CoACD components from %s",
                len(components), mesh_path)

        # Assign each point to its nearest component
        points = data.pos.cpu().numpy()
        comp_labels = self._assign_to_components(points, components)

        # Compact component labels to remove empty components (gaps
        # cause "Indices must be dense" errors downstream)
        unique_comps, comp_labels = np.unique(
            comp_labels, return_inverse=True)
        components = [components[i] for i in unique_comps]

        # Create fine sub-partitions within each component
        sp_labels, n_sp = self._grid_sub_partition(
            points, comp_labels, self.sub_voxel)

        # Map each sub-partition to its parent component
        sp_to_comp = self._sp_to_component(
            sp_labels, comp_labels, n_sp, len(components))

        # ------ Level 0: original points ------
        data.super_index = torch.from_numpy(
            sp_labels.astype('int64')).to(device)
        data.node_size = torch.ones(
            data.num_nodes, device=device, dtype=torch.long)

        # ------ Build mesh-topology edges ------
        comp_adj = self._component_adjacency(components, self.gap_eps)
        comp_edge_index = self._adjacency_to_edge_index(comp_adj, len(components))
        sp_edge_index = self._intra_component_edges(sp_to_comp, len(components))

        # ------ Level 1: sub-partition superpoints ------
        level1 = self._build_level1(
            data, sp_labels, sp_to_comp, n_sp, device,
            edge_index=sp_edge_index)

        # ------ Level 2: components ------
        level2 = self._build_level2(
            level1, sp_to_comp, len(components), components, device,
            edge_index=comp_edge_index)

        nag = NAG([data, level1, level2], start_i_level=0)
        try:
            nag = nag.to(device)
        except Exception:
            pass

        return nag

    # ----- mesh loading / path resolution -----

    def _infer_mesh_path(self, data):
        cloud_id_int = getattr(data, 'cloud_id_int', None)
        if cloud_id_int is None:
            return None
        if hasattr(cloud_id_int, 'numel') and cloud_id_int.numel() > 0:
            cloud_id_int = int(cloud_id_int.reshape(-1)[0].item())
        elif isinstance(cloud_id_int, (list, tuple)):
            cloud_id_int = int(cloud_id_int[0])
        else:
            try:
                cloud_id_int = int(cloud_id_int)
            except Exception:
                return None
        if cloud_id_int < 0:
            return None
        path = (
            self.coacd_output_dir / str(cloud_id_int)
            / self.coacd_mesh_filename)
        return str(path) if path.exists() else None

    @staticmethod
    def _load_mesh(mesh_path):
        mesh = trimesh.load_mesh(str(mesh_path), process=False)
        if isinstance(mesh, trimesh.Scene):
            meshes = [
                g for g in mesh.geometry.values()
                if isinstance(g, trimesh.Trimesh)]
            mesh = trimesh.util.concatenate(meshes)
        elif isinstance(mesh, list):
            meshes = [
                g for g in mesh if isinstance(g, trimesh.Trimesh)]
            mesh = trimesh.util.concatenate(meshes)
        return mesh

    # ----- point-to-component assignment -----

    @staticmethod
    def _assign_to_components(points, components):
        """Assign each point to the nearest CoACD component vertex
        using a single KDTree query (much faster than per-component
        surface distance computation).
        """
        from scipy.spatial import cKDTree

        all_verts = []
        vert_labels = []
        for comp_id, comp in enumerate(components):
            verts = np.asarray(comp.vertices)
            all_verts.append(verts)
            vert_labels.append(
                np.full(len(verts), comp_id, dtype=np.int64))

        all_verts = np.concatenate(all_verts, axis=0)
        vert_labels = np.concatenate(vert_labels, axis=0)

        tree = cKDTree(all_verts)
        _, idx = tree.query(points, k=1, workers=-1)
        return vert_labels[idx]

    # ----- grid-based sub-partitioning -----

    @staticmethod
    def _grid_sub_partition(points, comp_labels, voxel_size):
        """Subdivide each component into smaller superpoints using a
        spatial grid.  Returns per-point superpoint IDs and the total
        number of superpoints.
        """
        n = len(points)
        sp_labels = np.empty(n, dtype=np.int64)
        current_id = 0

        for comp_id in np.unique(comp_labels):
            mask = comp_labels == comp_id
            comp_pts = points[mask]

            # Quantise to grid cells
            grid = np.floor(comp_pts / voxel_size).astype(np.int64)
            grid -= grid.min(axis=0)

            # Unique cell IDs within this component
            _, cell_ids = np.unique(grid, axis=0, return_inverse=True)

            sp_labels[mask] = cell_ids + current_id
            current_id += int(cell_ids.max()) + 1

        return sp_labels, current_id

    @staticmethod
    def _sp_to_component(sp_labels, comp_labels, n_sp, n_comp):
        """Map each sub-partition ID to its parent component ID."""
        mapping = np.zeros(n_sp, dtype=np.int64)
        for sp_id in range(n_sp):
            # All points in a sub-partition share the same component
            idx = np.where(sp_labels == sp_id)[0]
            if len(idx) > 0:
                mapping[sp_id] = comp_labels[idx[0]]
        return mapping

    # ----- mesh-topology edge construction -----

    @staticmethod
    def _component_adjacency(components, eps=1e-3):
        """Build component adjacency dict using bounding-box gap test,
        mirroring hierarchical_partitioning._construct_adjacency_graph.
        Two components are adjacent if their bounding boxes are within
        `eps` of each other.
        """
        from scipy.spatial import cKDTree

        adj = {i: set() for i in range(len(components))}
        if len(components) < 2:
            return adj

        # Fast: build KDTree from all component vertices, tag by comp ID
        all_verts = []
        vert_comp = []
        for cid, comp in enumerate(components):
            v = np.asarray(comp.vertices)
            all_verts.append(v)
            vert_comp.append(np.full(len(v), cid, dtype=np.int64))
        all_verts = np.concatenate(all_verts, axis=0)
        vert_comp = np.concatenate(vert_comp, axis=0)

        tree = cKDTree(all_verts)
        pairs = tree.query_pairs(r=eps, output_type='ndarray')
        for idx0, idx1 in pairs:
            c0 = int(vert_comp[idx0])
            c1 = int(vert_comp[idx1])
            if c0 != c1:
                adj[c0].add(c1)
                adj[c1].add(c0)

        return adj

    @staticmethod
    def _adjacency_to_edge_index(adj, num_nodes):
        """Convert adjacency dict {node: set(neighbors)} to trimmed
        edge_index tensor [2, E] where source < target (no self-loops,
        no duplicates)."""
        edges = set()
        for i, neighbors in adj.items():
            for j in neighbors:
                if i < j:
                    edges.add((i, j))
                elif j < i:
                    edges.add((j, i))
        if not edges:
            # Fully-connected fallback for single-component objects
            for i in range(num_nodes):
                for j in range(i + 1, num_nodes):
                    edges.add((i, j))
        if not edges:
            return torch.empty((2, 0), dtype=torch.long)
        edges = sorted(edges)
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    @staticmethod
    def _intra_component_edges(sp_to_comp, n_comp):
        """Build trimmed edges between sub-partitions that share the
        same component (full clique within each component, stored as
        i < j only).  Returns edge_index [2, E] tensor.
        """
        edges = []
        for cid in range(n_comp):
            sp_ids = np.where(sp_to_comp == cid)[0]
            if len(sp_ids) < 2:
                continue
            for i in range(len(sp_ids)):
                for j in range(i + 1, len(sp_ids)):
                    edges.append((int(sp_ids[i]), int(sp_ids[j])))
        if not edges:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    # ----- NAG level construction -----

    def _build_level1(self, data, sp_labels, sp_to_comp, n_sp, device,
                       edge_index=None):
        """Build the sub-partition (level 1) Data object."""
        sp_labels_t = torch.from_numpy(sp_labels.astype('int64')).to(device)
        pos = data.pos

        # Superpoint centroids
        centroids = scatter_mean(pos, sp_labels_t, dim=0, dim_size=n_sp)

        # Node sizes
        node_size = torch.zeros(n_sp, device=device, dtype=torch.long)
        ones = torch.ones(pos.shape[0], device=device, dtype=torch.long)
        node_size.scatter_add_(0, sp_labels_t, ones)

        # Cluster (sub): maps from level-1 nodes → level-0 point indices
        # Sort point indices by their superpoint assignment
        order = sp_labels_t.argsort()
        sorted_sp = sp_labels_t[order]
        sizes = node_size.long()
        pointer = torch.cat([
            torch.zeros(1, device=device, dtype=torch.long),
            sizes.cumsum(dim=0)])
        sub = Cluster(pointer, order)

        # Super index: sub-partition → component
        super_index = torch.from_numpy(
            sp_to_comp.astype('int64')).to(device)

        # Aggregate label histograms if available
        level1 = Data(
            pos=centroids,
            sub=sub,
            node_size=node_size,
            super_index=super_index,
            edge_index=edge_index.to(device) if edge_index is not None else None)

        if 'y' in data.keys and data.y is not None:
            if data.y.dim() == 2:
                level1.y = scatter_sum(
                    data.y, sp_labels_t, dim=0, dim_size=n_sp)
                torch.cuda.empty_cache()

        if data.obj is not None and isinstance(data.obj, InstanceData):
            level1.obj = data.obj.merge(sp_labels_t)

        return level1

    def _build_level2(self, level1, sp_to_comp, n_comp, components, device,
                       edge_index=None):
        """Build the component (level 2) Data object."""
        sp_to_comp_t = torch.from_numpy(
            sp_to_comp.astype('int64')).to(device)

        # Component centroids from mesh geometry
        comp_centers = np.array(
            [c.centroid for c in components], dtype=np.float32)
        centroids = torch.from_numpy(comp_centers).to(device)

        # Node sizes (number of sub-partitions per component)
        n_sp = level1.num_nodes
        node_size = torch.zeros(n_comp, device=device, dtype=torch.long)
        ones = torch.ones(n_sp, device=device, dtype=torch.long)
        node_size.scatter_add_(0, sp_to_comp_t, ones)

        # Cluster: maps from level-2 nodes → level-1 node indices
        order = sp_to_comp_t.argsort()
        sizes = node_size.long()
        pointer = torch.cat([
            torch.zeros(1, device=device, dtype=torch.long),
            sizes.cumsum(dim=0)])
        sub = Cluster(pointer, order)

        level2 = Data(
            pos=centroids,
            sub=sub,
            node_size=node_size,
            edge_index=edge_index.to(device) if edge_index is not None else None)

        # Aggregate label histograms from level 1
        if level1.y is not None:
            level2.y = scatter_sum(
                level1.y, sp_to_comp_t, dim=0, dim_size=n_comp)
            torch.cuda.empty_cache()

        if level1.obj is not None and isinstance(level1.obj, InstanceData):
            level2.obj = level1.obj.merge(sp_to_comp_t)

        return level2


class MeshHierarchyPartition(Transform):
    """CoACD mesh hierarchy partition used inside the SPT pipeline."""

    _IN_TYPE = Data
    _OUT_TYPE = NAG

    def __init__(
            self,
            samples_per_component=2048,
            total_samples=64000,
            component_gap_eps=1e-5,
            coacd_output_dir=None,
            **kwargs):
        self.samples_per_component = samples_per_component
        self.total_samples = total_samples
        self.component_gap_eps = component_gap_eps
        default_out = Path('data') / 'coacd_out'
        output_dir = coacd_output_dir if coacd_output_dir is not None else default_out
        self.coacd_output_dir = Path(output_dir)
        self.coacd_mesh_filename = kwargs.pop('coacd_mesh_filename', 'coacd_hulls.glb')
        self.orig_mesh_attr = kwargs.pop('orig_mesh_attr', 'orig_mesh')
        self.orig_mesh_path_attr = kwargs.pop('orig_mesh_path_attr', 'orig_mesh_path')
        if kwargs:
            log.warning(
                "MeshHierarchyPartition received unsupported kwargs: %s",
                sorted(kwargs.keys()))

    def _process(self, data):
        coacd_mesh, orig_mesh = self._resolve_meshes(data)
        builder = MeshHierarchyBuilder(
            total_samples=self.total_samples,
            component_gap_eps=self.component_gap_eps,
            max_samples_per_component=self.samples_per_component)
        nag = builder.build(coacd_mesh, orig_mesh)
        try:
            nag = nag.to(data.device)
        except Exception:
            pass
        return nag

    def _resolve_meshes(self, data):
        components = getattr(data, 'coacd_components', None)
        coacd_mesh = getattr(data, 'coacd_mesh', None)
        coacd_mesh_path = getattr(data, 'coacd_mesh_path', None)

        if coacd_mesh is None and components is None:
            if coacd_mesh_path is None:
                coacd_mesh_path = self._infer_coacd_mesh_path(data)
            if coacd_mesh_path is not None:
                coacd_mesh = self._load_mesh_from_path(coacd_mesh_path)

        if components is None and coacd_mesh is not None:
            components = coacd_mesh.split(only_watertight=False)

        if coacd_mesh is None and components is not None and len(components) > 0:
            coacd_mesh = trimesh.util.concatenate(components)

        if components is None or len(components) == 0:
            raise ValueError("No convex components found for partitioning")
        if coacd_mesh is None:
            raise ValueError("MeshHierarchyPartition could not reconstruct a CoACD mesh")

        orig_mesh = self._resolve_orig_mesh(data)
        return coacd_mesh, orig_mesh

    def _infer_coacd_mesh_path(self, data):
        cloud_id_int = getattr(data, 'cloud_id_int', None)
        if cloud_id_int is None:
            return None
        if hasattr(cloud_id_int, 'numel') and cloud_id_int.numel() > 0:
            cloud_id_int = int(cloud_id_int.reshape(-1)[0].item())
        elif isinstance(cloud_id_int, (list, tuple)) and len(cloud_id_int) > 0:
            cloud_id_int = int(cloud_id_int[0])
        else:
            try:
                cloud_id_int = int(cloud_id_int)
            except Exception:
                return None

        if cloud_id_int < 0:
            return None

        candidate_path = self.coacd_output_dir / str(cloud_id_int) / self.coacd_mesh_filename
        return str(candidate_path) if candidate_path.exists() else None

    def _resolve_orig_mesh(self, data):
        orig_mesh = getattr(data, self.orig_mesh_attr, None)
        if orig_mesh is not None:
            return orig_mesh
        orig_mesh_path = getattr(data, self.orig_mesh_path_attr, None)
        if orig_mesh_path is not None:
            return self._load_mesh_from_path(orig_mesh_path)
        return None

    @staticmethod
    def _load_mesh_from_path(mesh_path):
        if mesh_path is None:
            return None

        if isinstance(mesh_path, (list, tuple)):
            if len(mesh_path) == 0:
                return None
            mesh_path = mesh_path[0]

        mesh = trimesh.load_mesh(str(mesh_path), process=False)

        if isinstance(mesh, trimesh.Scene):
            meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not meshes:
                return None
            mesh = trimesh.util.concatenate(meshes)
        elif isinstance(mesh, list):
            meshes = [g for g in mesh if isinstance(g, trimesh.Trimesh)]
            if not meshes:
                return None
            mesh = trimesh.util.concatenate(meshes)

        return mesh


def construct_adjacency_graph(mesh, eps=1e-5, components=None):
    def minkowski_gap(c1, c2):
        bmin1, bmax1 = c1.bounds
        bmin2, bmax2 = c2.bounds

        dx = max(bmin2[0] - bmax1[0], bmin1[0] - bmax2[0], 0.0)
        dy = max(bmin2[1] - bmax1[1], bmin1[1] - bmax2[1], 0.0)
        dz = max(bmin2[2] - bmax1[2], bmin1[2] - bmax2[2], 0.0)
        box_gap = float(np.sqrt(dx * dx + dy * dy + dz * dz))

        if box_gap > eps:
            return box_gap

        max_samples = 64
        centers1 = c1.triangles_center
        centers2 = c2.triangles_center

        if len(centers1) > max_samples:
            idx1 = np.linspace(0, len(centers1) - 1, max_samples, dtype=int)
            centers1 = centers1[idx1]
        if len(centers2) > max_samples:
            idx2 = np.linspace(0, len(centers2) - 1, max_samples, dtype=int)
            centers2 = centers2[idx2]

        if centers1.size == 0 or centers2.size == 0:
            return box_gap

        diff = centers1[:, None, :] - centers2[None, :, :]
        norms = np.linalg.norm(diff, axis=2)
        return float(np.min(norms)) if norms.size > 0 else box_gap

    comps = components if components is not None else mesh.split(only_watertight=False)
    log.info("%d components found", len(comps))
    adj = {i: set() for i in range(len(comps))}

    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            if minkowski_gap(comps[i], comps[j]) <= eps:
                adj[i].add(j)
                adj[j].add(i)

    return adj, comps


def surface_faces_of_component(comp, orig, nudge=1.05):
    centers = comp.triangles_center
    normals = comp.face_normals

    test_out = orig.contains(centers + normals * nudge)
    test_in = orig.contains(centers - normals * nudge)

    surface_mask = test_in != test_out

    return surface_mask


def extract_surface_patches(comp,
                            orig,
                            nudge=1.05,
                            normal_tol_deg=5.0,
                            plane_tol=1e-3):
    surface_mask = surface_faces_of_component(comp, orig, nudge=nudge)

    face_normals = comp.face_normals
    face_centers = comp.triangles_center
    face_areas = comp.area_faces
    face_d = np.einsum('ij,ij->i', face_normals, face_centers)
    adjacency = comp.face_adjacency
    cos_tol = np.cos(np.deg2rad(normal_tol_deg))
    graph = defaultdict(list)

    for f0, f1 in adjacency:
        if not (surface_mask[f0] and surface_mask[f1]):
            continue

        n0 = face_normals[f0]
        n1 = face_normals[f1]

        if np.abs(np.dot(n0, n1)) < cos_tol:
            continue

        if np.abs(face_d[f0] - face_d[f1]) > plane_tol:
            continue

        graph[f0].append(f1)
        graph[f1].append(f0)

    surface_face_ids = np.where(surface_mask)[0]

    visited = set()
    patches = []

    for id in surface_face_ids:
        if id in visited:
            continue

        q = deque([id])
        visited.add(id)
        patch_faces = []

        while q:
            f = q.popleft()
            patch_faces.append(f)

            for nb in graph[f]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)

        patch_faces = np.array(patch_faces, dtype=int)
        patch_area = face_areas[patch_faces].sum()
        weights = face_areas[patch_faces]
        patch_normal = (face_normals[patch_faces] * weights[:, None]).sum(axis=0)
        norm = np.linalg.norm(patch_normal)
        if norm > 0:
            patch_normal = patch_normal / norm
        else:
            patch_normal = face_normals[patch_faces[0]]

        patch_centroid = (face_centers[patch_faces] * weights[:, None]).sum(axis=0) / max(weights.sum(), 1e-12)
        patch_d = np.dot(patch_normal, patch_centroid)
        tri_vids = comp.faces[patch_faces].reshape(-1)
        unique_vids = np.unique(tri_vids)
        patch_vertices = comp.vertices[unique_vids]

        patches.append({
            "faces": patch_faces,
            "normal": patch_normal,
            "d": patch_d,
            "area": patch_area,
            "centroid": patch_centroid,
            "vertex_ids": unique_vids,
            "vertices": patch_vertices,
        })

    return patches


def build_surface_patches_per_component(mesh,
                                        orig,
                                        nudge=1.05,
                                        normal_tol_deg=5.0,
                                        plane_tol=1e-3,
                                        components=None):
    comps = components if components is not None else mesh.split(only_watertight=False)
    patches_per_component = []

    for i, comp in enumerate(comps):
        patches = extract_surface_patches(
            comp,
            orig,
            nudge=nudge,
            normal_tol_deg=normal_tol_deg,
            plane_tol=plane_tol
        )
        patches_per_component.append(patches)
        log.debug("component %d: %d surface patches", i, len(patches))

    return comps, patches_per_component

class MeshHierarchyBuilder:
    def __init__(self,
                 total_samples=64000,
                 component_gap_eps=1e-5):
        if total_samples <= 0:
            raise ValueError("total_samples must be positive")
        self.total_samples = int(total_samples)
        self.component_gap_eps = component_gap_eps
        self._last_components = None
        self._last_coacd_mesh = None
        self._last_orig_mesh = None

    @property
    def last_components(self):
        return self._last_components

    @property
    def last_coacd_mesh(self):
        return self._last_coacd_mesh

    @property
    def last_orig_mesh(self):
        return self._last_orig_mesh

    def build(self, coacd_mesh, orig_mesh=None):
        self._last_coacd_mesh = coacd_mesh
        self._last_orig_mesh = orig_mesh
        adjacency, components = self._construct_adjacency_graph(
            coacd_mesh, eps=self.component_gap_eps)
        components, patches_per_component = self._build_surface_patches_per_component(
            coacd_mesh,
            orig_mesh if orig_mesh is not None else coacd_mesh,
            components=components)
        self._last_components = components
        component_features = [self._component_aabb_features(comp) for comp in components]
        flat_patches, component_to_patch_ids = self._flatten_patches(
            components, patches_per_component)
        log.info("Extracted %d surface patches across %d components",
                 len(flat_patches), len(components))
        if not flat_patches:
            raise ValueError("No surface patches available to build hierarchy")

        alignment_candidates = self._find_alignment_candidates(
            adjacency,
            component_features,
            patches_per_component,
            component_to_patch_ids)

        patch_counts = self._allocate_samples(flat_patches)
        data_level0 = self._sample_points_from_patches(flat_patches, patch_counts)
        point_cluster = self._build_cluster_from_super_index(
            data_level0.super_index, len(flat_patches))
        data_level1 = self._build_patch_level(
            flat_patches, component_to_patch_ids, point_cluster)
        data_level2 = self._build_component_level_from_patches(
            components, flat_patches, adjacency)
        levels = [data_level0, data_level1, data_level2]
        nag = NAG(levels, start_i_level=0)
        metadata = getattr(nag, "metadata", None) or {}
        metadata["alignment_candidates"] = alignment_candidates
        nag.metadata = metadata
        log.info("Identified %d alignment candidates", len(alignment_candidates))
        return nag

    def _construct_adjacency_graph(self, mesh, eps=None, components=None):
        eps = self.component_gap_eps if eps is None else eps

        def minkowski_gap(c1, c2):
            bmin1, bmax1 = c1.bounds
            bmin2, bmax2 = c2.bounds

            dx = max(bmin2[0] - bmax1[0], bmin1[0] - bmax2[0], 0.0)
            dy = max(bmin2[1] - bmax1[1], bmin1[1] - bmax2[1], 0.0)
            dz = max(bmin2[2] - bmax1[2], bmin1[2] - bmax2[2], 0.0)
            box_gap = float(np.sqrt(dx * dx + dy * dy + dz * dz))

            if box_gap > eps:
                return box_gap

            max_samples = 64

            centers1 = c1.triangles_center
            centers2 = c2.triangles_center

            if len(centers1) > max_samples:
                idx1 = np.linspace(0, len(centers1) - 1, max_samples, dtype=int)
                centers1 = centers1[idx1]
            if len(centers2) > max_samples:
                idx2 = np.linspace(0, len(centers2) - 1, max_samples, dtype=int)
                centers2 = centers2[idx2]

            if centers1.size == 0 or centers2.size == 0:
                return box_gap

            diff = centers1[:, None, :] - centers2[None, :, :]
            norms = np.linalg.norm(diff, axis=2)
            return float(np.min(norms)) if norms.size > 0 else box_gap

        comps = components if components is not None else mesh.split(only_watertight=False)
        log.info("%d components found", len(comps))

        adj = {i: set() for i in range(len(comps))}

        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                if minkowski_gap(comps[i], comps[j]) <= eps:
                    adj[i].add(j)
                    adj[j].add(i)

        return adj, comps

    # def _surface_faces_of_component(self, comp, orig, nudge=1.05):
    #     centers = comp.triangles_center
    #     normals = comp.face_normals

    #     test_out = orig.contains(centers + normals * nudge)
    #     test_in = orig.contains(centers - normals * nudge)

    #     return test_in != test_out

    def surface_faces_of_component(comp, orig, tol):
        centers = comp.triangles_center
        closest, dist, _ = orig.nearest.on_surface(centers)
        surface_mask = dist <= tol
        return surface_mask, dist, closest
    
    def mesh_diag(mesh):
        bmin, bmax = mesh.bounds
        return float(np.linalg.norm(bmax - bmin))

    def _extract_surface_patches(self,
                                 comp,
                                 orig,
                                 nudge=1.05,
                                 normal_tol_deg=5.0,
                                 plane_tol=1e-3):
        diag = self.mesh_diag(orig)
        tol = 2e-3 * diag

        surface_mask = self.surface_faces_of_component(comp, orig, tol=tol)

        face_normals = comp.face_normals
        face_centers = comp.triangles_center
        face_areas = comp.area_faces
        face_d = np.einsum('ij,ij->i', face_normals, face_centers)
        adjacency = comp.face_adjacency
        cos_tol = np.cos(np.deg2rad(normal_tol_deg))
        graph = defaultdict(list)

        for f0, f1 in adjacency:
            if not (surface_mask[f0] and surface_mask[f1]):
                continue

            n0 = face_normals[f0]
            n1 = face_normals[f1]

            if np.abs(np.dot(n0, n1)) < cos_tol:
                continue

            if np.abs(face_d[f0] - face_d[f1]) > plane_tol:
                continue

            graph[f0].append(f1)
            graph[f1].append(f0)

        surface_face_ids = np.where(surface_mask)[0]
        visited = set()
        patches = []

        for face_id in surface_face_ids:
            if face_id in visited:
                continue

            q = deque([face_id])
            visited.add(face_id)
            patch_faces = []

            while q:
                f = q.popleft()
                patch_faces.append(f)

                for nb in graph[f]:
                    if nb not in visited:
                        visited.add(nb)
                        q.append(nb)

            patch_faces = np.array(patch_faces, dtype=int)
            patch_area = face_areas[patch_faces].sum()
            weights = face_areas[patch_faces]
            patch_normal = (face_normals[patch_faces] * weights[:, None]).sum(axis=0)
            norm = np.linalg.norm(patch_normal)
            if norm > 0:
                patch_normal = patch_normal / norm
            else:
                patch_normal = face_normals[patch_faces[0]]

            patch_centroid = (face_centers[patch_faces] * weights[:, None]).sum(axis=0) / max(weights.sum(), 1e-12)
            patch_d = np.dot(patch_normal, patch_centroid)

            tri_vids = comp.faces[patch_faces].reshape(-1)
            unique_vids = np.unique(tri_vids)
            patch_vertices = comp.vertices[unique_vids]

            patches.append({
                "faces": patch_faces,
                "normal": patch_normal,
                "d": patch_d,
                "area": patch_area,
                "centroid": patch_centroid,
                "vertex_ids": unique_vids,
                "vertices": patch_vertices,
            })

        return patches

    def _build_surface_patches_per_component(self,
                                             mesh,
                                             orig,
                                             nudge=1.05,
                                             normal_tol_deg=5.0,
                                             plane_tol=1e-3,
                                             components=None):
        comps = components if components is not None else mesh.split(only_watertight=False)
        patches_per_component = []

        for i, comp in enumerate(comps):
            patches = self._extract_surface_patches(
                comp,
                orig,
                nudge=nudge,
                normal_tol_deg=normal_tol_deg,
                plane_tol=plane_tol
            )
            patches_per_component.append(patches)
            log.debug("component %d: %d surface patches", i, len(patches))

        return comps, patches_per_component

    @staticmethod
    def _component_aabb_features(comp):
        bmin, bmax = comp.bounds
        ext = bmax - bmin
        return {
            'bmin': bmin,
            'bmax': bmax,
            'extents': ext,
            'center': 0.5 * (bmin + bmax),
        }

    @staticmethod
    def _dominant_axis_from_normal(normal):
        return int(np.argmax(np.abs(normal)))

    @staticmethod
    def _plane_overlap(a0, a1, b0, b1):
        inter = max(0.0, min(a1, b1) - max(a0, b0))
        la = max(a1 - a0, 1e-12)
        lb = max(b1 - b0, 1e-12)
        return inter / min(la, lb)

    @staticmethod
    def _compare_extents(a, b, eps=1e-12):
        return min(a, b) / max(a, b, eps)

    @classmethod
    def _compare_comp_bounding_boxes(cls, feat_i, feat_j, axis):
        bmin_i, bmax_i, ext_i = feat_i["bmin"], feat_i["bmax"], feat_i["extents"]
        bmin_j, bmax_j, ext_j = feat_j["bmin"], feat_j["bmax"], feat_j["extents"]

        remaining = [0, 1, 2]
        remaining.remove(axis)
        a1, a2 = remaining

        size_match_1 = cls._compare_extents(ext_i[a1], ext_j[a1])
        size_match_2 = cls._compare_extents(ext_i[a2], ext_j[a2])

        overlap_1 = cls._plane_overlap(bmin_i[a1], bmax_i[a1], bmin_j[a1], bmax_j[a1])
        overlap_2 = cls._plane_overlap(bmin_i[a2], bmax_i[a2], bmin_j[a2], bmax_j[a2])

        if bmax_i[axis] < bmin_j[axis]:
            axis_gap = bmin_j[axis] - bmax_i[axis]
        elif bmax_j[axis] < bmin_i[axis]:
            axis_gap = bmin_i[axis] - bmax_j[axis]
        else:
            axis_gap = 0.0

        return {
            "axis": axis,
            "size_match": min(size_match_1, size_match_2),
            "size_match_axes": (size_match_1, size_match_2),
            "overlap": min(overlap_1, overlap_2),
            "overlap_axes": (overlap_1, overlap_2),
            "axis_gap": axis_gap,
        }

    @classmethod
    def patch_pair_alignment_score(cls, comp_feat_i, comp_feat_j, patch_i, patch_j,
                                   normal_cos_thresh=0.95,
                                   size_thresh=0.85,
                                   overlap_thresh=0.8,
                                   gap_thresh=1e-3):
        n1 = patch_i["normal"]
        n2 = patch_j["normal"]

        ndot = abs(np.dot(n1, n2))
        if ndot < normal_cos_thresh:
            return None

        axis_i = cls._dominant_axis_from_normal(n1)
        axis_j = cls._dominant_axis_from_normal(n2)
        if axis_i != axis_j:
            return None

        box_cmp = cls._compare_comp_bounding_boxes(comp_feat_i, comp_feat_j, axis_i)

        if box_cmp["size_match"] < size_thresh:
            return None
        if box_cmp["overlap"] < overlap_thresh:
            return None
        if box_cmp["axis_gap"] > gap_thresh:
            return None

        score = (
            0.25 * ndot +
            0.25 * box_cmp["size_match"] +
            0.25 * box_cmp["overlap"] +
            0.25 * (1.0 / (1.0 + box_cmp["axis_gap"]))
        )

        return {
            "score": score,
            "axis": axis_i,
            "normal_agreement": ndot,
            **box_cmp
        }

    def _find_alignment_candidates(self,
                                   adjacency,
                                   component_features,
                                   patches_per_component,
                                   component_to_patch_ids,
                                   gap_thresh=1e-2):
        candidates = []
        patch_global_lookup = [
            component_to_patch_ids[i][:len(patches_per_component[i])]
            for i in range(len(component_to_patch_ids))
        ]

        for i, neighbors in adjacency.items():
            patches_i = patches_per_component[i]
            if not patches_i:
                continue
            for j in sorted(neighbors):
                if j <= i:
                    continue
                patches_j = patches_per_component[j]
                if not patches_j:
                    continue

                best = None
                best_idx = (-1, -1)
                for local_i, patch_i in enumerate(patches_i):
                    for local_j, patch_j in enumerate(patches_j):
                        score = self.patch_pair_alignment_score(
                            component_features[i],
                            component_features[j],
                            patch_i,
                            patch_j,
                            gap_thresh=gap_thresh)
                        if score is None:
                            continue
                        if best is None or score["score"] > best["score"]:
                            best = score
                            best_idx = (local_i, local_j)

                if best is None:
                    continue

                patch_global_i = None
                patch_global_j = None
                if 0 <= best_idx[0] < len(patch_global_lookup[i]):
                    patch_global_i = int(patch_global_lookup[i][best_idx[0]])
                if 0 <= best_idx[1] < len(patch_global_lookup[j]):
                    patch_global_j = int(patch_global_lookup[j][best_idx[1]])

                candidate = {
                    "components": (i, j),
                    "patch_local_indices": best_idx,
                    "patch_global_indices": (patch_global_i, patch_global_j),
                    "score": float(best["score"]),
                    "axis": int(best["axis"]),
                    "axis_gap": float(best["axis_gap"]),
                    "size_match": float(best["size_match"]),
                    "overlap": float(best["overlap"]),
                    "normal_agreement": float(best["normal_agreement"]),
                    "size_match_axes": tuple(float(v) for v in best["size_match_axes"]),
                    "overlap_axes": tuple(float(v) for v in best["overlap_axes"]),
                }
                candidates.append(candidate)
                log.info(
                    "Alignment candidate (%d, %d): score=%.4f axis=%d gap=%.4g",
                    i,
                    j,
                    candidate["score"],
                    candidate["axis"],
                    candidate["axis_gap"],
                )

        candidates.sort(key=lambda item: item["score"], reverse=True)
        return candidates

    @staticmethod
    def _color_mesh(mesh, color):
        result = mesh.copy()
        colors = np.tile(np.array(color, dtype=np.uint8), (len(result.faces), 1))
        result.visual.face_colors = colors
        return result

    @classmethod
    def show_merge_candidate(cls, all_comps, candidate_ids, whole_mesh=None):
        vis = []

        if whole_mesh is not None:
            base = whole_mesh.copy()
            base.visual.face_colors = np.tile(
                np.array([180, 180, 180, 80], dtype=np.uint8),
                (len(base.faces), 1)
            )
            vis.append(base)

        palette = [
            [255, 0, 0, 255],
            [0, 0, 255, 255],
            [0, 255, 0, 255],
            [255, 255, 0, 255],
            [255, 0, 255, 255],
            [0, 255, 255, 255],
        ]

        for k, cid in enumerate(candidate_ids):
            comp = cls._color_mesh(all_comps[cid], palette[k % len(palette)])
            vis.append(comp)

        scene = trimesh.Scene(vis)
        scene.show()

    @staticmethod
    def _parse_vector(text, fallback=None):
        if text is None:
            return np.array(fallback if fallback is not None else [0.0, 0.0, 0.0], dtype=float)
        vals = [float(v) for v in text.strip().split()]
        if len(vals) == 0:
            return np.array(fallback if fallback is not None else [0.0, 0.0, 0.0], dtype=float)
        if len(vals) != 3:
            raise ValueError(f"Expected 3 values, got {vals}")
        return np.array(vals, dtype=float)

    @classmethod
    def load_object_mesh_from_urdf(cls, object_dir, use_collision=False, process=False):
        object_dir = Path(object_dir)
        urdf_path = object_dir / "mobility.urdf"
        if not urdf_path.exists():
            raise FileNotFoundError(f"URDF file not found at {urdf_path}")

        tree = ET.parse(urdf_path)
        root = tree.getroot()

        meshes = []
        metadata = []
        face_offset = 0

        def _load_mesh(mesh_tag, origin_tag, link_name, geom_name):
            nonlocal face_offset
            filename = mesh_tag.attrib.get("filename")
            if filename is None:
                return
            mesh_path = object_dir / filename
            if not mesh_path.exists():
                log.warning("Mesh file %s referenced from URDF is missing", mesh_path)
                return
            raw = trimesh.load_mesh(mesh_path, process=process)
            if isinstance(raw, trimesh.Scene):
                raw = trimesh.util.concatenate(tuple(raw.geometry.values()))
            elif isinstance(raw, list):
                raw = trimesh.util.concatenate(raw)
            mesh = raw.copy()
            xyz = cls._parse_vector(origin_tag.attrib.get("xyz") if origin_tag is not None else None)
            rpy = cls._parse_vector(origin_tag.attrib.get("rpy") if origin_tag is not None else None)
            transform = euler_matrix(rpy[0], rpy[1], rpy[2], axes='sxyz')
            transform[:3, 3] = xyz
            scale = mesh_tag.attrib.get("scale")
            if scale is not None:
                scale_vals = cls._parse_vector(scale)
                scale_mat = np.eye(4)
                scale_mat[0, 0], scale_mat[1, 1], scale_mat[2, 2] = scale_vals
                transform = transform @ scale_mat
            mesh.apply_transform(transform)
            meshes.append(mesh)
            metadata.append({
                "link": link_name,
                "geom_name": geom_name,
                "mesh_path": str(mesh_path),
                "face_offset": face_offset,
                "face_count": len(mesh.faces),
            })
            face_offset += len(mesh.faces)

        for link in root.findall('link'):
            link_name = link.attrib.get('name', '')
            tag_name = 'collision' if use_collision else 'visual'
            nodes = link.findall(tag_name)
            if not nodes and not use_collision:
                nodes = link.findall('collision')
            for node in nodes:
                geometry = node.find('geometry')
                if geometry is None:
                    continue
                mesh_tag = geometry.find('mesh')
                if mesh_tag is None:
                    continue
                origin = node.find('origin')
                geom_name = node.attrib.get('name', f"{tag_name}-{link_name}")
                _load_mesh(mesh_tag, origin, link_name, geom_name)

        if not meshes:
            raise RuntimeError(f"No meshes could be reconstructed from {urdf_path}")

        combined = trimesh.util.concatenate(meshes)
        return combined, metadata

    @staticmethod
    def _build_cluster_from_super_index(super_index, num_super_nodes):
        super_index = torch.as_tensor(super_index, dtype=torch.long)
        pointer = torch.zeros(num_super_nodes + 1, dtype=torch.long)
        if super_index.numel() == 0:
            points = torch.empty(0, dtype=torch.long)
        else:
            order = torch.argsort(super_index)
            sorted_super = super_index[order]
            counts = torch.bincount(sorted_super, minlength=num_super_nodes)
            pointer[1:] = torch.cumsum(counts, dim=0)
            points = order
        return Cluster(pointer, points)

    @staticmethod
    def _adjacency_to_edge_index(adj, num_nodes):
        edges = []
        for i, neigh in adj.items():
            for j in neigh:
                edges.append((i, j))
        if not edges:
            return torch.empty((2, 0), dtype=torch.long)
        edge_index = torch.as_tensor(edges, dtype=torch.long).T
        return edge_index

    @classmethod
    def run_coacd_pipeline(cls, object_dir: Path, coacd_kwargs: dict, verbose: bool) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
        try:
            from coacd_partnet import (
                CoACDPreparationError,
                CoACDRunError,
                generate_coacd_hulls,
            )

            try:
                full_mesh, hull_meshes, _ = generate_coacd_hulls(
                    object_dir, coacd_kwargs, verbose=verbose)
            except CoACDPreparationError as exc:
                raise RuntimeError(f"Failed to prepare object meshes: {exc}") from exc
            except CoACDRunError as exc:
                raise RuntimeError(f"CoACD failed for {object_dir}: {exc}") from exc

            combined = trimesh.util.concatenate(hull_meshes)
            return full_mesh, combined

        except ImportError:
            from coacd_partnet import process_object

            output_root = object_dir.parents[2] / "coacd_out" \
                if len(object_dir.parents) >= 3 else object_dir.parent / "coacd_out"
            output_root.mkdir(parents=True, exist_ok=True)

            ok = process_object(object_dir, output_root, coacd_kwargs)
            if not ok:
                raise RuntimeError(f"CoACD processing failed for {object_dir}")

            glb_path = output_root / object_dir.name / "coacd_hulls.glb"
            if not glb_path.exists():
                raise RuntimeError(f"Expected CoACD output not found: {glb_path}")

            full_mesh, _ = cls.load_object_mesh_from_urdf(object_dir)
            combined = trimesh.load_mesh(str(glb_path), process=False)
            return full_mesh, combined

    def _flatten_patches(self, components, patches_per_component):
        if len(components) != len(patches_per_component):
            raise ValueError("Components and patch lists must align")

        flat = []
        component_to_patch_ids = [[] for _ in range(len(components))]

        for cid, (comp, comp_patches) in enumerate(zip(components, patches_per_component)):
            entries = comp_patches if comp_patches else [self._make_fallback_patch(comp)]
            for patch in entries:
                mesh = self._patch_to_mesh(comp, patch)
                if mesh.faces.shape[0] == 0:
                    mesh = comp
                centroid = patch.get("centroid", comp.center_mass)
                normal = patch.get("normal")
                if normal is None:
                    normals = mesh.face_normals
                    normal = normals.mean(axis=0) if normals.size else np.array([0.0, 0.0, 1.0])
                normal = np.asarray(normal, dtype=float)
                norm = np.linalg.norm(normal)
                if norm > 0:
                    normal = normal / norm
                area = float(max(patch.get("area", mesh.area), 1e-8))
                flat.append({
                    "component_id": cid,
                    "mesh": mesh,
                    "centroid": np.asarray(centroid, dtype=float),
                    "normal": normal,
                    "area": area,
                })
                component_to_patch_ids[cid].append(len(flat) - 1)

        return flat, component_to_patch_ids

    @staticmethod
    def _make_fallback_patch(component):
        return {
            "faces": None,
            "centroid": component.center_mass,
            "normal": None,
            "area": component.area,
        }

    @staticmethod
    def _patch_to_mesh(component, patch):
        faces = patch.get("faces")
        if faces is None:
            return component
        faces = np.asarray(faces, dtype=int)
        if faces.size == 0:
            return component
        return component.submesh([faces], append=True, repair=False)

    def _allocate_samples(self, patches):
        areas = np.array([p["area"] for p in patches], dtype=float)
        total_area = float(areas.sum())
        if total_area <= 0:
            weights = np.full_like(areas, 1.0 / len(patches))
        else:
            weights = areas / total_area
        expected = weights * self.total_samples
        counts = np.floor(expected).astype(int)
        remainder = self.total_samples - counts.sum()
        if remainder > 0:
            order = np.argsort(expected - counts)[::-1]
            for idx in order[:remainder]:
                counts[idx] += 1
        elif remainder < 0:
            order = np.argsort(counts - expected)[::-1]
            for idx in order:
                if remainder == 0:
                    break
                if counts[idx] == 0:
                    continue
                counts[idx] -= 1
                remainder += 1
        return counts

    def _sample_points_from_patches(self, patches, counts):
        pts_list = []
        normals_list = []
        patch_ids = []
        component_labels = []
        for pid, (patch, num) in enumerate(zip(patches, counts)):
            if num <= 0:
                continue
            mesh = patch["mesh"]
            samples, face_idx = trimesh.sample.sample_surface(mesh, int(num))
            pts_list.append(samples)
            normals = mesh.face_normals[face_idx]
            normals_list.append(normals)
            patch_ids.append(np.full(int(num), pid, dtype=np.int64))
            component_labels.append(
                np.full(int(num), patch["component_id"], dtype=np.int64))
        if not pts_list:
            raise ValueError("Failed to sample any points from patches")
        points = np.concatenate(pts_list, axis=0)
        normals = np.concatenate(normals_list, axis=0)
        patch_super_index = np.concatenate(patch_ids, axis=0)
        component_index = np.concatenate(component_labels, axis=0)
        data = Data(
            pos=torch.from_numpy(points).float(),
            normal=torch.from_numpy(normals).float(),
            y=torch.from_numpy(component_index).long(),
            component_index=torch.from_numpy(component_index).long(),
            patch_index=torch.from_numpy(patch_super_index).long(),
            super_index=torch.from_numpy(patch_super_index).long())
        return data

    def _build_patch_level(self, patches, component_to_patch_ids, cluster):
        centers = torch.from_numpy(
            np.stack([p["centroid"] for p in patches], axis=0)).float()
        normals = torch.from_numpy(
            np.stack([p["normal"] for p in patches], axis=0)).float()
        areas = torch.from_numpy(
            np.array([p["area"] for p in patches], dtype=np.float32))
        component_index = torch.tensor(
            [p["component_id"] for p in patches], dtype=torch.long)
        edge_index = self._build_patch_edge_index(component_to_patch_ids, len(patches))
        data = Data(
            pos=centers,
            normal=normals,
            area=areas,
            component_index=component_index,
            super_index=component_index,
            sub=cluster,
            edge_index=edge_index)
        return data

    def _build_component_level_from_patches(self, components, patches, adjacency):
        centers = torch.from_numpy(np.vstack([c.center_mass for c in components])).float()
        node_size = torch.tensor([len(c.vertices) for c in components], dtype=torch.long)
        patch_component_ids = torch.tensor(
            [p["component_id"] for p in patches], dtype=torch.long)
        cluster = self._build_cluster_from_super_index(patch_component_ids, len(components))
        edge_index = self._adjacency_to_edge_index(adjacency, len(components))
        data = Data(
            pos=centers,
            node_size=node_size,
            sub=cluster,
            edge_index=edge_index)
        return data

    @staticmethod
    def _build_patch_edge_index(component_to_patch_ids, num_patches):
        edges = []
        for patch_ids in component_to_patch_ids:
            if len(patch_ids) < 2:
                continue
            for i in range(len(patch_ids)):
                for j in range(i + 1, len(patch_ids)):
                    a = patch_ids[i]
                    b = patch_ids[j]
                    edges.append((a, b))
                    edges.append((b, a))
        if not edges:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(edges, dtype=torch.long).t()
