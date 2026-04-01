import os
import sys
import json
import torch
import logging
import numpy as np
import os.path as osp
from typing import List, Dict, Optional
from collections import defaultdict

from src.data import Data, InstanceData
from src.datasets.base import BaseDataset
from src.utils import to_float_rgb

DIR = os.path.dirname(os.path.realpath(__file__))
log = logging.getLogger(__name__)

__all__ = ['PartNetMobility']


MOTION_JOINT_TYPE_TO_CODE = {
    'hinge': 0,
    'slider': 1,
    'prismatic': 2,
}


########################################################################
#                          Label Mapping Utils                         #
########################################################################

def _parse_mobility_json(path: str) -> Dict[int, str]:
    """Return {part_id: part_name} from a single mobility_v2.json.

    Handles both the older dict-with-'parts' format and the newer
    list-of-joints format.
    """
    with open(path, 'r') as f:
        mob = json.load(f)
    id_to_name: Dict[int, str] = {}
    if isinstance(mob, list):
        for joint in mob:
            for part in joint.get('parts', []):
                if 'id' in part and 'name' in part:
                    id_to_name[int(part['id'])] = part['name']
    elif isinstance(mob, dict):
        for part in mob.get('parts', []):
            if 'id' in part and 'name' in part:
                id_to_name[int(part['id'])] = part['name']
    return id_to_name


def load_label_mapping(mapping_file: str) -> Dict[str, int]:
    """Load a global name -> class_idx mapping from a JSON file.

    :param mapping_file: str
        Path to JSON file with {part_name: class_idx} entries
    :return: dict
        Mapping from part name (str) to semantic class index (int)
    """
    if not osp.exists(mapping_file):
        log.warning(f"Label mapping file not found: {mapping_file}")
        return {}
    with open(mapping_file, 'r') as f:
        mapping = json.load(f)
    return {str(k): int(v) for k, v in mapping.items()}


def create_global_name_mapping(
        raw_dir: str,
        output_mapping_path: Optional[str] = None
) -> Dict[str, int]:
    """Scan every object sub-directory in *raw_dir*, collect all unique part
    names from their mobility_v2.json files, and assign stable alphabetically-
    sorted class indices.

    This produces a *dataset-wide* mapping so that the same part name (e.g.
    'wheel') always resolves to the same class index regardless of which
    object is being processed.  Part IDs are local to each object and are
    NOT used as keys.

    :param raw_dir: str
        Root raw directory containing per-object sub-folders.
    :param output_mapping_path: str, optional
        If provided, persist the mapping as a JSON file.
    :return: dict
        Mapping from part name (str) to class index (int).
    """
    all_names: set = set()
    items = [i for i in sorted(os.listdir(raw_dir))
             if osp.exists(osp.join(raw_dir, i, 'mobility_v2.json'))]
    log.info(f"Scanning {len(items)} object(s) in {raw_dir} for part names...")
    for item in items:
        mob_json = osp.join(raw_dir, item, 'mobility_v2.json')
        try:
            id_to_name = _parse_mobility_json(mob_json)
            new_names = set(id_to_name.values()) - all_names
            if new_names:
                log.info(
                    f"  [{item}] +{len(new_names)} new name(s): "
                    + ", ".join(sorted(new_names))
                    + f"  (total so far: {len(all_names) + len(new_names)})")
                all_names.update(new_names)
        except Exception as exc:
            log.warning(f"Could not parse {mob_json}: {exc}")

    name_mapping = {name: idx for idx, name in enumerate(sorted(all_names))}
    log.info(
        f"Scan complete. {len(name_mapping)} unique part class(es) found:\n  "
        + "\n  ".join(f"{idx:3d}  {name}" for name, idx in sorted(name_mapping.items(), key=lambda x: x[1])))

    if output_mapping_path:
        parent = osp.dirname(output_mapping_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_mapping_path, 'w') as f:
            json.dump(name_mapping, f, indent=2)
        log.info(f"Global name mapping saved to {output_mapping_path}")

    log.info(
        f"Created global name mapping with {len(name_mapping)} classes "
        f"from {raw_dir}")
    return name_mapping


def _scan_class_object_counts(raw_dir: str) -> Dict[str, int]:
    """Return {part_name: num_objects_containing_it} by scanning all
    mobility_v2.json files under *raw_dir*.  Each name is counted at most
    once per object, regardless of how many parts share the same name.
    """
    obj_counts: Dict[str, int] = defaultdict(int)
    for item in sorted(os.listdir(raw_dir)):
        mob_json = osp.join(raw_dir, item, 'mobility_v2.json')
        if not osp.exists(mob_json):
            continue
        try:
            id_to_name = _parse_mobility_json(mob_json)
            for name in set(id_to_name.values()):
                obj_counts[name] += 1
        except Exception as exc:
            log.warning(f"Could not parse {mob_json}: {exc}")
    return dict(obj_counts)


def _build_top_k_label_mapping(
        k: int,
        raw_dir: str,
) -> tuple:
    """Select the *k* most object-frequent part names, assign them
    alphabetically-sorted indices 0..k-1, cache to
    ``{raw_dir}/label_mapping_top{k}.json``, and return
    ``(mapping_dict, top_k_name_set)``.

    The cache file is loaded on subsequent calls without re-scanning.
    """
    cache_path = osp.join(raw_dir, f'label_mapping_top{k}.json')

    if osp.exists(cache_path):
        mapping = load_label_mapping(cache_path)
        log.info(f"Loaded top-{k} label mapping from {cache_path}")
        return mapping, set(mapping.keys())

    # Scan to find per-class object counts
    obj_counts = _scan_class_object_counts(raw_dir)
    top_k_names = sorted(
        sorted(obj_counts, key=lambda n: obj_counts[n], reverse=True)[:k]
    )  # sort alphabetically for stable index assignment
    mapping = {name: idx for idx, name in enumerate(top_k_names)}
    log.info(
        f"Top-{k} classes by object count:\n  "
        + "\n  ".join(
            f"{idx:3d}  {name}  ({obj_counts[name]} objects)"
            for name, idx in sorted(mapping.items(), key=lambda x: x[1])
        )
    )

    os.makedirs(osp.dirname(cache_path) or '.', exist_ok=True)
    with open(cache_path, 'w') as f:
        json.dump(mapping, f, indent=2)
    log.info(f"Top-{k} label mapping saved to {cache_path}")
    return mapping, set(top_k_names)


def _object_has_any_class(obj_dir: str, name_set: set) -> bool:
    """Return True if the object's mobility_v2.json contains any name
    that is in *name_set*."""
    mob_json = osp.join(obj_dir, 'mobility_v2.json')
    if not osp.exists(mob_json):
        return False
    try:
        id_to_name = _parse_mobility_json(mob_json)
        return bool(set(id_to_name.values()) & name_set)
    except Exception:
        return False


def read_point_cloud_file(points_file: str) -> np.ndarray:
    """Read point cloud from TXT file.
    
    Expected format:
    X Y Z | Normal_X Normal_Y Normal_Z | R G B Alpha
    (10000 points, one per row)
    
    :param points_file: str
        Path to the points file
    :return: np.ndarray
        Array of shape (N, 13) with columns:
        [X, Y, Z, Nx, Ny, Nz, R, G, B, A, ...]
    """
    if not osp.exists(points_file):
        raise FileNotFoundError(f"Points file not found: {points_file}")
    
    points = np.loadtxt(points_file, dtype=np.float32)
    
    if points.ndim == 1:
        points = points.reshape(1, -1)
    
    return points


def read_labels_file(labels_file: str) -> np.ndarray:
    """Read semantic labels from TXT file.
    
    Expected format:
    One label per line (10000 labels total)
    Labels are part IDs (e.g., 88, 105, 83, etc.)
    
    :param labels_file: str
        Path to the labels file
    :return: np.ndarray
        Array of shape (N,) with semantic labels
    """
    if not osp.exists(labels_file):
        raise FileNotFoundError(f"Labels file not found: {labels_file}")
    
    labels = np.loadtxt(labels_file, dtype=np.int32)
    
    return labels


def _iter_mobility_nodes(node):
    if isinstance(node, list):
        for child in node:
            yield from _iter_mobility_nodes(child)
        return
    if not isinstance(node, dict):
        return
    yield node
    for child in node.get('children', []):
        yield from _iter_mobility_nodes(child)


def _extract_motion_entries(mobility_data):
    entries = []
    for node in _iter_mobility_nodes(mobility_data):
        joint_type = node.get('joint')
        axis = node.get('jointData', {}).get('axis')
        if axis is None:
            continue
        parts = [p.get('id') for p in node.get('parts', []) if 'id' in p]
        if not parts:
            continue
        entries.append({
            'id': node.get('id'),
            'joint': joint_type,
            'origin': axis.get('origin'),
            'direction': axis.get('direction'),
            'parts': parts,
        })
    return entries


########################################################################
#                          PartNetMobility Dataset                     #
########################################################################

class PartNetMobility(BaseDataset):
    """PartNetMobility dataset for part-level semantic segmentation.
    
    The PartNetMobility dataset contains 3D point clouds with part-level
    semantic annotations for articulated objects. Each point cloud includes:
    - 3D coordinates (XYZ)
    - Surface normals (Nx, Ny, Nz)
    - RGB color and alpha channel
    - Semantic label (part ID)
    
    Expected raw directory structure:
    ```
    raw/
    ├── data/
    │   ├── object_0001/
    │   │   ├── sample-points-all-pts-nor-rgba-10000.txt
    │   │   └── sample-points-all-label-10000.txt
    │   ├── object_0002/
    │   └── ...
    ├── mobility_v2.json  (optional, for creating label mapping)
    └── label_mapping.json (mapping from part_id -> semantic_class)
    ```
    
    :param root: str
        Root directory where the dataset should be saved
    :param stage: {'train', 'val', 'test', 'trainval'}
        Data split to use
    :param transform: Transform, optional
        Preprocessing transform
    :param pre_transform: Transform, optional
        Pre-processing transform (applied once)
    :param pre_filter: Transform, optional
        Pre-filtering (applied once)
    :param on_device_transform: Transform, optional
        On-device transformation
    :param label_mapping_file: str, optional
        Path to JSON file with part_id -> semantic_class mapping
    :param create_label_mapping: bool
        Whether to create label mapping from mobility_v2.json if it doesn't exist
    """
    
    def __init__(
        self,
        root,
        *args,
        label_mapping_file: Optional[str] = None,
        create_label_mapping: bool = True,
        top_k_classes: Optional[int] = None,
        coacd_output_dir: Optional[str] = None,
        coacd_mesh_filename: str = 'coacd_hulls.glb',
        coacd_only: bool = False,
        max_clouds: Optional[int] = None,
        restrict_cloud_ids: Optional[List[str]] = None,
        **kwargs
    ):
        self.label_mapping_file = label_mapping_file
        self.create_label_mapping = create_label_mapping
        self.top_k_classes = top_k_classes
        self._label_mapping = None
        self._class_names = None
        self._top_k_names: Optional[set] = None
        self.coacd_output_dir = coacd_output_dir
        self.coacd_mesh_filename = coacd_mesh_filename
        self.coacd_only = coacd_only
        self.max_clouds = max_clouds
        self.restrict_cloud_ids = set(map(str, restrict_cloud_ids)) \
            if restrict_cloud_ids is not None else None
        self._motion_cache: Dict[str, List[Dict]] = {}
        self._filtered_cloud_ids: Optional[List[str]] = None
        raw_dir = osp.join(root, 'raw')
        # Store root before super().__init__ so all_base_cloud_ids can
        # compute raw_dir during check_cloud_ids(), which is called
        # before PyG's __init__ sets self.root.
        self._data_root = root
        # Build/load top-k mapping eagerly so it is available during
        # all_base_cloud_ids (called inside super().__init__).
        if top_k_classes is not None and osp.exists(raw_dir):
            mapping, self._top_k_names = _build_top_k_label_mapping(
                top_k_classes, raw_dir)
            self._label_mapping = mapping

        self._filtered_cloud_ids = self._collect_filtered_cloud_ids(raw_dir)
        num_clouds = len(self._filtered_cloud_ids)
        val_mixed = kwargs.pop('val_mixed_in_train', False)
        test_mixed = kwargs.pop('test_mixed_in_val', False)
        forced_flags = []
        if num_clouds == 1 and not val_mixed:
            val_mixed = True
            forced_flags.append('val_mixed_in_train')
        if 0 < num_clouds <= 2 and not test_mixed:
            test_mixed = True
            forced_flags.append('test_mixed_in_val')
        if forced_flags:
            log.warning(
                "Only %d PartNetMobility cloud(s) available after filtering (%s). "
                "Forcing %s=True so stage splits can reuse IDs.",
                num_clouds,
                ', '.join(self._filtered_cloud_ids),
                ', '.join(forced_flags),
            )

        super().__init__(
            root,
            *args,
            val_mixed_in_train=val_mixed,
            test_mixed_in_val=test_mixed,
            **kwargs)

    @property
    def data_subdir_name(self) -> str:
        """Return empty string so `root` == `data_dir` and PyG sets
        `raw_dir = data_dir/raw/` directly, matching the on-disk layout::

            <data_dir>/raw/<object_id>/point_sample/...
        """
        return ''

    def _load_or_create_label_mapping(self) -> Dict[int, int]:
        """Load label mapping or create it from mobility_v2.json."""
        if self._label_mapping is not None:
            return self._label_mapping

        # 0. top_k_classes mode: mapping was already built in __init__,
        #    but if raw_dir didn't exist then we try again .
        if self.top_k_classes is not None:
            cache_path = osp.join(self.raw_dir, f'label_mapping_top{self.top_k_classes}.json')
            if osp.exists(cache_path):
                self._label_mapping = load_label_mapping(cache_path)
                return self._label_mapping
            mapping, self._top_k_names = _build_top_k_label_mapping(
                self.top_k_classes, self.raw_dir)
            self._label_mapping = mapping
            return self._label_mapping

        # 1. Try an explicit file path supplied via config
        if self.label_mapping_file and osp.exists(self.label_mapping_file):
            self._label_mapping = load_label_mapping(self.label_mapping_file)
            log.info(f"Loaded label mapping from {self.label_mapping_file}")
            return self._label_mapping

        # 2. Try label_mapping.json at the top of raw_dir
        top_mapping = osp.join(self.raw_dir, 'label_mapping.json')
        if osp.exists(top_mapping):
            self._label_mapping = load_label_mapping(top_mapping)
            log.info(f"Loaded label mapping from {top_mapping}")
            return self._label_mapping

        # 3. Scan ALL object sub-directories, aggregate every unique part name,
        #    and build a dataset-wide name -> class_idx mapping.
        if self.create_label_mapping and osp.exists(self.raw_dir):
            self._label_mapping = create_global_name_mapping(
                self.raw_dir, output_mapping_path=top_mapping)
            return self._label_mapping

        # 4. Fallback — no mapping available
        log.warning(
            "No label mapping found. Provide label_mapping.json in "
            f"{self.raw_dir} or set label_mapping_file in the config.")
        self._label_mapping = {}
        return self._label_mapping
    
    def _load_part_id_to_name(self) -> Dict[int, str]:
        """Read part_id -> name from the first mobility_v2.json found in raw_dir."""
        if not osp.exists(self.raw_dir):
            return {}
        for item in sorted(os.listdir(self.raw_dir)):
            mob_json = osp.join(self.raw_dir, item, 'mobility_v2.json')
            if not osp.exists(mob_json):
                continue
            with open(mob_json) as f:
                mob = json.load(f)
            id_to_name = {}
            if isinstance(mob, list):
                for joint in mob:
                    for part in joint.get('parts', []):
                        if 'id' in part and 'name' in part:
                            id_to_name[int(part['id'])] = part['name']
            elif isinstance(mob, dict):
                for part in mob.get('parts', []):
                    if 'id' in part and 'name' in part:
                        id_to_name[int(part['id'])] = part['name']
            if id_to_name:
                return id_to_name
        return {}

    @property
    def class_names(self) -> List[str]:
        """Return class names for PartNetMobility dataset.

        Names come from mobility_v2.json (e.g. 'wheel', 'seat_soft_surface').
        When several part IDs map to the same class index the first name is used.
        Last entry is always 'void'.
        """
        if self._class_names is not None:
            return self._class_names

        mapping = self._load_or_create_label_mapping()

        if not mapping:
            log.warning("Using default class names. Consider providing label mapping.")
            self._class_names = ['part_' + str(i) for i in range(100)]
            return self._class_names

        # The global mapping stores {name: class_idx} directly — no extra
        # mobility JSON lookup needed.
        num_classes = max(mapping.values()) + 1
        class_names = [f'part_{i}' for i in range(num_classes)]
        for part_name, class_idx in mapping.items():
            class_names[class_idx] = part_name
        class_names.append('void')

        self._class_names = class_names
        return self._class_names
    
    @property
    def num_classes(self) -> int:
        """Number of semantic classes (excluding void class)."""
        return len(self.class_names) - 1
    
    @property
    def stuff_classes(self) -> List[int]:
        """Classes that represent amorphous regions (not objects).
        
        By convention, the last class (num_classes) is the void/unlabeled class.
        """
        return [self.num_classes]  # Only void class
    
    @property
    def class_colors(self):
        """Generate visually distinct colors for each class using the HSV colormap.

        Returns a list of ``[R, G, B]`` triples (0-255) with length
        ``num_classes`` (void is NOT included, matching the S3DIS convention).
        """
        import colorsys
        n = self.num_classes
        colors = []
        for i in range(n):
            # Spread hues evenly; use golden-ratio offset for better separation
            h = (i * 0.618033988749895) % 1.0
            s = 0.75 if i % 2 == 0 else 0.55
            v = 0.90 if i % 3 != 2 else 0.70
            r, g, b = colorsys.hsv_to_rgb(h, s, v)
            colors.append([int(r * 255), int(g * 255), int(b * 255)])
        # Append a grey color for the void class (index num_classes)
        colors.append([128, 128, 128])
        return colors

    def _collect_filtered_cloud_ids(self, raw_dir: str) -> List[str]:
        """Scan raw_dir, apply filters, and cache resulting cloud IDs."""
        if not osp.exists(raw_dir):
            log.warning(f"Raw directory not found: {raw_dir}")
            return []

        cloud_ids = []
        for item in sorted(os.listdir(raw_dir)):
            item_path = osp.join(raw_dir, item)
            if not osp.isdir(item_path):
                continue
            sample_dir = osp.join(item_path, 'point_sample')
            points_file = osp.join(
                sample_dir, 'sample-points-all-pts-nor-rgba-10000.txt')
            labels_file = osp.join(
                sample_dir, 'sample-points-all-label-10000.txt')
            if osp.exists(points_file) and osp.exists(labels_file):
                cloud_ids.append(item)

        if self._top_k_names:
            cloud_ids = [
                c for c in cloud_ids
                if _object_has_any_class(osp.join(raw_dir, c), self._top_k_names)
            ]
            log.info(
                f"top_k_classes={self.top_k_classes}: "
                f"{len(cloud_ids)} object(s) retained after filtering.")

        if self.restrict_cloud_ids is not None:
            cloud_ids = [c for c in cloud_ids if c in self.restrict_cloud_ids]
            log.info(
                "restrict_cloud_ids: %d object(s) retained",
                len(cloud_ids))

        if self.coacd_only and self.coacd_output_dir:
            cloud_ids = [
                c for c in cloud_ids
                if osp.exists(osp.join(
                    self.coacd_output_dir,
                    c,
                    self.coacd_mesh_filename))]
            log.info(
                "coacd_only=True: %d object(s) retained with CoACD mesh",
                len(cloud_ids))

        if self.max_clouds is not None:
            cloud_ids = cloud_ids[:max(0, int(self.max_clouds))]
            log.info(
                "max_clouds=%s: %d object(s) retained",
                self.max_clouds,
                len(cloud_ids))

        return cloud_ids

    def _ensure_filtered_cloud_ids(self) -> List[str]:
        if self._filtered_cloud_ids is None:
            raw_dir = osp.join(self._data_root, 'raw')
            self._filtered_cloud_ids = self._collect_filtered_cloud_ids(raw_dir)
        return self._filtered_cloud_ids
    
    @property
    def all_base_cloud_ids(self) -> dict:
        """Dictionary holding lists of cloud IDs for each stage.

        Scans raw_dir for object folders containing a point_sample/
        subdirectory with the required .txt files, then splits them
        into train / val / test (80 / 10 / 10 % rounded).

        Expected structure::

            raw/
            └── <object_id>/
                └── point_sample/
                    ├── sample-points-all-pts-nor-rgba-10000.txt
                    └── sample-points-all-label-10000.txt
        """
        # all_base_cloud_ids may be called before PyG sets self.root
        # (during BaseDataset.__init__ → check_cloud_ids()), so we
        # derive raw_dir from the stored _data_root instead.
        cloud_ids = list(self._ensure_filtered_cloud_ids())
        n = len(cloud_ids)
        if n == 0:
            return {'train': [], 'val': [], 'test': []}

        # Simple deterministic split: last item → test, second-to-last → val
        if n == 1:
            return {'train': cloud_ids, 'val': cloud_ids, 'test': cloud_ids}
        if n == 2:
            return {'train': cloud_ids[:1], 'val': cloud_ids[1:], 'test': cloud_ids[1:]}

        n_test = max(1, n // 10)
        n_val = max(1, n // 10)
        n_train = n - n_val - n_test
        return {
            'train': cloud_ids[:n_train],
            'val': cloud_ids[n_train:n_train + n_val],
            'test': cloud_ids[n_train + n_val:],
        }
    
    def download_dataset(self):
        """Download the dataset.
        
        PartNetMobility data must be manually downloaded from the official source.
        """
        log.error(
            "\nPartNetMobility data must be manually downloaded from the official source.\n"
            "Please download and extract to the following structure:\n"
            f"{self.raw_file_structure}\n"
        )
        sys.exit(1)

    def _load_motion_entries(self, raw_cloud_path: str) -> List[Dict]:
        cloud_id = osp.basename(osp.normpath(raw_cloud_path))
        if cloud_id in self._motion_cache:
            return self._motion_cache[cloud_id]

        mobility_path = osp.join(raw_cloud_path, 'mobility_v2.json')
        if not osp.exists(mobility_path):
            self._motion_cache[cloud_id] = []
            return []

        try:
            with open(mobility_path, 'r') as f:
                mobility_data = json.load(f)
        except Exception as exc:
            log.warning(
                "Could not parse mobility file %s: %s",
                mobility_path,
                exc)
            self._motion_cache[cloud_id] = []
            return []

        entries = _extract_motion_entries(mobility_data)
        self._motion_cache[cloud_id] = entries
        return entries

    def _compute_motion_tensors(
            self,
            motion_entries: List[Dict],
            pos: torch.Tensor,
            part_ids: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
        if not motion_entries or pos.numel() == 0:
            return None

        device = pos.device
        dtype = pos.dtype

        origins = []
        directions = []
        bounds = []
        joint_types = []

        def _safe_tensor(values):
            if values is None:
                return None
            try:
                tensor = torch.tensor(values, dtype=dtype, device=device)
            except (TypeError, ValueError):
                return None
            if tensor.numel() == 0 or torch.isnan(tensor).any() or torch.isinf(tensor).any():
                return None
            return tensor

        for entry in motion_entries:
            origin_list = entry.get('origin')
            direction_list = entry.get('direction')
            origin = _safe_tensor(origin_list)
            direction = _safe_tensor(direction_list)
            if origin is None or direction is None:
                continue
            norm = torch.linalg.norm(direction)
            if torch.isnan(norm) or norm <= 1e-6:
                continue
            direction = direction / norm

            mask = torch.zeros(part_ids.shape[0], dtype=torch.bool, device=device)
            for pid in entry.get('parts', []):
                if pid is None:
                    continue
                mask |= part_ids == int(pid)

            if mask.any():
                diffs = pos[mask] - origin
                proj = (diffs * direction).sum(dim=1)
                t_min = proj.min()
                t_max = proj.max()
            else:
                t_min = torch.tensor(0.0, dtype=dtype, device=device)
                t_max = torch.tensor(0.0, dtype=dtype, device=device)

            if t_min > t_max:
                t_min, t_max = t_max, t_min

            origins.append(origin)
            directions.append(direction)
            bounds.append(torch.stack((t_min, t_max)))
            joint_types.append(MOTION_JOINT_TYPE_TO_CODE.get(entry.get('joint'), -1))

        if not origins:
            return None

        return {
            'origins': torch.stack(origins, dim=0),
            'directions': torch.stack(directions, dim=0),
            'bounds': torch.stack(bounds, dim=0),
            'types': torch.tensor(joint_types, dtype=torch.long, device=device),
        }
    
    def read_single_raw_cloud(self, raw_cloud_path: str) -> Data:
        """Read and return a single point cloud as Data object.

        Loads:
        - XYZ coordinates
        - Surface normals
        - RGB colors (alpha channel is ignored)
        - Semantic labels (part IDs remapped to semantic classes)

        :param raw_cloud_path: str
            Absolute path to the object directory (e.g. .../raw/179)
        :return: Data
            Data object with pos, normal, rgb, y attributes
        """
        # Point files live in the point_sample/ subdirectory of the object dir
        sample_dir = osp.join(raw_cloud_path, 'point_sample')
        points_file = osp.join(
            sample_dir, 'sample-points-all-pts-nor-rgba-10000.txt')
        labels_file = osp.join(
            sample_dir, 'sample-points-all-label-10000.txt')
        
        if not osp.exists(points_file):
            raise FileNotFoundError(f"Points file not found: {points_file}")
        if not osp.exists(labels_file):
            raise FileNotFoundError(f"Labels file not found: {labels_file}")
        
        # Read point cloud data
        # Format: X Y Z Nx Ny Nz R G B A (and possibly more columns)
        points_data = read_point_cloud_file(points_file)
        
        # Extract coordinates and normals
        pos = torch.from_numpy(points_data[:, :3].astype(np.float32))
        normal = torch.from_numpy(points_data[:, 3:6].astype(np.float32))
        
        # Extract RGB (skip alpha channel at index 9)
        rgb_raw = points_data[:, 6:9].astype(np.uint8)
        rgb = to_float_rgb(torch.from_numpy(rgb_raw))
        
        # Read semantic labels
        labels_raw = read_labels_file(labels_file)
        part_ids_tensor = torch.from_numpy(labels_raw.astype(np.int64)).to(pos.device)

        # Two-step remapping: object-local part_id -> name -> global class_idx.
        # Part IDs are NOT shared across objects, so we use this object's own
        # mobility_v2.json to resolve them to names first.
        local_mob_json = osp.join(raw_cloud_path, 'mobility_v2.json')
        local_id_to_name = (
            _parse_mobility_json(local_mob_json)
            if osp.exists(local_mob_json) else {})
        name_mapping = self._load_or_create_label_mapping()

        y = np.full(len(labels_raw), self.num_classes, dtype=np.int64)
        for i, label in enumerate(labels_raw):
            part_name = local_id_to_name.get(int(label))
            if part_name is not None and part_name in name_mapping:
                y[i] = name_mapping[part_name]
            # else: stays as void (self.num_classes)
        
        y = torch.from_numpy(y)
        
        # Create Data object
        pos_offset = torch.zeros_like(pos[0])
        data = Data(
            pos=pos,
            pos_offset=pos_offset,
            normal=normal,
            rgb=rgb,
            y=y,
            part_ids=part_ids_tensor
        )

        motion_entries = self._load_motion_entries(raw_cloud_path)
        motion_tensors = self._compute_motion_tensors(
            motion_entries,
            data.pos,
            part_ids_tensor)
        if motion_tensors is not None:
            data.motion_arrow_origins = motion_tensors['origins']
            data.motion_arrow_directions = motion_tensors['directions']
            data.motion_arrow_t_bounds = motion_tensors['bounds']
            data.motion_arrow_types = motion_tensors['types']

        cloud_id = osp.basename(osp.normpath(raw_cloud_path))
        try:
            cloud_id_int = int(cloud_id)
        except ValueError:
            cloud_id_int = -1
        data.cloud_id_int = torch.full((data.num_nodes,), cloud_id_int, dtype=torch.long)

        # Needed by mixed-split logic in on_device_transform.
        all_ids = self.all_base_cloud_ids
        is_val_cloud = cloud_id in all_ids.get('val', [])
        data.is_val = torch.tensor([is_val_cloud] * data.num_nodes, dtype=torch.bool)

        return data
    
    @property
    def raw_file_structure(self) -> str:
        """Describe the expected raw file structure."""
        return """
Expected raw/ directory structure for PartNetMobility:

raw/
├── <object_id>/
│   ├── mobility_v2.json  (optional, used to auto-generate label mapping)
│   └── point_sample/
│       ├── sample-points-all-pts-nor-rgba-10000.txt
│       └── sample-points-all-label-10000.txt
├── <object_id_2>/
│   └── point_sample/
│       └── ...
└── ...

File formats:
- sample-points-all-pts-nor-rgba-10000.txt:
  One point per line: X Y Z Nx Ny Nz R G B A [...]
  10,000 points total

- sample-points-all-label-10000.txt:
  One label per line: part_id
  10,000 labels total (one per point)
        """
    
    def id_to_relative_raw_path(self, cloud_id: str) -> str:
        """Convert a cloud ID to its relative path in raw_dir."""
        return cloud_id
