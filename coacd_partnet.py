#!/usr/bin/env python3
"""
run_coacd_partnet.py
--------------------
Batch CoACD decomposition for PartNet-Mobility objects.

For each object directory, this script:
  1. Reads result_after_merging.json to find all leaf part OBJ files
  2. Merges them into a single watertight mesh
  3. Runs CoACD on the merged mesh
  4. Saves the decomposed convex hulls as a GLB
  5. Saves a sidecar JSON mapping each convex hull index to its source part

Usage:
    python run_coacd_partnet.py \
        --dataset /path/to/partnet_mobility \
        --output  /path/to/output_dir \
        --threshold 0.05 \
        --preprocess-mode auto

    # Process only specific object IDs:
    python run_coacd_partnet.py --dataset ... --output ... --ids 3380 45678

Dependencies:
    pip install trimesh coacd numpy
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

try:
    import trimesh
except ImportError:
    sys.exit("trimesh is required: pip install trimesh")

try:
    import coacd
except ImportError:
    sys.exit("coacd is required: pip install coacd")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_leaf_parts(result_after_merging: list) -> list[dict]:
    """
    Recursively walk result_after_merging.json and collect leaf nodes
    (nodes that have an 'objs' key but no children with their own 'objs').
    Returns list of {"part_id": int, "name": str, "objs": [str, ...]}
    """
    leaves = []

    def _walk(node):
        children = node.get("children", [])
        # A leaf has objs and no children that are themselves parts
        child_parts = [c for c in children if "objs" in c]
        if not child_parts:
            if "objs" in node:
                leaves.append({
                    "part_id": node["id"],
                    "ori_id":  node.get("ori_id", node["id"]),
                    "name":    node["name"],
                    "objs":    node["objs"],
                })
        else:
            for child in child_parts:
                _walk(child)

    for root in result_after_merging:
        _walk(root)

    return leaves


def load_and_merge_objs(obj_dir: Path, obj_names: list[str]) -> trimesh.Trimesh | None:
    """
    Load a list of OBJ filenames from obj_dir and concatenate them into
    a single trimesh.Trimesh. Returns None if no valid geometry is found.
    """
    meshes = []
    for name in obj_names:
        obj_path = obj_dir / f"{name}.obj"
        if not obj_path.exists():
            print(f"    [warn] OBJ not found: {obj_path}")
            continue
        try:
            loaded = trimesh.load(str(obj_path), force="mesh", process=False)
            if isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
                meshes.append(loaded)
            elif isinstance(loaded, trimesh.Scene):
                for geom in loaded.geometry.values():
                    if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                        meshes.append(geom)
        except Exception as e:
            print(f"    [warn] Failed to load {obj_path}: {e}")

    if not meshes:
        return None

    if len(meshes) == 1:
        return meshes[0]

    return trimesh.util.concatenate(meshes)


def process_object(obj_dir: Path, output_dir: Path, coacd_kwargs: dict) -> bool:
    """
    Process a single PartNet-Mobility object directory.
    Returns True on success, False on failure.
    """
    obj_id = obj_dir.name

    # --- Load metadata ---
    ram_path = obj_dir / "result_after_merging.json"
    if not ram_path.exists():
        print(f"  [skip] No result_after_merging.json in {obj_dir}")
        return False

    with open(ram_path) as f:
        result_after_merging = json.load(f)

    leaf_parts = get_leaf_parts(result_after_merging)
    if not leaf_parts:
        print(f"  [skip] No leaf parts found for {obj_id}")
        return False

    textured_objs_dir = obj_dir / "textured_objs"
    if not textured_objs_dir.exists():
        print(f"  [skip] No textured_objs/ dir in {obj_dir}")
        return False

    # --- Merge all part meshes ---
    print(f"  Merging {len(leaf_parts)} parts...")
    all_meshes = []
    part_mesh_map = []  # track which faces belong to which part

    for part in leaf_parts:
        merged = load_and_merge_objs(textured_objs_dir, part["objs"])
        if merged is None:
            print(f"    [warn] No geometry for part {part['name']} ({part['part_id']})")
            continue
        part_mesh_map.append({
            "part_id": part["part_id"],
            "ori_id":  part["ori_id"],
            "name":    part["name"],
            "face_start": sum(len(m.faces) for m in all_meshes),
            "face_count": len(merged.faces),
        })
        all_meshes.append(merged)

    if not all_meshes:
        print(f"  [skip] No valid meshes for {obj_id}")
        return False

    full_mesh = trimesh.util.concatenate(all_meshes)
    print(f"  Full mesh: {len(full_mesh.vertices)} verts, {len(full_mesh.faces)} faces")

    # --- Run CoACD ---
    coacd_mesh = coacd.Mesh(full_mesh.vertices, full_mesh.faces)
    try:
        result = coacd.run_coacd(coacd_mesh, **coacd_kwargs)
    except Exception as e:
        print(f"  [error] CoACD failed: {e}")
        return False

    print(f"  CoACD produced {len(result)} convex hulls")

    # --- Save outputs ---
    out_obj_dir = output_dir / obj_id
    out_obj_dir.mkdir(parents=True, exist_ok=True)

    # Save convex hulls as GLB (coloured by hull index)
    scene = trimesh.Scene()
    np.random.seed(0)
    hull_records = []
    for i, (vs, fs) in enumerate(result):
        hull_mesh = trimesh.Trimesh(vs, fs)
        color = (np.random.rand(3) * 255).astype(np.uint8)
        hull_mesh.visual.vertex_colors[:, :3] = color
        scene.add_geometry(hull_mesh, node_name=f"hull_{i:03d}")
        hull_records.append({
            "hull_idx": i,
            "vertex_count": len(vs),
            "face_count":   len(fs),
        })

    glb_path = out_obj_dir / "coacd_hulls.glb"
    scene.export(str(glb_path))

    # Save sidecar metadata
    sidecar = {
        "obj_id":       obj_id,
        "num_hulls":    len(result),
        "parts":        part_mesh_map,
        "hulls":        hull_records,
        # NOTE: hull-to-part assignment is NOT done here automatically.
        # Use the motion arrow piercing heuristic (Egor's suggestion) at
        # feature-extraction time to assign each hull a part label.
    }
    meta_path = out_obj_dir / "coacd_meta.json"
    with open(meta_path, "w") as f:
        json.dump(sidecar, f, indent=2)

    print(f"  Saved → {glb_path}")
    print(f"  Saved → {meta_path}")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Batch CoACD for PartNet-Mobility")
    parser.add_argument("--dataset",    required=True,  help="Root of PartNet-Mobility dataset")
    parser.add_argument("--output",     required=True,  help="Output directory")
    parser.add_argument("--ids",        nargs="*",      help="Process only these object IDs (e.g. 3380 45678)")
    parser.add_argument("--id-list",    type=str,       help="Path to a .py or .txt file containing a Python set/list literal of IDs")
    parser.add_argument("--slice",      type=str,       help="1-based inclusive slice of the ID list, e.g. '1-126'")
    parser.add_argument("--threshold",  type=float, default=0.05,  help="CoACD concavity threshold [0.01–1]")
    parser.add_argument("--preprocess-mode", default="auto",       help="CoACD preprocess mode (auto/on/off)")
    parser.add_argument("--resolution", type=int,   default=2000,  help="Hausdorff distance resolution")
    parser.add_argument("--max-convex-hull", type=int, default=-1, help="Max convex hulls (-1 = unlimited)")
    parser.add_argument("--no-merge",   action="store_true",       help="Disable CoACD hull merging step")
    parser.add_argument("--quiet",      action="store_true",       help="Suppress CoACD logs")
    args = parser.parse_args()

    dataset_root = Path(args.dataset)
    output_root  = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.quiet:
        coacd.set_log_level("error")

    coacd_kwargs = dict(
        threshold        = args.threshold,
        preprocess_mode  = args.preprocess_mode,
        resolution       = args.resolution,
        max_convex_hull  = args.max_convex_hull,
        merge            = not args.no_merge,
    )

    # Collect object dirs
    if args.id_list:
        # Parse a file containing a Python set/list literal, e.g. {'10036', '10040', ...}
        with open(args.id_list) as f:
            raw = f.read()
        id_set = sorted(eval(raw), key=str)  # eval the set/list literal, sort for determinism
        if args.slice:
            lo, hi = args.slice.split("-")
            lo, hi = int(lo) - 1, int(hi)  # convert 1-based inclusive to 0-based slice
            id_set = id_set[lo:hi]
        obj_dirs = [dataset_root / oid for oid in id_set]
    elif args.ids:
        obj_dirs = [dataset_root / oid for oid in args.ids]
    else:
        obj_dirs = sorted([p for p in dataset_root.iterdir() if p.is_dir()])

    print(f"Processing {len(obj_dirs)} objects → {output_root}\n")

    success, failure = 0, 0
    for obj_dir in obj_dirs:
        if not obj_dir.is_dir():
            print(f"[warn] Not a directory: {obj_dir}")
            failure += 1
            continue

        print(f"[{obj_dir.name}]")
        try:
            ok = process_object(obj_dir, output_root, coacd_kwargs)
            if ok:
                success += 1
            else:
                failure += 1
        except Exception:
            print(f"  [error] Unexpected error:")
            traceback.print_exc()
            failure += 1
        print()

    print(f"Done. {success} succeeded, {failure} failed.")


if __name__ == "__main__":
    main()