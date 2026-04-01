from hierarchical_partitioning import MeshHierarchyBuilder
import trimesh, pathlib

coacd_mesh = trimesh.load_mesh("data/coacd_out/693/coacd_hulls.glb", process=False)
orig_mesh, _ = MeshHierarchyBuilder.load_object_mesh_from_urdf(pathlib.Path("data/partnet/raw/693"))
builder = MeshHierarchyBuilder(total_samples=2000)
nag = builder.build(coacd_mesh, orig_mesh)

candidates = nag.metadata.get("alignment_candidates", [])
for idx, entry in enumerate(candidates[:10]):  # inspect top 10
    print(idx, entry["components"], entry["score"])