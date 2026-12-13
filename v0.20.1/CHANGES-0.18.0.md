# 3D Modeling Thinker 0.18.0

This release extends the private 0.17.2 package. Cloud execution remains available without a mandatory local Fusion connection. Existing CAD operations, model installer, cloud helpers and local configuration example are retained.

- RECON3D pipeline now combines project checks, reconstruction, export and summary. A diagnostic log can record failed operations.
- Per-view intrinsics and shared camera adjustment, optional pose recovery using silhouettes, reference dimensions and projected initialization for global fitting. Keep local edits restricted to supplied regions.
- Optional pinned ONNX models for SAM 2.1 and Depth Anything V2, CPU PyCOLMAP and OpenMVS commands. Weights and external packages require separate setup.
- Local NURBS feedback, adaptive tessellation and directed panel assembly with G0/G1/G2 measurement and optional open-surface STEP.
- Optional Trimesh static GLB geometry import. Blender round-trip fixture for OBJ and GLB, materials, UV and textures. OBJ fixture uses millimetres. OBJ loses hierarchy and some texture channels.
- Checked print mesh exports and STEP, STL and 3MF regression. Reopened RECON3D 3MF geometry is rechecked before a positive geometry result. Slicer and fabrication checks remain separate.
- Atomic project JSON revisions, crash recovery tests and isolated mesh benchmarks. Photographs and linked meshes are external assets.
- Interactive viewport actions, a native Fusion session and GPU acceleration remain outside the verified cloud tests.

See skills/parametric-3d-modeling/references/reconstruction-audit.md.
