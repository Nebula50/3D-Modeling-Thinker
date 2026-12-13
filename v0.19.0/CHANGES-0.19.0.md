# 3D Modeling Thinker 0.19.0

Regular chat now starts photo segmentation with cloud_photo.py auto. The CPU worker runs SAM 2.1 Tiny through ONNX Runtime and verifies the four pinned assets. It reuses cached files and supports an optional offline kit. General tasks can recover with seeded GrabCut or a border estimate. The strict mode requires real SAM inference. Existing doctor, segment, photo-parts, photo-depth, project, CAD and export commands remain available.

See skills/parametric-3d-modeling/references/chat.md. A chat must provide Python execution and access to input and plugin files. No persistent desktop connection is required.
