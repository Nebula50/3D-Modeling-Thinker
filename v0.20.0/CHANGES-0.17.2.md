# 0.17.2 — cloud execution compatibility
- Remove mandatory local executor flags from both manifests and remove active localhost MCP registration. Preserve the previous Fusion configuration as an example and retain the prior release.
- Add cloud workflow routing and dependency diagnostics, plus offline seeded OpenCV GrabCut segmentation with explicit review and two regression tests.
- The two new tests passed in the current Python executor. A real deer photo segmentation ran; fine leg/background corrections remain necessary. No full photo-to-3D reconstruction or actual SAM2/Depth Anything inference verified in this release.
- The cloud route does not require Codex, desktop Fusion, or network downloads. Actual availability depends on the selected ChatGPT execution environment. Native Fusion needs a separate local MCP configuration; existing local modeling skill and scripts are retained.
