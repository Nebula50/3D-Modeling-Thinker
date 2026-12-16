# 3D Modeling Thinker 0.20.2

- Accept mobile typographic dashes and optional output paths. Direct ZIP runs in their own working directory can resolve a single adjacent photo.
- Process explicitly selected photos with --photos. Emit progress on stderr and persist per-view results in progress.json. Continue after a failed view and return nonzero for partial failure.
- Preserve strict SAM behavior and the previous offline engine. The launcher can verify the existing 0.20.0 and 0.20.1 ZIP payloads.
- Distinguish photographed objects from views and mask completion from exported geometry. Describe missing references instead of substituting a demo.
