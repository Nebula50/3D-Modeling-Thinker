# 3D Modeling Thinker 0.20.0

- Bundled CPU ONNX Runtime 1.23.2 for Linux x86_64, glibc 2.27+, CPython 3.11–3.13. SAM 2.1 Tiny weights remain included. The supported offline photo route requires Python, NumPy, Pillow and SciPy, writable working space and permission to load native libraries.
- The auto command reuses a working installed runtime. If it fails, a new process can load the bundled runtime within the original timeout. The verified local package needs neither pip nor a separate archive. Old offline kits remain supported.
- The doctor command distinguishes system imports from a compatible bundled runtime. Only a successful photo run verifies SAM. The output report records runtime_source, runtime_cache_hit and retry information for SAM, and the actual backend when an alternative is used.
- Keep --require-sam to prohibit fallback. Existing CAD operations, 3MF and geometry checks remain available.
