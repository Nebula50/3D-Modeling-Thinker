# 0.17.1 — AI runtime setup
- Adds isolated environment installer for official SAM2.1 Tiny and Depth Anything V2 Small, dependency check, model download and real inference smoke test.
- Explicit readiness gate and blocked-state reporting; fallback is not a successful AI test.
- Installer syntax and doctor command checked. Actual installation and inference remain blocked by DNS/network restrictions in the build executor.
