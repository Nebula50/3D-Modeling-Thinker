---
name: native-fusion-modeling
description: Use for live Autodesk Fusion CAD on the user's own computer through the native Fusion MCP server, including Slovak requests to model directly in Fusion, connect Fusion, inspect a design, edit parametric geometry, or verify CAD dimensions.
---

# Live Autodesk Fusion

Use the existing parametric-3d-modeling skill for CAD planning, reference-photo reconstruction, geometry verification and fabrication requirements. This workflow adds native execution; it does not replace existing skills, CadQuery jobs, or STEP exports.

Apply the [surface guide](../parametric-3d-modeling/references/surfaces.md) before the first preview. Retain the native features, check curvature and tangency at transitions, and verify any requested mesh against the STEP export.

## Connection and routing

- Use only the configured Autodesk Fusion MCP server, at `http://127.0.0.1:27182/mcp` on the user's computer, in a supported local desktop session. Never expose the unauthenticated local server to the internet, open firewall ports, or create a tunnel.
- Discover the actual tools and their input schemas at runtime. Do not invent tool names, capabilities or results. Verify the connection with an available read-only query and inspect the active design and units before any write.
- If Fusion MCP tools are unavailable, explain this precisely. Ask the user to start Fusion, enable Preferences > General > API > Fusion MCP Server and confirm the port, then use a supported local ChatGPT Desktop session. Do not claim that a web or mobile chat can access localhost, or that Chat/Work share the same usage limits. Do not silently switch to Codex or paid API usage.
- If native execution is unavailable, use the existing CadQuery/STEP workflow, or provide a reviewable Fusion Python script for the user to run manually. Label the fallback and do not claim remote execution.

## Native modeling and verification

- Inspect the active document, design type, components, bodies and current geometry using only tools actually exposed by the server. Use a new document or isolated component for new models when appropriate; do not silently change design history mode.
- Derive a feature plan with explicit dimensions and units. Prefer editable sketches, constraints, user parameters and native features whenever the installed server supports them. Distinguish native parametric geometry from imported mesh or BRep data.
- Build incrementally using the discovered operations. For photo reconstruction follow the existing RECON3D and panel workflows; distinguish measured constraints from inferred surfaces. Do not promise exact photo reconstruction from insufficient views.
- Preserve existing geometry unless the user specifically requests modifications. Obtain explicit confirmation before destructive edits, deletion, replacement, irreversible operations, or saving over an existing document. Respect all host approval dialogs and user cancellation. Never execute arbitrary shell commands or unrelated actions through Fusion.
- After each major feature, inspect the result and check geometry, units, dimensions and errors with tools actually available. Report missing checks as unverified. If a tool call fails, re-inspect state before retrying to avoid duplicate features. Do not blindly retry writes.
- For a first connection test, use an empty parametric Design document. Create a 20 mm x 20 mm x 20 mm new body, name it TestCube20 if supported, then read the result to verify dimensions and body count. Do not alter existing geometry. Expected volume is 8000 mm^3. If tool output cannot prove dimensions, say so. Never claim Fusion executed a command unless the connected tool returned success and the result was checked.

## Setup for the user

1. Update Autodesk Fusion; enable Preferences > General > API > Fusion MCP Server (runs locally on this device), port 27182.
2. Start Fusion and open a new Design document. On Windows, `Test-NetConnection 127.0.0.1 -Port 27182` checks TCP reachability only, not MCP capability or authorization.
3. Install or reload this plugin in a supported local ChatGPT Desktop session. Local MCP availability is account/host dependent. Work and Codex may share usage limits; this package does not change subscription quotas.
4. Ask: `Použi natívny Autodesk Fusion MCP, over spojenie a v prázdnom dokumente vytvor kocku 20 × 20 × 20 mm. Skontroluj rozmery a nič existujúce nemaž.`

Official references: https://help.autodesk.com/cloudhelp/ENU/ADSKMCP-FusionDesktopMcp/files/ADSKMCP_FusionDesktopMcp_connecting_to_the_fusion_mcp_server_html.html ; https://developers.openai.com/plugins/build/plugins ; https://help.openai.com/en/articles/20001256-plugins-in-chatgpt .
