# Fusion command integration

Use `python scripts/cad_operations.py --lookup Loft` from the skill folder. Replace Loft with a command name or workspace. `--list` lists the complete included catalogue. Lookups require only Python. Each entry reports the Fusion area and its route:

- **CadQuery job** executes the listed operation with the local runner.
- **Plugin workflow** uses an existing plugin capability with the stated scope, such as a visual checkpoint, FDM analysis, or editable parameters.
- **Fusion workflow** is a documented native or specialized command. Provide instructions or use a verified compatible backend if appropriate. Native Autodesk Fusion, its license, and any needed account connection are external to this package.

## Execute a local model and hand it off

```bash
python scripts/cad_operations.py --build examples/bracket-operations.json --output drziak.step
```

The runner requires CadQuery for modeling. Its JSON job contains ordered `steps`, a named `result`, optional numeric `parameters`, and an optional `expected_solids`. Use `{"param": "boss_diameter"}` to reference a named value. Use millimeters for positions and lengths and degrees for angles. Previous steps are available by name. Profiles use a centered `rectangle: [width, depth]`, `circle: diameter`, or a closed `polygon` given by its 2D vertices.

| Operation | Input excluding the step name |
|---|---|
| `box` | `size: [x,y,z]`, base at Z=0 |
| `cylinder` | `diameter`, `height`, base at Z=0 |
| `sphere` | `radius`, centered at the origin |
| `torus` | `major_radius`, `minor_radius`, aligned to Z |
| `extrude` | XY `profile`, signed `distance` |
| `revolve` | XZ `profile` off the rotation axis, optional `angle`; rotates around Z |
| `sweep` | `profile`, XY polyline `path_xy` starting at `[0,0]`; the profile is normal to the first segment |
| `loft` | `sections` ordered by increasing Z, each with `z` and `profile`, optional `ruled` |
| `hole` | `input`, XY `center`, `diameter`; a Z-axis through-hole |
| `combine` | `input`, `tool`, `mode` equal to `join`, `cut`, or `intersect` |
| `fillet` | `input`, `edges` (`vertical`, `top`, `bottom`, or `all`), `size` |
| `chamfer` | `input`, same edge selectors and `size` |
| `shell` | `input`, `thickness`, optional `open_face` (`top` or `bottom`) |
| `move_copy` | `input` and translation `offset: [x,y,z]`; the original step remains available |
| `mirror` | `input`, `plane` (`XY`, `XZ`, or `YZ`), creates a reflected output |
| `scale` | `input`, uniform `factor` from the origin |

This subset exposes simpler inputs than the native Fusion dialogs. Use a dedicated model script for custom edge selection, profiles, rails, joint limits, or unsupported geometry. The runner reports valid solid count, oriented model placement, volume, and bounding dimensions after STEP reimport. A request involving a critical interface still requires the specific requested measurements.

To continue in Fusion, upload the STEP through the Data Panel and open it. Retain the accompanying JSON if you want to rebuild supported operations with different parameters. The JSON operations are not a native Fusion timeline. See [Autodesk file formats](https://help.autodesk.com/cloudhelp/ENU/Fusion-Designs/files/TPD-SUPPORTED-FILE-FORMATS.htm) and [Autodesk upload workflow](https://help.autodesk.com/cloudhelp/ENU/Fusion-Designs/files/ASM-UPLOAD-FUSION-DESIGN.htm).

## Autodesk references

- [Navigation](https://help.autodesk.com/cloudhelp/ENU/Fusion-GetStarted/files/GS-NAVIGATION-BAR.htm) and [workspaces](https://help.autodesk.com/cloudhelp/ENU/Fusion-GetStarted/files/GS-WORKSPACES.htm)
- [Sketch](https://help.autodesk.com/cloudhelp/ENU/Fusion-Sketch/files/SKT-3D-SKETCH.htm), [Solid Create](https://help.autodesk.com/cloudhelp/ENU/Fusion-Model/files/SLD-CREATE-SOLID-FROM-SKETCH.htm), and [Solid Modify](https://help.autodesk.com/cloudhelp/ENU/Fusion-Model/files/SLD-MODIFY-SOLID-BODY.htm)
- [Surface](https://help.autodesk.com/cloudhelp/ENU/Fusion-Patch/files/SFC-MODIFY-SURFACE.htm), [Form](https://help.autodesk.com/cloudhelp/ENU/Fusion-Sculpt/files/FRM-MODIFY-TOOLS.htm), and [Mesh](https://help.autodesk.com/cloudhelp/ENU/Fusion-Mesh/files/MESH-MODIFY-TOOLS.htm)
- [Sheet Metal](https://help.autodesk.com/cloudhelp/ENU/Fusion-Sheet-Metal/files/SM-FLANGES.htm) and [Assembly](https://help.autodesk.com/cloudhelp/ENU/Fusion-Assemble/files/ASM-JOINTS.htm)

## Library discovery and repeatable exercises

Run the following from the skill folder, keeping the scripts together. The catalogue accepts names such as `zaoblenie`, `valec` and `prechod medzi prierezmi`. Names with or without Slovak accents work for the supported aliases. Exact command names appear before partial matches. Repeated searches reuse the parsed catalogue within the Python process. The index refreshes after the file size or modification time changes.

| Command arguments to `python scripts/cad_operations.py` | Result |
|---|---|
| `--tools step` | Detect eligible STEP libraries in the current interpreter without importing them. |
| `--tools step --verify` | Test STEP export and reimport. If a candidate fails, try the next supported library. |
| `--tools mesh-check --verify` | Run a representative numerical mesh or watertightness operation using the selected candidate. Inspect the actual exported mesh separately. |
| `--tools self-intersection --verify` | Check the availability of the supported self-intersection implementation and try it on a simple mesh. |
| `--tools preview --verify` | Render a small STL to PNG with the packaged Blender renderer. |
| `--tools color-3mf --verify` | Write and read a small colored 3MF and inspect its material. |
| `--tools scad-stl --verify` | Export a sample cube to binary STL using the OpenSCAD executable. |
| `--library PIL` | Check the PIL import and the installed Pillow distribution version. |
| `--library open3d --online` | Also look up the exact public project on PyPI. A registry result identifies the project and does not establish local runtime usability. |

Run `python scripts/practice_operations.py` for a regression exercise of all 16 executable solid operations. By default it builds 18 cases at three scales, alternates .step and .stp, reopens each result, and compares its volume with the independent analytic expectation. Position-sensitive cases also compare the bounding corners. The exercises use temporary files and can be repeated after changing tools or environments.
