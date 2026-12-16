# Worked planning examples

## Fitting part with an uncertain interface

- Start with the critical mating features. For a holder that fits an existing bracket, inspect the measured bolt spacing, bolt diameter, wall and access envelopes, and reference face. An overall catalog width does not establish bolt spacing.
- Confirm the exact model and revision before transferring catalog measurements. If the drawing does not state the mounting pattern, check another authoritative drawing or request a direct measurement. Run a rough envelope or fit coupon with clearly marked tentative dimensions if it can help while waiting.
- Run a short export and reimport with the selected CAD backend. Build the interface as soon as the needed measurements are known, or once the user has specified an acceptable design assumption. Verify the as-exported hole centers, wall thickness and fastener clearance before filling in cosmetic details.

## Curved, sectional display model

- Collect the correct variant and the relevant views. Set scale from a documented or measured overall dimension. Map the front, side and top silhouette, placing sections where the profile changes.
- Define section shapes separately from the semantic regions for materials or colors. Determine whether the display should be stepped or have a continuous surface. Align neighboring boundaries where volumes must join. A small isolated sample can verify the arch transition and its attachment before building the full model.
- For a custom mesh, validate boundary matching, outward face winding, closed edges, signed volume per closed solid, and degenerate and self-intersecting triangles where tools support those checks. Check color regions and export with a format that supports the requested color or component information when available. Verify the color or component assignments after reopening rather than relying on a file extension alone.

## Short evidence record for complex jobs

For each important dimension or decision, note the value and units, evidence or a link, and where that value applies. Label the evidence according to what actually happened:

- **Measured** for a value supplied as a direct measurement or calculated from a named file and method.
- **Documented** for a value given in a known reference that applies to the selected variant.
- **Estimated** for a value inferred from a photo or incomplete drawing. State the scale reference when one is available.
- **Assumed** for a provisional design choice. Keep it editable when it might need revision.
- **Pending** for a source or check that is still needed.

Example progress messages: “The drawing confirms the overall width. I’m checking the bolt pattern against the revision on your part.” “The test export reopened correctly. The first arch prototype left an open seam, so I matched the section boundaries and reran the edge check.” Use messages like these only when the related work or finding is real.
