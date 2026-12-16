// Per-feature approximation of circular profiles, in mm. Keep explicit
// polygon counts for intentional flats (e.g. hexagonal sockets).
function surface_fn(radius, quality="fine") =
    assert(radius > 0 && (quality=="fine" || quality=="macro"))
    let(error = quality=="fine" ? 0.00045 : 0.000225,
        // OpenSCAD trigonometry uses degrees. Fourfold symmetry includes axis extrema.
        min_segments = quality=="fine" ? 332 : 548,
        n = 180/acos(max(0, 1-error/radius)))
    4*ceil(max(min_segments,n)/4);

module smooth_circle(r, quality="fine")
    circle(r=r, $fn=surface_fn(r,quality));

module smooth_cylinder(r, h, quality="fine", center=false)
    cylinder(r=r,h=h,center=center,$fn=surface_fn(r,quality));

// Use this around a 2D section. Supply the largest radial extent.
module smooth_turn(outer_radius, quality="fine")
    rotate_extrude($fn=surface_fn(outer_radius,quality)) children();
