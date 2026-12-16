"""Scoring uses observed proxies only and never grants publication rights."""

from .design import CATALOG
from .slicer import FILAMENT


def score(parts, renders, slicing, nearest):
    sliced = slicing["status"] == "sliced"
    aspect = max(p["orientation"]["overhang_mm2"] / p["area_mm2"] for p in parts)
    margin = min(
        p["orientation"]["margin_mm"] / p["orientation"]["dimensions_mm"][2]
        for p in parts
    )
    thin = max(p["walls"]["fragile_hits"] / p["walls"]["opposing_hits"] for p in parts)
    warnings = any(p.get("warnings") for p in slicing["details"])
    printability = round(
        5 * min(margin / 0.1, 1)
        + 5 * max(0, 1 - aspect * 4)
        + 5 * max(0, 1 - thin * 20)
        + (10 - 4 * warnings if sliced else 0),
        2,
    )
    views = [v for k, v in renders.items() if k != "detail"]
    quality = round(
        8 * sum(not v["clipped"] for v in views) / len(views)
        + 6 * min(1, renders["perspective"]["coverage"] / 0.24)
        + 6 * min(1, max(v["contrast"] for v in views) / 30),
        2,
    )
    originality = round(15 * min(1, nearest / 0.30), 2) if nearest is not None else 0
    efficiency = 0
    if sliced:
        support = slicing["support_g"] / slicing["grams"]
        rates = slicing["seconds"] / slicing["layers"]
        density = sum(p["volume_mm3"] for p in parts) / 1000
        efficiency = round(
            5 * max(0, 1 - support * 3)
            + 5 * min(1, 24 / rates)
            + 5 * min(1, 0.75 * density / slicing["grams"]),
            2,
        )
    points = dict(
        geometry=25,
        printability=printability,
        visual=quality,
        originality=originality,
        efficiency=efficiency,
    )
    return dict(
        **points,
        total=round(sum(points.values()), 2),
        nearest_distance=nearest,
        legal_originality_verified=False,
    )


def draft(job, report, folder):
    key = report["source"]["design"]
    title = job.get("title", f"Contour • {job['id']}")
    meta = CATALOG.get(
        key,
        dict(
            category=job.get("category", "Unclassified"),
            title=title,
            en=job.get(
                "en",
                f"Model derived from the supplied {key} input. Verify the reference and inferred surfaces.",
            ),
            sk=job.get(
                "sk",
                "Model podľa dodaného podkladu. Over referenčné rozmery a odvodené povrchy.",
            ),
        ),
    )
    profile = report["profile"]
    sliced = report["slicing"]
    parts = report["parts"]
    info = report["source"]
    sources = job.get(
        "sources",
        ["3D Modeling Thinker 0.22.0 / " + key]
        if key in CATALOG
        else ["User input • rights to confirm"],
    )
    if isinstance(sources, str):
        sources = [sources]
    tags = list(
        dict.fromkeys(
            [meta["category"].lower(), *key.split("-"), "P1S", profile["material"]]
        )
    )
    join = report["joint"]
    join_en = "One piece. Remove supports if present and check the contact surfaces."
    join_sk = "Jeden diel. Odstráň prípadné podpery a skontroluj dosadacie plochy."
    if join and join["type"] == "dowels":
        join_en = "Print four plates. Dry-fit both dowels into the negative half, slide the positive half over them, then bond if needed."
        join_sk = "Vytlač štyri podložky. Nasuň kolíky do dielu seam-negative, prilož seam-positive a po skúške podľa potreby zlep."
    elif join:
        male = join["male"]
        peg, socket = parts[male]["name"], parts[1 - male]["name"]
        join_en = f"Print colors separately. Dry-fit {peg} into {socket} as in exploded.png. Use a removable slip fit. For a permanent joint, bond after checking fit."
        join_sk = f"Farby tlač oddelene. Zasuň diel {peg} do dielu {socket} podľa exploded.png. Pred prípadným lepením over vôľu nasucho."
    lines = [
        f"# {meta['title']}",
        "",
        meta["en"],
        "",
        meta["sk"],
        "",
        f"Category • {meta['category']}",
        "Tags • " + ", ".join(tags),
        "",
        "## P1S · 0.4 mm · Textured PEI",
        f"{FILAMENT[profile['material']]} · {profile['layer']} mm · 3 walls · {profile['infill']}% infill · automatic supports",
        "Assembly XYZ (mm) • " + " × ".join(f"{n:.2f}" for n in report["assembled_mm"]),
        f"Bambu Studio estimate • {sliced['seconds'] / 60:.1f} min · {sliced['grams']:.2f} g including ~{sliced['support_g']:.2f} g supports · {sliced['plate_count']} plate(s)",
        "",
        "## Assembly / Zostavenie",
        join_en,
        "",
        join_sk,
        "",
    ]
    for part in parts:
        name = part["name"]
        lines.append(
            f"- {name}/model.3mf · {part['color']} · print XYZ (mm) "
            + " × ".join(f"{n:.2f}" for n in part["orientation"]["dimensions_mm"])
        )
    lines += [
        "",
        "## Review required / Vyžaduje kontrolu",
        "Sources • " + " · ".join(sources),
        "Model license • "
        + job.get("license", "Undeclared. Verify rights before publishing."),
        "Tool • 3D Modeling Thinker (MIT). Third-party input rights are separate.",
        "AI • AI-assisted software and design workflow. Image inference used here: "
        + str(info.get("ai", False)),
        "All views are digital geometry renders. No physical print or fit test. No exclusive claim.",
        "Check current MakerWorld terms, content, photo, AI disclosure and exclusivity requirements before any manual upload.",
        "Over aktuálne pravidlá, práva k podkladom, fotografie reálnej tlače, priznanie AI a podmienky exkluzivity. Zverejnenie je ručné.",
    ]
    (folder / "makerworld-draft.md").write_text(
        "\n".join(lines) + "\n", encoding="utf8"
    )
