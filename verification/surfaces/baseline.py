"""Generate the legacy comparison plate from the exact same input STEP.

Use the 0.21.0 parametric skill directory with PYTHONPATH=.:scripts.
Arguments are the input STEP and a new output directory.
"""

from pathlib import Path
import sys
import cadquery as cq
from production import VERSION
from production.design import solid
from production.export import plate
from production.quality import topology

assert VERSION == "0.21.0"
work = cq.importers.importStep(sys.argv[1])
part = solid("body", work)
assert topology(part.mesh)["valid"]
plate(part, [0, 0, 1], Path(sys.argv[2]))
