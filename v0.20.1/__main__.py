"""Run a trusted release ZIP directly with the host's Python."""
from pathlib import Path
import sys

if __name__ == "__main__":
    package = Path(sys.argv[0]).resolve()
    sys.path.insert(0, str(package / "skills/parametric-3d-modeling/scripts"))
    from chat_start import main
    main(package if package.is_file() else None)
