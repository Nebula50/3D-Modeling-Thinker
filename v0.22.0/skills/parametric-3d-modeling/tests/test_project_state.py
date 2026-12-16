"""Atomic JSON project lifecycle, including interruption at the commit boundary."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from recon3d.project_state import autosave_project, list_snapshots, recover_project, save_project


class ProjectStateTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.project = self.root / "vehicle.json"

    def test_autosave_retention_corruption_and_recovery(self):
        initial = {"component": "flank", "edition": 0}
        save_project(self.project, initial)
        latest = None
        for index in range(1, 5):
            latest = autosave_project(self.project, {"edition": index}, keep=3)["revision"]
        state = list_snapshots(self.project)
        self.assertEqual(len(state["snapshots"]), 3)
        self.assertEqual(json.loads(self.project.read_text()), initial)
        self.assertEqual(json.loads(Path(recover_project(self.project)["recovered"]).read_text()), {"edition": 4})

        history = self.root / ".recon3d-history" / self.project.name
        snapshot = history / f"{latest}.json"
        entry = json.loads(snapshot.read_text())
        entry["data"]["edition"] = 9
        snapshot.write_text(json.dumps(entry))
        self.assertIn(latest, list_snapshots(self.project)["invalid_snapshots"])
        self.assertEqual(json.loads(Path(recover_project(self.project)["recovered"]).read_text()), {"edition": 3})
        with self.assertRaises(FileExistsError):
            recover_project(self.project, output=self.project)
        self.assertEqual(json.loads(self.project.read_text()), initial)

    def test_process_exit_after_snapshot_before_primary_commit(self):
        self.project.write_text('{"width_mm":80}')
        worker = """
import os
from pathlib import Path
import sys
from unittest.mock import patch
from recon3d.project_state import save_project

project = Path(sys.argv[1]).resolve()
replace = os.replace

def interrupt(source, target):
    if Path(target) == project:
        os._exit(79)
    replace(source, target)

with patch("recon3d.project_state.os.replace", side_effect=interrupt):
    save_project(project, {"width_mm": 100})
"""
        env = os.environ.copy()
        script_directory = str(Path(__file__).resolve().parents[1] / "scripts")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (script_directory, env.get("PYTHONPATH"))))
        result = subprocess.run([sys.executable, "-c", worker, str(self.project)], env=env, timeout=15)
        self.assertEqual(result.returncode, 79)
        self.assertEqual(json.loads(self.project.read_text()), {"width_mm": 80})
        recovered = recover_project(self.project)
        self.assertEqual(json.loads(Path(recovered["recovered"]).read_text()), {"width_mm": 100})

    def test_save_as_and_recovery_preserve_relative_file_references(self):
        source = self.root / "source"
        source.mkdir()
        draft = source / "draft.json"
        draft.write_text(json.dumps({"mesh": "seed.npz",
                                     "views": [{"photo": "view.png", "depth": {"array": "depth.npy"}}]}))
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (scripts, env.get("PYTHONPATH"))))
        result = subprocess.run(
            [sys.executable, "-m", "recon3d.project_state", "save", str(self.project), "--from", str(draft)],
            env=env, capture_output=True, timeout=15, check=True,
        )
        self.assertIn("revision", json.loads(result.stdout))
        for path in (self.project, Path(recover_project(self.project, output=self.root / "copy" / "new.json")["recovered"])):
            data = json.loads(path.read_text())
            view = data["views"][0]
            self.assertEqual((path.parent / data["mesh"]).resolve(), source / "seed.npz")
            self.assertEqual((path.parent / view["photo"]).resolve(), source / "view.png")
            self.assertEqual((path.parent / view["depth"]["array"]).resolve(), source / "depth.npy")


if __name__ == "__main__":
    unittest.main()
