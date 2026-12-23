import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "src/s2s_finetuning/run_record.py"


class RunRecordTests(unittest.TestCase):
    def test_clean_dirty_and_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args):
                return subprocess.check_output(["git", *args], cwd=root)
            git("init", "-q")
            git("config", "user.email", "test@example.com")
            git("config", "user.name", "Test")
            (root / ".gitignore").write_text("runs/\n")
            (root / "code.txt").write_text("original")
            git("add", ".")
            git("commit", "-qm", "initial")
            env = dict(os.environ, SLURM_JOB_ID="12345", SLURM_ARRAY_TASK_ID="2",
                       SLURM_RESTART_COUNT="1", S2S_REQUIRE_CLEAN="0")
            def run(*args):
                return subprocess.check_output(
                    ["python3", str(SCRIPT), *args], cwd=root, env=env, text=True)
            clean = Path(run("start").strip())
            self.assertRegex(clean.name, r"^\d{8}T\d{6}Z_job-12345_git-[0-9a-f]{7}_task-2_restart-1$")
            self.assertFalse(json.loads((clean / "metadata.json").read_text())["git_dirty"])
            (root / "code.txt").write_text("changed")
            dirty = Path(run("start").strip())
            self.assertIn("-dirty", dirty.name)
            self.assertIn("changed", (dirty / "git-diff.patch").read_text())
            run("finish", str(dirty), "7")
            self.assertEqual(json.loads((dirty / "summary.json").read_text())["script_exit_code"], 7)
            env["S2S_REQUIRE_CLEAN"] = "1"
            with self.assertRaises(subprocess.CalledProcessError):
                run("start")


if __name__ == "__main__":
    unittest.main()
