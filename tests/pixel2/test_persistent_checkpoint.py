"""CPU tests for immutable checkpoint generations and corruption recovery."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from pixel2 import persistent_checkpoint as ckpt


class PersistentCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.identity = {
            "source_sha256": "source",
            "config_sha256": "config",
            "init_sha256": "init",
            "dataset_revision": "dataset",
            "teacher_revisions": {"a": "1", "b": "2"},
        }

    def state(self, step, parent=None):
        return {
            "model": {"weight": torch.tensor([float(step)])},
            "optimizer": {"state": {}},
            "scheduler": {"last_epoch": step},
            "scaler": {"scale": 128.0},
            "step": step,
            "total_tokens": step * 4096,
            "dataset_cursor": {"source_row": step},
            "pending_data": [step],
            "rank_states": [{"cpu_rng": torch.get_rng_state()}],
            "sampling_state": [{"seed": 42 + step}],
            "identity": self.identity,
            "metrics": {"loss": 1.0 / step},
            "parent_checkpoint": parent,
        }

    def test_two_generations_are_immutable_and_loadable(self):
        with tempfile.TemporaryDirectory() as td:
            first = ckpt.write_generation(td, self.state(1), self.identity)
            second = ckpt.write_generation(td, self.state(2, first["sha256"]), self.identity)
            self.assertNotEqual(first["file"], second["file"])
            restored, entry = ckpt.load_latest(td)
            self.assertEqual(entry["sha256"], second["sha256"])
            self.assertEqual(restored["step"], 2)
            manifest = json.loads((Path(td) / "manifest.json").read_text())
            self.assertEqual(len(manifest["generations"]), 2)

    def test_corrupt_latest_falls_back_without_losing_previous(self):
        with tempfile.TemporaryDirectory() as td:
            first = ckpt.write_generation(td, self.state(1), self.identity)
            second = ckpt.write_generation(td, self.state(2, first["sha256"]), self.identity)
            with (Path(td) / second["file"]).open("ab") as f:
                f.write(b"corrupt")
            restored, entry = ckpt.load_latest(td)
            self.assertEqual(restored["step"], 1)
            self.assertEqual(entry["sha256"], first["sha256"])

    def test_fallback_can_continue_checkpoint_chain(self):
        with tempfile.TemporaryDirectory() as td:
            first=ckpt.write_generation(td,self.state(1),self.identity)
            second=ckpt.write_generation(td,self.state(2,first["sha256"]),self.identity)
            with (Path(td)/second["file"]).open("ab") as f:f.write(b"corrupt")
            state,entry=ckpt.load_latest(td)
            self.assertEqual(entry,first)
            ckpt.repair_local_manifest(td,entry)
            self.assertFalse((Path(td)/second["file"]).exists())
            self.assertTrue((Path(td)/"quarantine"/second["file"]).exists())
            third=ckpt.write_generation(td,self.state(2,entry["sha256"]),self.identity)
            state,entry=ckpt.load_latest(td)
            self.assertEqual(entry,third)
            self.assertEqual(state["step"],2)
            self.assertEqual(len(ckpt._read_manifest(Path(td))["generations"]),2)

    def test_publish_snapshot_contains_two_verified_generations(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            first = ckpt.write_generation(root, self.state(1), self.identity)
            ckpt.write_generation(root, self.state(2, first["sha256"]), self.identity)
            snapshot = ckpt.make_publication_snapshot(root, Path(td) / "publish")
            self.assertEqual(len(list(snapshot.glob("checkpoint-step-*.pt"))), 2)
            for item in json.loads((snapshot / "manifest.json").read_text())["generations"]:
                ckpt._verify_entry(snapshot, item)

    def test_prune_retains_two_manifest_generations(self):
        with tempfile.TemporaryDirectory() as td:
            first = ckpt.write_generation(td, self.state(1), self.identity)
            second = ckpt.write_generation(td, self.state(2, first["sha256"]), self.identity)
            third = ckpt.write_generation(td, self.state(3, second["sha256"]), self.identity)
            self.assertEqual(len(ckpt.prune_local_generations(td, keep=2)), 1)
            restored, entry = ckpt.load_latest(td)
            self.assertEqual(restored["step"], 3)
            self.assertEqual(entry["sha256"], third["sha256"])

    def test_incomplete_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                ckpt.write_generation(td, {"step": 1}, self.identity)


if __name__ == "__main__":
    unittest.main()
