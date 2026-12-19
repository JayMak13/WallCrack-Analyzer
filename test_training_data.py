import hashlib
import tempfile
import unittest
from pathlib import Path

from training_data import labeled_samples, stratified_split, validation_metadata, verify_checkpoint


class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.labels = ["horizontal", "vertical"]
        self.mapping = {"HORIZONTAL": "horizontal", "VERTICAL": "vertical"}
        for folder in self.mapping:
            d = self.root / folder
            d.mkdir()
            for phase in range(3):
                (d / f"{phase}.png").write_bytes(f"identity {folder} {phase}".encode())
            (d / "duplicate.png").write_bytes(f"identity {folder} 0".encode())

    def test_deduplication_and_deterministic_class_coverage(self):
        samples = labeled_samples(self.root, self.mapping, self.labels)
        self.assertEqual(len(samples), 6)
        a, b = stratified_split(samples, 2)
        self.assertEqual((a, b), stratified_split(samples, 2))
        self.assertEqual({cls for _, cls in a}, {0, 1})
        self.assertEqual({cls for _, cls in b}, {0, 1})
        self.assertFalse(set(a) & set(b))

    def test_rejects_same_image_with_conflicting_labels(self):
        (self.root / "HORIZONTAL" / "conflict.png").write_bytes(b"identity VERTICAL 0")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            labeled_samples(self.root, self.mapping, self.labels)

    def test_requires_distinct_examples_in_every_class(self):
        for p in (self.root / "VERTICAL").glob("*.png"):
            p.unlink()
        with self.assertRaisesRegex(ValueError, "vertical: 0"):
            labeled_samples(self.root, self.mapping, self.labels)

    def test_checkpoint_hash_and_legacy_exclusion(self):
        model = self.root / "reviewed.pt"
        model.write_bytes(b"test content, not a checkpoint")
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        self.assertEqual(verify_checkpoint(model, digest, self.root / "other.pt"), model.resolve())
        with self.assertRaisesRegex(ValueError, "does not match"):
            verify_checkpoint(model, "a"*64, self.root / "other.pt")
        with self.assertRaisesRegex(ValueError, "legacy"):
            verify_checkpoint(model, digest, model)

    def test_rejects_invalid_metadata(self):
        for accuracy in (float('nan'), True, "0.99", -1, 2):
            with self.assertRaises(ValueError):
                validation_metadata({"class_names": self.labels, "model_state_dict": {}, "validation_accuracy": accuracy}, self.labels)
        validation_metadata({"class_names": self.labels, "model_state_dict": {}, "validation_accuracy": .5}, self.labels)


if __name__ == '__main__':
    unittest.main()
