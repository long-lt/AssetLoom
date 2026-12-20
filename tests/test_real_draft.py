import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from prototype.real_draft import load_courier_draft


class RealDraftTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "courier-sdxl-draft.png"
        Image.new("RGB", (12, 24), "yellow").save(self.file)
        self.receipt = self.root / "courier-sdxl-draft.json"
        self.data = dict(schema="assetloom-real-draft-v1", file=self.file.name,
            provider="diffusers_cuda", status="draft", kind="concept", alpha="none",
            model="stabilityai/stable-diffusion-xl-base-1.0", model_revision="1"*40,
            device="test fixture", width=12,height=24,seed=5,steps=25,prompt="synthetic",
            load_s=1.0,generation_s=2.0,peak_cuda_allocated_mib=1.0,
            sha256=hashlib.sha256(self.file.read_bytes()).hexdigest())
        self.write()

    def write(self):
        self.receipt.write_text(json.dumps(self.data),encoding="utf-8")

    def test_original_bytes_and_draft_state(self):
        draft = load_courier_draft(self.root)
        self.assertEqual(draft.png, self.file.read_bytes())
        self.assertEqual(draft.metadata["status"], "draft")

    def test_rejects_changed_image(self):
        self.file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash"):
            load_courier_draft(self.root)

    def test_rejects_wrong_approval(self):
        self.data["status"] = "approved"
        self.write()
        with self.assertRaisesRegex(ValueError, "approval"):
            load_courier_draft(self.root)
