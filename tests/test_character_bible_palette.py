"""Tests for Character Bible locked_palette hex validation in the backend."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from backend.storage import AssetLoomStore

try:
    from fastapi.testclient import TestClient
    from backend.app import create_app
except ImportError:  # pragma: no cover - exercised only without FastAPI installed
    TestClient = None  # type: ignore[assignment]
    create_app = None  # type: ignore[assignment]


def _create_project(store: AssetLoomStore, project_id: str = "svhk_palette") -> None:
    store.create_project(
        project_id=project_id,
        name="Palette Test",
        style_guide_id="SVHK_2D_MOBILE_V1",
    )


class TestCharacterBiblePaletteStore(unittest.TestCase):
    def test_valid_palette_is_normalized_and_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AssetLoomStore(Path(tmp))
            _create_project(store)

            bible = store.upsert_character_bible(
                project_id="svhk_palette",
                character_id="VN-029",
                name="Ly Thuong Kiet",
                canonical_prompt="Song-era Vietnamese general",
                locked_palette=["#2d5fa0", "D9A441", " #b43228 "],
            )
            expected = ["#2D5FA0", "#D9A441", "#B43228"]
            self.assertEqual(bible["locked_palette"], expected)

            reopened = AssetLoomStore(Path(tmp))
            self.assertEqual(
                reopened.get_character_bible("svhk_palette", "VN-029")["locked_palette"],
                expected,
            )

    def test_empty_palette_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AssetLoomStore(Path(tmp))
            _create_project(store)

            bible = store.upsert_character_bible(
                project_id="svhk_palette",
                character_id="VN-029",
                name="Ly Thuong Kiet",
                canonical_prompt="Song-era Vietnamese general",
                locked_palette=[],
            )
            self.assertEqual(bible["locked_palette"], [])

    def test_invalid_palette_is_rejected_without_overwriting_existing_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AssetLoomStore(Path(tmp))
            _create_project(store)
            before = store.upsert_character_bible(
                project_id="svhk_palette",
                character_id="VN-029",
                name="Ly Thuong Kiet",
                canonical_prompt="Song-era Vietnamese general",
                locked_palette=["#2D5FA0", "#D9A441"],
            )

            with self.assertRaises(ValueError):
                store.upsert_character_bible(
                    project_id="svhk_palette",
                    character_id="VN-029",
                    name="Changed name",
                    canonical_prompt="Changed prompt",
                    locked_palette=["#2D5FA0", "not-a-hex-color"],
                )

            after = store.get_character_bible("svhk_palette", "VN-029")
            self.assertEqual(after["name"], before["name"])
            self.assertEqual(after["canonical_prompt"], before["canonical_prompt"])
            self.assertEqual(after["locked_palette"], before["locked_palette"])

    def test_invalid_palette_entries_are_rejected(self) -> None:
        cases = [
            ["red"],
            ["#12345"],
            ["#1234567"],
            ["#GGGGGG"],
            [""],
            ["   "],
            [123],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            store = AssetLoomStore(Path(tmp))
            _create_project(store)

            for index, palette in enumerate(cases):
                with self.subTest(palette=palette):
                    with self.assertRaises(ValueError):
                        store.upsert_character_bible(
                            project_id="svhk_palette",
                            character_id=f"VN-{index:03d}",
                            name="Invalid Palette",
                            canonical_prompt="test",
                            locked_palette=palette,  # type: ignore[arg-type]
                        )

    def test_existing_valid_legacy_palette_is_read_unchanged(self) -> None:
        """Valid rows written before validation must remain readable as-is."""
        with tempfile.TemporaryDirectory() as tmp:
            store = AssetLoomStore(Path(tmp))
            _create_project(store)
            store.upsert_character_bible(
                project_id="svhk_palette",
                character_id="VN-029",
                name="Ly Thuong Kiet",
                canonical_prompt="Song-era Vietnamese general",
                locked_palette=["#2D5FA0"],
            )

            legacy_palette = ["#2d5fa0", "D9A441"]
            conn = sqlite3.connect(store.db_path)
            try:
                conn.execute(
                    """
                    UPDATE character_bibles
                    SET locked_palette_json = ?
                    WHERE project_id = ? AND character_id = ?
                    """,
                    (json.dumps(legacy_palette), "svhk_palette", "VN-029"),
                )
                conn.commit()
            finally:
                conn.close()

            reopened = AssetLoomStore(Path(tmp))
            self.assertEqual(
                reopened.get_character_bible("svhk_palette", "VN-029")["locked_palette"],
                legacy_palette,
            )


@unittest.skipUnless(TestClient is not None, "fastapi is not installed")
class TestCharacterBiblePaletteApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        assert create_app is not None
        self.client = TestClient(create_app(data_dir=Path(self._tmp.name)))
        created = self.client.post(
            "/api/projects",
            json={
                "project_id": "svhk_palette",
                "name": "Palette API Test",
                "style_guide_id": "SVHK_2D_MOBILE_V1",
                "target_engine": "Godot 4",
                "cell_size": 320,
                "fps": 20,
            },
        )
        self.assertEqual(created.status_code, 201)

    def _character_payload(self, **overrides: object) -> dict[str, object]:
        payload: dict[str, object] = {
            "character_id": "VN-029",
            "name": "Ly Thuong Kiet",
            "canonical_prompt": "Song-era Vietnamese general",
            "locked_palette": ["#2D5FA0", "#D9A441"],
        }
        payload.update(overrides)
        return payload

    def test_api_accepts_valid_palette_and_rejects_invalid_update(self) -> None:
        accepted = self.client.post(
            "/api/projects/svhk_palette/characters",
            json=self._character_payload(locked_palette=["#2d5fa0", "D9A441"]),
        )
        self.assertEqual(accepted.status_code, 201)
        self.assertEqual(accepted.json()["locked_palette"], ["#2D5FA0", "#D9A441"])

        rejected = self.client.post(
            "/api/projects/svhk_palette/characters",
            json=self._character_payload(
                name="Changed name",
                locked_palette=["#2D5FA0", "not-a-hex-color"],
            ),
        )
        self.assertEqual(rejected.status_code, 400)
        self.assertIn("locked_palette", rejected.json()["detail"])

        listing = self.client.get("/api/projects/svhk_palette/characters")
        self.assertEqual(listing.status_code, 200)
        characters = listing.json()["characters"]
        self.assertEqual(len(characters), 1)
        self.assertEqual(characters[0]["name"], "Ly Thuong Kiet")
        self.assertEqual(characters[0]["locked_palette"], ["#2D5FA0", "#D9A441"])

    def test_api_rejects_invalid_palette_for_new_character(self) -> None:
        rejected = self.client.post(
            "/api/projects/svhk_palette/characters",
            json=self._character_payload(
                character_id="VN-030",
                locked_palette=["#GGGGGG"],
            ),
        )
        self.assertEqual(rejected.status_code, 400)

        listing = self.client.get("/api/projects/svhk_palette/characters")
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json()["characters"], [])


if __name__ == "__main__":
    unittest.main()
