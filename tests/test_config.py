"""Offline unit tests for unified config normalisation and validation."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import yaml

from src.config import (
    load_config,
    normalise_and_validate_config,
    normalise_matter_toggle,
)


class TestConfigNormalisation(unittest.TestCase):
    def test_defaults_on_minimal_config(self):
        cfg = normalise_and_validate_config({})
        gen = cfg["generation_params"]
        api = cfg["api_settings"]
        self.assertEqual(gen["target_chapters"], 0)
        self.assertEqual(gen["max_chapters"], 60)
        self.assertEqual(gen["effective_max_chapters"], 60)
        self.assertEqual(gen["target_words_per_chapter"], 2000)
        self.assertEqual(gen["max_revision_rounds"], 3)
        self.assertEqual(gen["max_minor_issues"], 3)
        self.assertEqual(api["max_turns"], 0)
        self.assertEqual(api["context_window"], 0)
        self.assertEqual(gen["front_matter"]["table_of_contents"], "auto")
        self.assertEqual(gen["back_matter"]["bibliography"], "auto")

    def test_tristate_matter_normalisation(self):
        self.assertEqual(normalise_matter_toggle("auto"), "auto")
        self.assertEqual(normalise_matter_toggle(None), "auto")
        self.assertEqual(normalise_matter_toggle(""), "auto")
        self.assertIs(normalise_matter_toggle(True), True)
        self.assertIs(normalise_matter_toggle("include"), True)
        self.assertIs(normalise_matter_toggle("yes"), True)
        self.assertIs(normalise_matter_toggle(False), False)
        self.assertIs(normalise_matter_toggle("exclude"), False)
        self.assertIs(normalise_matter_toggle("no"), False)
        with self.assertRaises(ValueError):
            normalise_matter_toggle("maybe", key_name="front_matter.preface")

    def test_numeric_bounds_and_effective_max_chapters(self):
        cfg = normalise_and_validate_config(
            {
                "generation_params": {
                    "target_chapters": 80,
                    "max_chapters": 60,
                    "max_revision_rounds": 0,
                    "max_minor_issues": 0,
                }
            }
        )
        self.assertEqual(cfg["generation_params"]["effective_max_chapters"], 80)
        self.assertEqual(cfg["generation_params"]["max_revision_rounds"], 0)
        self.assertEqual(cfg["generation_params"]["max_minor_issues"], 0)

        with self.assertRaises(ValueError):
            normalise_and_validate_config({"generation_params": {"max_chapters": 0}})
        with self.assertRaises(ValueError):
            normalise_and_validate_config(
                {"generation_params": {"max_revision_rounds": -1}}
            )
        with self.assertRaises(ValueError):
            normalise_and_validate_config(
                {"generation_params": {"max_minor_issues": -1}}
            )
        with self.assertRaises(ValueError):
            normalise_and_validate_config({"api_settings": {"max_turns": -2}})
        with self.assertRaises(ValueError):
            normalise_and_validate_config({"generation_params": {"max_chapters": True}})

    def test_deprecated_legacy_keys_emit_warnings(self):
        legacy_cfg = {
            "generation_params": {
                "is_fiction": True,
                "fiction_chapter_count": 20,
                "generate_character_list": False,
                "length_modifier": "long",
                "num_chapter_fallback": 3,
                "generate_foreword": False,
            },
            "api_settings": {
                "enable_memory_tools": True,
                "enable_scratchpad_tools": True,
                "base_scratchpad_dir": "old",
            },
        }
        with self.assertLogs(level="WARNING") as logs:
            normalise_and_validate_config(legacy_cfg)
        joined = "\n".join(logs.output)
        self.assertIn("is_fiction", joined)
        self.assertIn("fiction_chapter_count", joined)
        self.assertIn("generate_character_list", joined)
        self.assertIn("enable_memory_tools", joined)

    def test_load_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = pathlib.Path(tmp) / "test.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "generation_params": {
                            "main_topic": "Quantum Algebra",
                            "front_matter": {"dedication": "exclude"},
                            "back_matter": {"glossary": "include"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_config(str(cfg_path))
            self.assertEqual(
                loaded["generation_params"]["front_matter"]["dedication"],
                False,
            )
            self.assertEqual(
                loaded["generation_params"]["back_matter"]["glossary"],
                True,
            )
            self.assertIs(loaded["generation_params"]["enable_global_review"], True)
            self.assertEqual(
                loaded["generation_params"]["max_global_review_chapters"], 5
            )

    def test_global_review_config_validation(self):
        cfg_bad_bool = {
            "generation_params": {"enable_global_review": "yes"},
            "api_settings": {"provider": "llama_cpp"},
        }
        with self.assertRaises(ValueError):
            normalise_and_validate_config(cfg_bad_bool)

        cfg_bad_cap = {
            "generation_params": {"max_global_review_chapters": -1},
            "api_settings": {"provider": "llama_cpp"},
        }
        with self.assertRaises(ValueError):
            normalise_and_validate_config(cfg_bad_cap)


if __name__ == "__main__":
    unittest.main()
