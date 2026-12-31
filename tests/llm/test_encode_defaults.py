# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""``EncodeConfig.from_pretrained`` reads Sentence-Transformers checkpoint files."""

import json
import os
import tempfile
import unittest

from pace.llm.pooling import EncodeConfig, PoolingType

os.environ["PACE_LOG_LEVEL"] = "none"


class EncodeConfigFromPretrainedTests(unittest.TestCase):
    def _write(self, root, relative, payload):
        path = os.path.join(root, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    def test_missing_st_files_keep_historical_defaults(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = EncodeConfig.from_pretrained(root)
            self.assertEqual(cfg.pooling, PoolingType.CLS)
            self.assertTrue(cfg.normalize)

    def test_mmbert_style_mean_without_normalize(self):
        with tempfile.TemporaryDirectory() as root:
            self._write(
                root,
                "1_Pooling/config.json",
                {
                    "pooling_mode_cls_token": False,
                    "pooling_mode_mean_tokens": True,
                    "pooling_mode_lasttoken": False,
                },
            )
            self._write(
                root,
                "modules.json",
                [
                    {
                        "idx": 0,
                        "name": "0",
                        "path": "",
                        "type": "sentence_transformers.models.Transformer",
                    },
                    {
                        "idx": 1,
                        "name": "1",
                        "path": "1_Pooling",
                        "type": "sentence_transformers.models.Pooling",
                    },
                ],
            )
            cfg = EncodeConfig.from_pretrained(root)
            self.assertEqual(cfg.pooling, PoolingType.MEAN)
            self.assertFalse(cfg.normalize)

    def test_bge_style_cls_with_normalize_module(self):
        with tempfile.TemporaryDirectory() as root:
            self._write(
                root,
                "1_Pooling/config.json",
                {
                    "pooling_mode_cls_token": True,
                    "pooling_mode_mean_tokens": False,
                },
            )
            self._write(
                root,
                "modules.json",
                [
                    {
                        "idx": 1,
                        "name": "1",
                        "path": "1_Pooling",
                        "type": "sentence_transformers.models.Pooling",
                    },
                    {
                        "idx": 2,
                        "name": "2",
                        "path": "2_Normalize",
                        "type": "sentence_transformers.models.Normalize",
                    },
                ],
            )
            cfg = EncodeConfig.from_pretrained(root)
            self.assertEqual(cfg.pooling, PoolingType.CLS)
            self.assertTrue(cfg.normalize)

    def test_pooling_path_from_modules_json(self):
        with tempfile.TemporaryDirectory() as root:
            self._write(
                root,
                "pooling/config.json",
                {
                    "pooling_mode_cls_token": False,
                    "pooling_mode_mean_tokens": True,
                    "pooling_mode_lasttoken": False,
                },
            )
            self._write(
                root,
                "modules.json",
                [
                    {
                        "idx": 0,
                        "name": "0",
                        "path": "",
                        "type": "sentence_transformers.models.Transformer",
                    },
                    {
                        "idx": 1,
                        "name": "1",
                        "path": "pooling",
                        "type": "sentence_transformers.models.Pooling",
                    },
                ],
            )
            cfg = EncodeConfig.from_pretrained(root)
            self.assertEqual(cfg.pooling, PoolingType.MEAN)
            self.assertFalse(cfg.normalize)


if __name__ == "__main__":
    unittest.main()
