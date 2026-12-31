# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RemoteEntryNotFoundError,
)
from huggingface_hub.utils import filter_repo_objects
from torch.testing._internal.common_utils import TestCase
from transformers import LlamaConfig

from pace.llm.models import hf_utils
from pace.llm.models.hf_utils import (
    download_or_cached_weights,
    load_tokenizer,
    resolve_model_path,
)


class TestHubDownload(TestCase):
    """Hub ids resolve to a cached snapshot, checked against the native model list unless told not to."""

    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        LlamaConfig(architectures=["Mistral3ForConditionalGeneration"]).save_pretrained(
            f"{cache.name}/config"
        )
        self.snapshot = Path(cache.name) / "snapshot"
        patch.multiple(
            hf_utils.constants, HF_HUB_CACHE=cache.name, HF_HUB_OFFLINE=True
        ).start()
        self.config_download = patch.object(
            hf_utils, "hf_hub_download", return_value=f"{cache.name}/config/config.json"
        ).start()
        self.snapshot_download = patch.object(
            hf_utils, "snapshot_download", return_value=str(self.snapshot)
        ).start()
        self.addCleanup(patch.stopall)

    def test_an_architecture_outside_the_native_list_is_refused_by_default(self):
        """The native backend's model list still gates the default."""
        with self.assertRaisesRegex(ValueError, "not supported"):
            download_or_cached_weights("mistralai/model")
        self.snapshot_download.assert_not_called()

    def test_any_architecture_is_downloaded_when_not_native_only(self):
        """The config is not checked."""
        self.assertEqual(
            resolve_model_path("mistralai/model", native_only=False), self.snapshot
        )
        self.config_download.assert_not_called()

    def test_only_the_files_transformers_loads_are_downloaded(self):
        """Meta's original checkpoint and Mistral's consolidated copy of the weights are skipped."""
        download_or_cached_weights("someone/model", native_only=False)
        files = [
            "config.json",
            "model-00001-of-00002.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json",
            "README.md",
            "original/consolidated.00.pth",
            "original/params.json",
            "consolidated-00001-of-00002.safetensors",
            "consolidated.safetensors.index.json",
        ]
        kept = filter_repo_objects(
            files,
            ignore_patterns=self.snapshot_download.call_args.kwargs["ignore_patterns"],
        )
        self.assertEqual(list(kept), files[:4])


class TestLoadTokenizer(TestCase):
    """transformers' Mistral regex fix is asked for only where there is a tokenizer.json for it to repair."""

    def setUp(self):
        self.from_pretrained = patch.object(
            hf_utils.AutoTokenizer, "from_pretrained"
        ).start()
        self.addCleanup(patch.stopall)

    def _directory(self, *files):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        for name in files:
            Path(directory.name, name).write_text("{}")
        return directory.name

    def test_a_tokenizer_json_is_loaded_with_the_regex_fix(self):
        path = self._directory("tokenizer.json", "tokenizer_config.json")
        load_tokenizer(path)
        self.from_pretrained.assert_called_once_with(path, fix_mistral_regex=True)

    def test_a_checkpoint_with_only_tekken_json_is_loaded_as_transformers_chooses(self):
        path = self._directory("tekken.json")
        load_tokenizer(path)
        self.from_pretrained.assert_called_once_with(path)

    def test_a_hub_id_asks_the_hub_client_for_its_tokenizer_json(self):
        mistral = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
        with patch.object(
            hf_utils, "hf_hub_download", return_value="/cache/tokenizer.json"
        ) as download:
            load_tokenizer(mistral)
        download.assert_called_once_with(mistral, "tokenizer.json")
        self.from_pretrained.assert_called_with(mistral, fix_mistral_regex=True)

        voxtral = "mistralai/Voxtral-Mini-3B-2507"
        for missing in (
            RemoteEntryNotFoundError("404", response=Mock(status_code=404, headers={})),
            LocalEntryNotFoundError("not cached, and the Hub cannot be reached"),
        ):
            with self.subTest(error=type(missing).__name__):
                with patch.object(hf_utils, "hf_hub_download", side_effect=missing):
                    load_tokenizer(voxtral)
                self.from_pretrained.assert_called_with(voxtral)

    def test_a_cached_tokenizer_json_is_found_when_the_hub_fails(self):
        repo, commit = "pace-tests/cached-tokenizer", "0" * 40
        cache = self._directory()
        folder = Path(cache, "models--pace-tests--cached-tokenizer")
        (folder / "refs").mkdir(parents=True)
        (folder / "refs" / "main").write_text(commit)
        (folder / "snapshots" / commit).mkdir(parents=True)
        (folder / "snapshots" / commit / "tokenizer.json").write_text("{}")
        unavailable = HfHubHTTPError(
            "503 Server Error", response=Mock(status_code=503, headers={})
        )
        with (
            patch.multiple(
                hf_utils.constants, HF_HUB_CACHE=cache, HF_HUB_OFFLINE=False
            ),
            patch(
                "huggingface_hub.file_download.get_hf_file_metadata",
                side_effect=unavailable,
            ),
        ):
            load_tokenizer(repo)
        self.from_pretrained.assert_called_once_with(repo, fix_mistral_regex=True)
