import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import manager


class StrataManagerTests(unittest.TestCase):
    def test_pack_catalog_and_compatible_gguf(self):
        catalog = manager.get_source("strata", {})
        self.assertEqual(len(catalog.search("Qwen4")), 2)
        self.assertEqual([row["id"] for row in catalog.search("Qwen4 Balanced")],
                         [manager.STRATA_NATIVE_REPO])
        self.assertEqual(catalog.search("gemma"), [])
        self.assertEqual([row["quant"] for row in catalog.list_files(manager.STRATA_NATIVE_REPO)],
                         ["Compact", "Balanced", "Ultra"])
        self.assertEqual(catalog.list_files(manager.STRATA_IQ4_REPO)[0]["shard_count"], 2)

    def test_market_selection_dispatches_strata_preparation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.jsonc"
            cfg = manager.default_config()
            cfg["model"].update(shard_files=["old-shard.gguf"], mmproj_file="old-mmproj.gguf")
            cfg["server"].update(qwen4_drafting="off", ctx_size=65536)
            path.write_text(json.dumps(cfg), encoding="utf-8")
            with patch.object(manager, "CONFIG_FILE", path), patch.object(
                manager.deploy_mgr, "_start_task", return_value={"status": "ok"}
            ) as task, manager.http.server.ThreadingHTTPServer(
                ("127.0.0.1", 0), manager.APIHandler
            ) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                url = f"http://127.0.0.1:{server.server_port}"
                try:
                    market = self._json(url + "/api/files/" + manager.STRATA_NATIVE_REPO + "?source=strata")
                    for model in [*market["files"], *manager.StrataSource().list_files(manager.STRATA_IQ4_REPO)]:
                        with self.subTest(model=model["filename"]):
                            result = self._json(url + "/api/config/model", {
                                "repo_id": manager.STRATA_NATIVE_REPO if model.get("strata_native") else manager.STRATA_IQ4_REPO,
                                "model_file": model["filename"], "source": "strata",
                            })
                            self.assertEqual(result["status"], "ok")
                            saved = self._json(url + "/api/config")
                            self.assertEqual(saved["server"]["engine"], "strata")
                            self.assertEqual(saved["server"]["qwen4_drafting"], "off")
                            self.assertEqual(saved["server"]["ctx_size"], 65536)
                            self.assertEqual(saved["model"]["model_file"], model["filename"])
                            self.assertEqual(saved["model"]["mmproj_file"], "")
                            self.assertNotIn("shard_files", saved["model"])
                            self.assertEqual(self._json(url + "/api/deploy", {})["status"], "ok")
                            self.assertEqual(task.call_args.args[0][-1], "prepare-qwen4")
                finally:
                    server.shutdown()
                    thread.join(timeout=2)

    def test_library_lists_packs_and_primary_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder)
            native = "Qwen4-35B-A3B-Balanced.strata"
            iq4 = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            gguf = "Other-model-Q4_K_M.gguf"
            for filename in (native, iq4, gguf, iq4.replace("00001", "00002"),
                             "Qwen4-35B-A3B-PLE-Q4.gguf", "trunk40-ud-iq4_xs.gguf",
                             "Qwen4-35B-A3B-Vision.strata", "Qwen4-35B-A3B-MTP.strata"):
                (models / filename).touch()
            with patch.object(manager, "MODELS_DIR", models), patch.object(
                manager, "CONFIG_FILE", models / "config.jsonc"
            ):
                self.assertEqual({row["filename"] for row in manager.ModelLibrary.scan()},
                                 {native, iq4, gguf})
                for filename in (native, iq4):
                    self.assertEqual(manager.ModelLibrary.activate(filename)["status"], "ok")
                    self.assertEqual(manager.parse_jsonc(manager.CONFIG_FILE)["server"]["engine"], "strata")
                    self.assertEqual([row["filename"] for row in manager.ModelLibrary.scan() if row["is_active"]],
                                     [filename])
                self.assertEqual(manager.ModelLibrary.activate(gguf)["status"], "ok")
                self.assertEqual(manager.parse_jsonc(manager.CONFIG_FILE)["server"]["engine"], "llama.cpp")

    def test_qwen4_catalog_and_config_preserve_tuning_and_vram_reserve(self):
        catalog = manager.get_source("strata", {})
        gguf_rows = catalog.list_files(manager.STRATA_IQ4_REPO)
        self.assertEqual(
            [row["quant"] for row in gguf_rows],
            ["UD-IQ4_XS", "UD-Q4_K_XL", "UD-IQ3_XXS", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL"],
        )
        defaults = manager.default_config()["server"]
        for key in ("qwen4_drafting", "qwen4_effort", "qwen4_kv", "qwen4_ple", "qwen4_loop", "qwen4_multi_gpu"):
            self.assertIn(key, defaults)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.jsonc"
            cfg = manager.default_config()
            cfg["server"]["qwen4_vram_reserve_mb"] = 1280
            path.write_text(json.dumps(cfg), encoding="utf-8")
            with patch.object(manager, "CONFIG_FILE", path), manager.http.server.ThreadingHTTPServer(
                ("127.0.0.1", 0), manager.APIHandler
            ) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                url = f"http://127.0.0.1:{server.server_port}"
                try:
                    html = urllib.request.urlopen(url + "/", timeout=5).read().decode("utf-8")
                    self.assertIn("qwen4_vram_reserve_mb:oldServer.qwen4_vram_reserve_mb", html)
                    updated_cfg = manager.parse_jsonc(path)
                    updated_cfg["server"].update({
                        "engine": "strata",
                        "ctx_size": 262144,
                        "qwen4_drafting": "on",
                        "qwen4_effort": "high",
                        "qwen4_kv": "int8",
                        "qwen4_ple": "q4",
                        "qwen4_loop": "off",
                        "qwen4_multi_gpu": "off",
                    })
                    resp = self._json(url + "/api/config", updated_cfg)
                    self.assertEqual(resp["status"], "ok")
                    saved = manager.parse_jsonc(path)["server"]
                    self.assertEqual(saved["qwen4_vram_reserve_mb"], 1280)
                    self.assertEqual(saved["qwen4_kv"], "int8")
                    self.assertEqual(saved["qwen4_multi_gpu"], "off")
                    self.assertEqual(saved["ctx_size"], 262144)
                finally:
                    server.shutdown()
                    thread.join(timeout=2)

    @staticmethod
    def _json(url, data=None):
        body = None if data is None else json.dumps(data).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json", "X-Manager-Token": manager.SESSION_TOKEN,
        })
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.load(response)
