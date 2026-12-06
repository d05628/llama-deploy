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

    @staticmethod
    def _json(url, data=None):
        body = None if data is None else json.dumps(data).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json", "X-Manager-Token": manager.SESSION_TOKEN,
        })
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.load(response)
