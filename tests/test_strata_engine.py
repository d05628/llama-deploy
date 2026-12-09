import unittest
from pathlib import Path
from unittest import mock

import run
import strata_engine


GPUS = [{"index": 0, "name": "RTX 3060 Ti", "vram_mb": 8192, "vram_free_mb": 8024},
        {"index": 1, "name": "RTX 5060 Ti", "vram_mb": 16311, "vram_free_mb": 15057}]


class StrataLaunchTests(unittest.TestCase):
    def test_main_card_is_the_biggest_one(self):
        self.assertEqual(strata_engine.gpu_roles(GPUS), "1=main,0=helper")
        # a nearly full card is left out instead of over-committing it
        busy = [dict(GPUS[0], vram_free_mb=900), GPUS[1]]
        self.assertEqual(strata_engine.gpu_roles(busy), "1=main,0=off")
        self.assertEqual(strata_engine.gpu_roles(GPUS[1:]), "")
        # the 16GB card briefly busy (a server still unloading) must not hand main to the 8GB one
        unloading = [GPUS[0], dict(GPUS[1], vram_free_mb=600)]
        self.assertEqual(strata_engine.gpu_roles(unloading), "1=main,0=helper")

    def test_main_card_that_drives_a_display_keeps_memory_for_the_desktop(self):
        def reserve(displays):
            args = strata_engine.launch_args({}, Path("m.gguf"), False, GPUS, displays=displays)
            return [a for a in args if a.startswith("vram-reserve-mib=")]
        self.assertEqual(reserve({1}), [f"vram-reserve-mib={strata_engine.DISPLAY_RESERVE_MIB}"])
        self.assertEqual(reserve({0}), [])
        self.assertEqual(reserve(set()), [])

    def test_display_query_reads_nvidia_smi(self):
        out = mock.Mock(stdout="0, Disabled\n1, Enabled\n")
        with mock.patch("subprocess.run", return_value=out):
            self.assertEqual(strata_engine.display_gpus(), {1})
        with mock.patch("subprocess.run", side_effect=OSError):
            self.assertEqual(strata_engine.display_gpus(), set())

    def test_launch_uses_existing_files_local_access_and_configured_port(self):
        cfg = {"server": {"port": 8080, "ctx_size": 0}}
        args = strata_engine.launch_args(cfg, Path("m.gguf"), False, GPUS, displays=set())
        def value(flag):
            return args[args.index(flag) + 1]
        self.assertEqual(value("--model-path"), "m.gguf")
        self.assertEqual(value("--context"), str(strata_engine.DEFAULT_CONTEXT))
        self.assertEqual(value("--port"), "8080")
        self.assertEqual(value("--access"), "local")
        self.assertEqual(value("--vision"), "off")
        self.assertEqual(value("--gpu-roles"), "1=main,0=helper")
        self.assertIn("--no-tui", args)
        self.assertEqual(Path(args[1]).name, "strata.py")

    def test_vision_runs_on_the_gpu_and_context_follows_the_server_setting(self):
        args = strata_engine.launch_args({"server": {"ctx_size": 32768}}, Path("m.gguf"), True, GPUS, displays=set())
        self.assertEqual(args[args.index("--vision") + 1], "gpu")
        self.assertEqual(args[args.index("--context") + 1], "32768")

    def test_all_strata_files_stay_in_the_project(self):
        env = strata_engine.environment({"download": {"hf_mirror": "https://hf-mirror.com/"}})
        for key in ("APPDATA", "LOCALAPPDATA", "STRATA_INSTALL_DIR"):
            Path(env[key]).relative_to(strata_engine.BASE_DIR)
        self.assertEqual(env["HF_ENDPOINT"], "https://hf-mirror.com")
        self.assertNotIn("PYTHONPATH", env)

    def test_status_only_recognises_strata(self):
        class Resp:
            def __init__(self, body): self.body = body
            def read(self): return self.body
            def __enter__(self): return self
            def __exit__(self, *a): return False
        with mock.patch("urllib.request.urlopen", return_value=Resp(b'{"status":"ok","service":"strata"}')):
            self.assertTrue(strata_engine.status(8080))
        with mock.patch("urllib.request.urlopen", return_value=Resp(b'{"status":"ok"}')):
            self.assertEqual(strata_engine.status(8080), {})
        with mock.patch("urllib.request.urlopen", side_effect=OSError):
            self.assertEqual(strata_engine.status(8080), {})


class StrataUpdateCheckTests(unittest.TestCase):
    def check(self, engine_offered, control_offered="0.1.51"):
        payload = {"ok": True, "engine": {"installed": {"version": "0.1.50", "variant": "cuda13"},
                                          "offered": {"version": engine_offered}},
                   "control": {"installed": "0.1.51", "offered": control_offered}}
        done = mock.Mock(stdout="log line\n" + __import__("json").dumps(payload) + "\n")
        with mock.patch("subprocess.run", return_value=done), mock.patch.object(strata_engine, "stage_feed", return_value=None):
            return strata_engine.update_check({})

    def test_versions_are_compared_to_decide_whether_to_offer_an_upgrade(self):
        self.assertFalse(self.check("0.1.50")["update_available"])
        self.assertTrue(self.check("0.1.52")["update_available"])
        self.assertTrue(self.check("0.1.50", "0.1.53")["update_available"])
        self.assertEqual(self.check("0.1.50")["engine_variant"], "cuda13")

    def test_unreadable_output_is_reported_not_raised(self):
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout="")), \
                mock.patch.object(strata_engine, "stage_feed", return_value=None):
            self.assertIn("error", strata_engine.update_check({}))


class StrataUpdateRetryTests(unittest.TestCase):
    def run_update(self, outputs, cfg=None):
        calls = []
        def fake_popen(args, **kwargs):
            out, rc = outputs[len(calls)]
            calls.append(args[args.index("--feed") + 1])
            return mock.Mock(stdout=iter([out]), wait=mock.Mock(return_value=rc))
        with mock.patch("subprocess.Popen", side_effect=fake_popen), mock.patch("time.sleep"), \
                mock.patch.object(strata_engine, "stage_feed", return_value=None):
            rc = strata_engine.update(cfg or {}, say=lambda *_: None)
        return rc, calls

    def test_feed_read_errors_are_retried_then_succeed(self):
        unreadable = ("strata: the update feed could not be read: SSL EOF\n", 1)
        rc, calls = self.run_update([unreadable, ("Engine 0.1.51 is installed\n", 0)])
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [strata_engine.FEED_URL] * 2)

    def test_other_failures_are_not_retried(self):
        rc, calls = self.run_update([("test start failed, kept 0.1.50\n", 3)])
        self.assertEqual((rc, len(calls)), (3, 1))

    def test_absolute_package_uses_the_remote_signed_feed(self):
        import json
        import tempfile

        package_url = ("https://github.com/Niko1221/Strata/releases/download/v0.2.25/"
                       "strata-engine-0.1.73-windows-x86_64-cuda-cuda13.tar.gz")
        plan = {"ok": True, "engine": {"installed": {"version": "0.1.62"},
                                       "offered": {"version": "0.1.73", "url": package_url}}}

        def fetch(cfg, name, dest, sha256="", say=print):
            self.assertIn(name, ("strata-feed.json", "strata-feed.json.sig"))
            dest.write_text(json.dumps({}), encoding="utf-8")
            return True

        proc = mock.Mock(stdout=iter(()), wait=mock.Mock(return_value=0))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(strata_engine, "FEED_DIR", Path(tmp)), \
                mock.patch.object(strata_engine, "fetch_release_file", side_effect=fetch), \
                mock.patch.object(strata_engine, "_check", return_value=plan), \
                mock.patch("subprocess.Popen", return_value=proc) as popen:
            self.assertEqual(strata_engine.update({}, say=lambda *_: None), 0)
        args = popen.call_args.args[0]
        self.assertEqual(args[args.index("--feed") + 1], strata_engine.FEED_URL)

    def test_configured_github_mirror_is_tried_first(self):
        cfg = {"download": {"github_mirror": "https://ghproxy.example/"}}
        self.assertEqual(strata_engine.feed_urls(cfg)[:2],
                         ["https://ghproxy.example/" + strata_engine.FEED_URL, strata_engine.FEED_URL])
        # without one, GitHub first and the built-in mirror only as a fallback
        urls = strata_engine.feed_urls({})
        self.assertEqual(urls[0], strata_engine.FEED_URL)
        self.assertEqual(urls[1:], [f"{m}/{strata_engine.FEED_URL}" for m in strata_engine.FALLBACK_MIRRORS])

    def test_unreadable_feed_moves_on_to_the_next_address(self):
        unreadable = ("strata: the update feed could not be read: SSL EOF\n", 1)
        rc, calls = self.run_update([unreadable, unreadable, ("Engine 0.1.51 is installed\n", 0)])
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [strata_engine.FEED_URL] * 2 + [strata_engine.feed_urls({})[1]])


class StrataStagedFeedTests(unittest.TestCase):
    PLAN = {"ok": True, "hardware": {"platform": "windows-x86_64"},
            "engine": {"installed": {"version": "0.1.50"},
                       "offered": {"version": "0.1.52", "url": "strata-engine-0.1.52-win.tar.gz", "sha256": "e" * 64}},
            "control": {"installed": "0.1.51", "offered": "0.1.53"}}
    FEED = {"control": {"packages": [{"platform": "linux-x86_64", "url": "c-linux.tar.gz", "sha256": "l" * 64},
                                     {"platform": "windows-x86_64", "url": "c-win.zip", "sha256": "w" * 64}]}}

    def stage(self, plan):
        import json, tempfile
        fetched = []
        def fake_fetch(cfg, name, dest, sha256="", say=print):
            fetched.append((name, sha256))
            if name == "strata-feed.json":
                dest.write_text(json.dumps(self.FEED), encoding="utf-8")
            return True
        with tempfile.TemporaryDirectory() as tmp,                 mock.patch.object(strata_engine, "FEED_DIR", Path(tmp)),                 mock.patch.object(strata_engine, "fetch_release_file", side_effect=fake_fetch),                 mock.patch.object(strata_engine, "_check", return_value=plan):
            staged = strata_engine.stage_feed({}, packages=True, say=lambda *_: None)
        return staged, fetched

    def test_fetches_the_feed_signature_and_only_the_packages_this_pc_needs(self):
        staged, fetched = self.stage(self.PLAN)
        self.assertIsNotNone(staged)
        self.assertEqual(fetched, [("strata-feed.json", ""), ("strata-feed.json.sig", ""),
                                   ("strata-engine-0.1.52-win.tar.gz", "e" * 64), ("c-win.zip", "w" * 64)])

    def test_nothing_to_download_when_current(self):
        current = {**self.PLAN, "engine": {"installed": {"version": "0.1.52"}, "offered": {"version": "0.1.52", "url": "x"}},
                   "control": {"installed": "0.1.53", "offered": "0.1.53"}}
        _, fetched = self.stage(current)
        self.assertEqual([n for n, _ in fetched], ["strata-feed.json", "strata-feed.json.sig"])


class EngineSelectionTests(unittest.TestCase):
    def test_balanced_launch_uses_native_weights_ple_and_requested_drafter(self):
        model = Path("models/Qwen4-35B-A3B-Balanced.strata")
        cfg = {"server": {"qwen4_drafting": "on", "ctx_size": 65536}}
        args = strata_engine.launch_args(cfg, model, True, [])
        for option, expected in {"--family": "qwen4-35b-a3b", "--model": "balanced",
                                 "--model-path": str(model), "--ple": "q4", "--vision": "gpu",
                                 "--context": "65536", "--drafting": "mtp"}.items():
            self.assertEqual(args[args.index(option) + 1], expected)

    def test_qwen4_gguf_enables_its_image_encoder(self):
        model = Path("models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        cfg = {"server": {"engine": "strata"}, "model": {"model_file": model.name}}
        with mock.patch.object(run, "resolve_model", return_value=model), mock.patch.object(strata_engine, "available", return_value=True):
            self.assertEqual(run.strata_model(cfg), model)
        args = strata_engine.launch_args(cfg, model, True, [])
        self.assertEqual(args[args.index("--family") + 1], "qwen4-35b-a3b")
        self.assertEqual(args[args.index("--vision") + 1], "cpu")
        self.assertEqual(args[args.index("--context") + 1], "131072")
        self.assertEqual(Path(args[args.index("--model-path") + 1]), model.parent)

    def pick(self, engine, flash_next=True, available=True):
        cfg = {"server": {"engine": engine}, "model": {"model_file": "m.gguf"}}
        with mock.patch.object(run, "resolve_model", return_value=Path("m.gguf")), \
                mock.patch.object(run, "gguf_meta", return_value={}), \
                mock.patch.object(run, "is_qwen38_flash_next", return_value=flash_next), \
                mock.patch.object(strata_engine, "available", return_value=available):
            return run.strata_model(cfg)

    def test_strata_only_takes_flash_next(self):
        self.assertEqual(self.pick("strata"), Path("m.gguf"))
        self.assertIsNone(self.pick("llama.cpp"))
        self.assertIsNone(self.pick("strata", flash_next=False))
        self.assertIsNone(self.pick("strata", available=False))


class Qwen4TuningTests(unittest.TestCase):
    def test_qwen4_gguf_quants_and_native_tiers_classification(self):
        self.assertEqual(
            strata_engine.QWEN4_GGUF_QUANTS,
            ("ud-iq3_xxs", "ud-iq4_xs", "ud-q4_k_xl", "ud-q5_k_xl", "ud-q6_k_xl", "ud-q8_k_xl"),
        )
        self.assertEqual(strata_engine.QWEN4_NATIVE_TIERS, ("compact", "balanced", "ultra"))
        for quant in strata_engine.QWEN4_GGUF_QUANTS:
            model = Path(f"models/Qwen4-35B-A3B-{quant.upper()}-00001-of-00002.gguf")
            self.assertEqual(strata_engine.qwen4_gguf_quant(model), quant)
            self.assertTrue(strata_engine.is_qwen4_gguf(model))
            self.assertFalse(strata_engine.is_qwen4_native(model))
            self.assertEqual(strata_engine.qwen4_build(model), quant)
        for tier in strata_engine.QWEN4_NATIVE_TIERS:
            model = Path(f"models/Qwen4-35B-A3B-{tier.title()}.strata")
            self.assertEqual(strata_engine.qwen4_gguf_quant(model), "")
            self.assertFalse(strata_engine.is_qwen4_gguf(model))
            self.assertTrue(strata_engine.is_qwen4_native(model))
            self.assertEqual(strata_engine.qwen4_build(model), tier)

    def test_gguf_launch_args_tune_kv_conv_cache_and_display_reserve(self):
        model = Path("models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
        gpus = [
            {"index": 0, "vram_mb": 8192, "vram_free_mb": 8000},
            {"index": 1, "vram_mb": 16311, "vram_free_mb": 15000},
        ]
        cfg = {
            "server": {
                "ctx_size": 262144,
                "qwen4_drafting": "on",
                "qwen4_effort": "high",
                "qwen4_kv": "int8",
                "qwen4_loop": "off",
                "qwen4_multi_gpu": "auto",
            }
        }
        args = strata_engine.launch_args(cfg, model, True, gpus, displays={1})
        joined = " ".join(args)
        self.assertEqual(args[args.index("--model") + 1], "ud-q4_k_xl")
        self.assertEqual(args[args.index("--context") + 1], "262144")
        self.assertEqual(args[args.index("--gpu-roles") + 1], "1=main,0=off")
        self.assertIn("--set kv-resident=32768", joined)
        self.assertIn("--set conversation-cache-mib=4096", joined)
        self.assertIn("--set vram-reserve-mib=1280", joined)
        self.assertIn("--set adapt-every=1", joined)
        self.assertIn("--set adapt-swaps=80", joined)
        self.assertIn("--set adapt-decay=0.97", joined)
        self.assertIn("--set spec=4", joined)
        self.assertIn("--set spec-min-p=0.5", joined)

        cfg["server"]["qwen4_multi_gpu"] = "on"
        cfg["server"]["qwen4_vram_reserve_mb"] = 1536
        cfg["server"]["qwen4_drafting"] = "off"
        args_2gpu = strata_engine.launch_args(cfg, model, True, gpus, displays={1})
        joined_2gpu = " ".join(args_2gpu)
        self.assertEqual(args_2gpu[args_2gpu.index("--gpu-roles") + 1], "1=main,0=helper")
        self.assertIn("--set vram-reserve-mib=1536", joined_2gpu)
        self.assertNotIn("--set spec=4", joined_2gpu)

    def test_gguf_auto_selects_calibrated_expert_profile_when_present(self):
        import tempfile as _tempfile
        with _tempfile.TemporaryDirectory() as td:
            model = Path(td) / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            model.touch()
            cfg = {"server": {"ctx_size": 262144, "qwen4_drafting": "on"}}
            args_without = " ".join(strata_engine.launch_args(cfg, model, True, [], displays=set()))
            self.assertNotIn("expert-profile-40x256-calibrated.bin", args_without)
            cal = Path(td) / "expert-profile-40x256-calibrated.bin"
            cal.write_bytes(b"STRP")
            args_with = strata_engine.launch_args(cfg, model, True, [], displays=set())
            self.assertIn(f"expert-profile={cal}", " ".join(args_with))

    def test_native_launch_uses_vram_reserve_without_mib_suffix(self):
        model = Path("models/Qwen4-35B-A3B-Balanced.strata")
        gpus = [{"index": 1, "vram_mb": 16311, "vram_free_mb": 15000}]
        cfg = {"server": {"qwen4_vram_reserve_mb": 768, "qwen4_ple": "q4", "qwen4_kv": "k8v4"}}
        args = strata_engine.launch_args(cfg, model, True, gpus, displays={1})
        joined = " ".join(args)
        self.assertIn("--set vram-reserve=768", joined)
        self.assertNotIn("vram-reserve-mib", joined)
        self.assertEqual(args[args.index("--ple") + 1], "q4")
        self.assertEqual(args[args.index("--kv") + 1], "k8v4")

    def test_sync_run_defaults_maps_thinking_and_filters_sampling(self):
        import json as _json
        import tempfile as _tempfile
        cfg = {
            "server": {"enable_thinking": True, "reasoning_budget": 4096},
            "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
        }
        with _tempfile.TemporaryDirectory() as td:
            with mock.patch.object(strata_engine, "HOME_DIR", Path(td)):
                out = strata_engine.sync_run_defaults(cfg)
                data = _json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(data["reasoning_budget_tokens"], 4096)
                self.assertEqual(data["anthropic_thinking"], "on_request")
                self.assertEqual(data["sampling"], {"temperature": 0.7, "top_p": 0.8, "top_k": 20})

                cfg["server"]["enable_thinking"] = False
                out = strata_engine.sync_run_defaults(cfg)
                data_off = _json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(data_off["reasoning_budget_tokens"], 0)

    def test_runtime_running_detects_handed_over_strata_processes(self):
        home = strata_engine.HOME_DIR
        active = mock.Mock(stdout="\n".join([
            f"{home}\\Local\\Strata\\components\\control\\0.1.78\\python\\python.exe -m strata_control.runtime --host x",
            f"{home}\\Local\\Strata\\components\\shapes\\q4_lite\\strata.exe --serve --pack p",
        ]))
        unrelated = mock.Mock(stdout="python.exe manager.py\npython.exe worker.py\n")
        with mock.patch.object(strata_engine.os, "name", "nt"):
            with mock.patch("subprocess.run", return_value=active):
                self.assertTrue(strata_engine.runtime_running())
            with mock.patch("subprocess.run", return_value=unrelated):
                self.assertFalse(strata_engine.runtime_running())

    def test_flash_next_launch_args_apply_dflash2_adaptive_and_gpu_modes(self):
        model = Path("models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
        # Qwen4-specific server.qwen4_multi_gpu='off' must not force Flash-Next onto single GPU when gpu.multi_gpu is unset.
        cfg_2gpu = {"server": {"ctx_size": 131072, "qwen4_multi_gpu": "off"}}
        args_2gpu = strata_engine.launch_args(cfg_2gpu, model, False, GPUS, displays={1})
        joined_2gpu = " ".join(args_2gpu)
        self.assertEqual(args_2gpu[args_2gpu.index("--drafting") + 1], "dflash2")
        self.assertEqual(args_2gpu[args_2gpu.index("--kv") + 1], "int8")
        self.assertEqual(args_2gpu[args_2gpu.index("--gpu-roles") + 1], "1=main,0=helper")
        self.assertIn("--set kv-resident=32768", joined_2gpu)
        self.assertIn("--set adapt-every=1", joined_2gpu)
        self.assertIn("--set adapt-swaps=80", joined_2gpu)
        self.assertIn("--set adapt-decay=0.97", joined_2gpu)
        self.assertIn(f"--set vram-reserve-mib={strata_engine.QWEN4_DISPLAY_RESERVE_MIB}", joined_2gpu)
        self.assertNotIn("adapt-async=1", joined_2gpu)

        cfg_1gpu = {"server": {"ctx_size": 65536}, "gpu": {"multi_gpu": "off"}}
        args_1gpu = strata_engine.launch_args(cfg_1gpu, model, False, GPUS, displays={1})
        joined_1gpu = " ".join(args_1gpu)
        self.assertEqual(args_1gpu[args_1gpu.index("--gpu-roles") + 1], "1=main,0=off")
        self.assertIn("--set adapt-async=1", joined_1gpu)


if __name__ == "__main__":
    unittest.main()
