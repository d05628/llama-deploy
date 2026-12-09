"""Strata (github.com/Niko1221/Strata, MIT) as an alternative engine for Qwen3.8 Flash-Next.

Measured on RTX 5060 Ti + RTX 3060 Ti (PCIe 3.0 x4), Flash-Next IQ3_XXS, 64K context:
llama.cpp 24.2 t/s decode / 227 t/s prefill, Strata 56.6 / 491. Strata's helper card owns a
share of the experts and computes them in place, so only small activations cross the slow
slot, and its MTP drafting is tuned for this model.

Everything Strata writes stays under engines/: the launcher runs with APPDATA and LOCALAPPDATA
pointed at engines/strata-home, and prepared packs and the draft layer go to models/strata.
The model files themselves are used where they are.
"""
import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

BASE_DIR = Path(__file__).resolve().parent
CONTROL_DIR = BASE_DIR / "engines" / "strata"
HOME_DIR = BASE_DIR / "engines" / "strata-home"
INSTALL_DIR = BASE_DIR / "engines" / "strata-install"
DOWNLOAD_DIR = BASE_DIR / "engines" / "strata-dl"
DATA_DIR = BASE_DIR / "models" / "strata"

# Pinned so the archive is checked against a hash in this repository, not one fetched beside it.
RELEASE = "v0.2.6"
CONTROL_ZIP = "strata-control-0.1.51-windows-x86_64.zip"
CONTROL_SHA256 = "9efdd6139e0eaab90fc4d8e431ac149ccda5aa3e4ca7e27549489699425094f5"
DEFAULT_CONTEXT = 65536
# A helper card needs room for its expert share beyond Strata's own 512 MiB allowance.
HELPER_MIN_FREE_MB = 2048
# Main-card memory kept free when that card also drives a display (Strata's own default is 700).
DISPLAY_RESERVE_MIB = 1536


def available() -> bool:
    """Only the Windows terminal archive is pinned and tested here."""
    return os.name == "nt"


def installed() -> bool:
    return (CONTROL_DIR / "strata.py").exists() and (CONTROL_DIR / "python" / "python.exe").exists()


def environment(cfg: dict) -> dict:
    env = os.environ.copy()
    env.update(APPDATA=str(HOME_DIR / "Roaming"), LOCALAPPDATA=str(HOME_DIR / "Local"),
               STRATA_INSTALL_DIR=str(INSTALL_DIR), STRATA_NO_PROMPT="1",
               PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    for key in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(key, None)
    mirror = str((cfg.get("download") or {}).get("hf_mirror") or "").strip().rstrip("/")
    if mirror:
        env["HF_ENDPOINT"] = mirror
    return env


def command(*args) -> list:
    return [str(CONTROL_DIR / "python" / "python.exe"), str(CONTROL_DIR / "strata.py"), *map(str, args)]


def install(cfg: dict, say=print) -> None:
    """Fetch the pinned terminal archive, check its SHA-256 and unpack it into engines/strata."""
    if not available():
        raise RuntimeError("Strata 目前只在 Windows 上接入；其他系统请使用 llama.cpp 引擎")
    if installed():
        return
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    archive = DOWNLOAD_DIR / CONTROL_ZIP
    if not archive.exists() or _sha256(archive) != CONTROL_SHA256:
        say(f"正在下载 Strata {RELEASE}（约 70MB）...")
        part = archive.with_suffix(".part")
        url = f"https://github.com/Niko1221/Strata/releases/download/{RELEASE}/{CONTROL_ZIP}"
        for candidate in github_urls(cfg, url):
            try:
                with urllib.request.urlopen(candidate, timeout=120) as resp, open(part, "wb") as out:
                    shutil.copyfileobj(resp, out, 1 << 20)
            except OSError as exc:
                say(f"⚠️ 下载失败（{exc}），换下一个地址")
                continue
            if _sha256(part) == CONTROL_SHA256:
                break
            say("⚠️ 下载内容的 SHA-256 不符，换下一个地址")
        os.replace(part, archive)
    if _sha256(archive) != CONTROL_SHA256:
        archive.unlink(missing_ok=True)
        raise RuntimeError("Strata 安装包的 SHA-256 与固定值不符，已删除；请检查网络或镜像后重试")
    staging = CONTROL_DIR.with_name(CONTROL_DIR.name + ".new")
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(staging)
    shutil.rmtree(CONTROL_DIR, ignore_errors=True)
    os.replace(staging, CONTROL_DIR)
    say("Strata 已安装；首次启动会再下载引擎（约 580MB）和草稿层（约 5GB）")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main_gpu(gpus: list):
    """The biggest card; free memory only breaks ties. Picking by free memory alone made the 8GB card
    main whenever the 16GB one was briefly busy (another server still unloading)."""
    usable = [g for g in gpus if g.get("index") is not None]
    return max(usable, key=lambda g: (g.get("vram_mb", 0), g.get("vram_free_mb", 0))) if usable else None


def gpu_roles(gpus: list) -> str:
    """Main = the biggest card, helpers = the others that have room (nvidia-smi numbering)."""
    usable = [g for g in gpus if g.get("index") is not None]
    if len(usable) < 2:
        return ""
    main = main_gpu(usable)
    roles = [f"{main['index']}=main"]
    for g in usable:
        if g is not main:
            role = "helper" if g.get("vram_free_mb", 0) >= HELPER_MIN_FREE_MB else "off"
            roles.append(f"{g['index']}={role}")
    return ",".join(roles)


QWEN4_GGUF_QUANTS = (
    "ud-iq3_xxs",
    "ud-iq4_xs",
    "ud-q4_k_xl",
    "ud-q5_k_xl",
    "ud-q6_k_xl",
    "ud-q8_k_xl",
)
QWEN4_NATIVE_TIERS = ("compact", "balanced", "ultra")
QWEN4_IQ4_SHARDS = frozenset(
    f"qwen4-35b-a3b-ud-iq4_xs-{shard:05d}-of-00002.gguf" for shard in (1, 2)
)
QWEN4_GGUF_PLE_SHARED = {
    "ud-iq3_xxs": "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    "ud-iq4_xs": "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    "ud-q4_k_xl": "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    "ud-q5_k_xl": "Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf",
    "ud-q6_k_xl": "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
    "ud-q8_k_xl": "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
}
QWEN4_DISPLAY_RESERVE_MIB = 1280
QWEN4_DEFAULT_CONV_CACHE_MIB = 4096
QWEN4_DEFAULT_MULTI_GPU = "off"


def qwen4_gguf_quant(model: Path) -> str:
    low = model.name.lower()
    for quant in QWEN4_GGUF_QUANTS:
        for shard in (1, 2):
            if low == f"qwen4-35b-a3b-{quant}-{shard:05d}-of-00002.gguf":
                return quant
    return ""


def is_qwen4_iq4(model: Path) -> bool:
    return model.name.lower() in QWEN4_IQ4_SHARDS


def is_qwen4_gguf(model: Path) -> bool:
    return bool(qwen4_gguf_quant(model))


def is_qwen4_native(model: Path) -> bool:
    low = model.name.lower()
    return any(low == f"qwen4-35b-a3b-{tier}.strata" for tier in QWEN4_NATIVE_TIERS)


def is_qwen38_flash_next(model: Path) -> bool:
    low = model.name.lower()
    return "flash-next" in low or "flash_next" in low


def qwen4_build(model: Path) -> str:
    if quant := qwen4_gguf_quant(model):
        return quant
    low = model.name.lower()
    for tier in QWEN4_NATIVE_TIERS:
        if low == f"qwen4-35b-a3b-{tier}.strata":
            return tier
    return ""


def qwen4_prepared(model: Path) -> bool:
    """Whether the Qwen4 build already has its prepared tokenizer/pack artifacts under DATA_DIR."""
    build = qwen4_build(model)
    if not build:
        return True
    pack_dir = DATA_DIR / "packs" / f"qwen4-35b-a3b-{build}"
    if not (pack_dir / "tokenizer" / "vocab.json").is_file():
        return False
    if is_qwen4_gguf(model):
        return (pack_dir / "native_experts.txt").is_file()
    return True


def sync_run_defaults(cfg: dict, agent: bool = False) -> Path:
    """Sync server thinking budget & sampling defaults from config.jsonc into Strata's run-defaults.json."""
    sc = cfg.get("server") or {}
    sp = cfg.get("sampling") or {}
    defaults_path = HOME_DIR / "Roaming" / "Strata" / "run-defaults.json"
    defaults_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    try:
        if defaults_path.is_file():
            loaded = json.loads(defaults_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                data = loaded
    except (OSError, ValueError):
        data = {}

    enable_thinking = bool(sc.get("enable_thinking", False))
    try:
        raw_budget = int(sc.get("reasoning_budget", 0) or 0)
    except (TypeError, ValueError):
        raw_budget = 0
    if not enable_thinking or raw_budget <= 0:
        budget = 0
    elif agent and raw_budget < 4096:
        budget = 8192
    else:
        budget = raw_budget
    data["reasoning_budget_tokens"] = budget
    data["fit_max_tokens"] = True
    data["anthropic_thinking"] = "on_request"
    data["undeclared_tool_calls"] = "call"

    sampling = {}
    if sp.get("temperature") is not None:
        try:
            temp = float(sp["temperature"])
            if temp >= 0:
                sampling["temperature"] = temp
        except (TypeError, ValueError):
            pass
    if sp.get("top_p") is not None:
        try:
            top_p = float(sp["top_p"])
            if 0 < top_p <= 1:
                sampling["top_p"] = top_p
        except (TypeError, ValueError):
            pass
    if sp.get("top_k") is not None:
        try:
            top_k = int(sp["top_k"])
            if top_k >= 1:
                sampling["top_k"] = min(top_k, 64)
        except (TypeError, ValueError):
            pass
    if sampling:
        data["sampling"] = sampling

    defaults_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return defaults_path


def _qwen4_gpu_roles(gpus: list, mode: str) -> str:
    usable = [g for g in gpus if g.get("index") is not None]
    if len(usable) < 2:
        return ""
    resolved = QWEN4_DEFAULT_MULTI_GPU if mode == "auto" else mode
    if resolved == "on":
        return gpu_roles(usable)
    main = main_gpu(usable)
    roles = [f"{main['index']}=main"]
    for g in usable:
        if g is not main:
            roles.append(f"{g['index']}=off")
    return ",".join(roles)


def prepare_qwen4(cfg: dict) -> int:
    """Use the active terminal's own installer and verified download/preparation chain."""
    from run import MODELS_DIR, resolve_model
    mc = cfg.get("model", {})
    sc = cfg.get("server") or {}
    name = Path(mc.get("model_file", ""))
    build = qwen4_build(name)
    if not build:
        raise ValueError("请选择 Qwen4 的 Strata 档位")
    install(cfg)
    pointer = HOME_DIR / "Local/Strata/components/control/active.json"
    active = CONTROL_DIR
    if pointer.is_file():
        active = pointer.parent / json.loads(pointer.read_text(encoding="utf-8-sig"))["folder"]
    env = environment(cfg)
    env["STRATA_CONTROL_INSTALL"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    model = resolve_model(MODELS_DIR / name, mc)
    gguf = is_qwen4_gguf(name)
    draft = sc.get("qwen4_drafting", "auto")
    if draft == "mtp":
        draft = "on"
    ple = str(sc.get("qwen4_ple") or "q4").strip().lower()
    ple = "q8" if ple == "q8" else "q4"
    loop_mode = str(sc.get("qwen4_loop") or "off").strip().lower()
    options = ["--models-dir", MODELS_DIR, "--data-dir", DATA_DIR, "--no-start", "--yes",
               "--family", "qwen4-35b-a3b", "--model", build.upper() if gguf else build.title(), "--mtp", draft,
               "--vision", "yes"]
    if not gguf:
        options.extend(["--ple", ple])
    if loop_mode in ("on", "true", "1"):
        options.extend(["--loop", "on"])
    supplied = False
    if model:
        parent = model.parent
        ple_file = "Qwen4-35B-A3B-PLE-Q8_0.gguf" if ple == "q8" else "Qwen4-35B-A3B-PLE-Q4.gguf"
        if gguf:
            shared_ple = QWEN4_GGUF_PLE_SHARED.get(build, "")
            has_ple = (parent / shared_ple).is_file() or (
                shared_ple == "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
                and any(p.is_file() for p in parent.glob("Qwen4-35B-A3B-UD-*-00002-of-00002.gguf")
                        if any(q in p.name.lower() for q in ("iq3_xxs", "iq4_xs", "q4_k_xl")))
            )
            supplied = has_ple and all((parent / asset).is_file() for asset in ("mmproj-BF16.gguf", "mtp-rt/dense.bin"))
        else:
            required = [ple_file, "Qwen4-35B-A3B-Vision.strata", "Qwen4-35B-A3B-MTP.strata",
                        "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
                        "tokenizer/chat_template.jinja", "tokenizer/generation_config.json"]
            supplied = all((parent / asset).is_file() for asset in required)
    if supplied:
        options.extend(["--gguf-dir", model.parent])
    elif model:
        # Managed installs can download missing companions. Reuse existing weights
        # on the same volume via hard links, including the shared GGUF PLE shard.
        folder = MODELS_DIR / "qwen4-35b-a3b"
        folder.mkdir(exist_ok=True)
        ple_file = "Qwen4-35B-A3B-PLE-Q8_0.gguf" if ple == "q8" else "Qwen4-35B-A3B-PLE-Q4.gguf"
        companions = [model, *(model.with_name(n) for n in (ple_file,
                      "Qwen4-35B-A3B-Vision.strata", "Qwen4-35B-A3B-MTP.strata",
                      "Qwen4-35B-A3B-Loop.safetensors", "mmproj-BF16.gguf"))]
        shard2 = model.with_name(model.name.replace("00001-of-", "00002-of-"))
        if gguf:
            companions.append(shard2)
        for path in companions:
            dest = folder / path.name
            if path.is_file() and not dest.exists():
                dest.hardlink_to(path)
        if gguf and build in ("ud-iq3_xxs", "ud-iq4_xs", "ud-q4_k_xl"):
            shared_name = QWEN4_GGUF_PLE_SHARED[build]
            src_ple = shard2 if shard2.is_file() else next(
                (p for p in model.parent.glob("Qwen4-35B-A3B-UD-*-00002-of-00002.gguf")
                 if p.is_file() and any(q in p.name.lower() for q in ("iq3_xxs", "iq4_xs", "q4_k_xl"))),
                None,
            )
            if src_ple is not None:
                shared = folder / shared_name
                if not shared.exists():
                    shared.hardlink_to(src_ple)
    return subprocess.call([str(active / "python/python.exe"), str(active / "setup.py"),
                            *map(str, options)], env=env, cwd=active)


def launch_args(cfg: dict, model: Path, vision: bool, gpus: list, displays: set = None, agent: bool = False) -> list:
    sc = cfg.get("server") or {}
    build = qwen4_build(model)
    gguf = is_qwen4_gguf(model)
    default_context = 131072 if build else DEFAULT_CONTEXT
    try:
        context = int(sc.get("ctx_size") or 0) or default_context
    except (TypeError, ValueError):
        context = default_context
    # Strata's CPU image encoder crashes on a Ryzen 5600 (0xC0000005); the GPU one starts in ~3 s.
    vision_mode = ("cpu" if gguf else "gpu") if vision else "off"
    # The Qwen4 setup reads both GGUF shards from the supplied folder.
    args = ["launch", "--model-path", model.parent if gguf else model,
            "--data-dir", DATA_DIR, "--context", context,
            "--vision", vision_mode, "--tune", "skip", "--access", "local",
            "--port", int(sc.get("port") or 8080), "--no-tui", "--yes"]
    if build:
        draft = str(sc.get("qwen4_drafting") or "auto").strip().lower()
        args += ["--family", "qwen4-35b-a3b", "--model", build,
                 "--drafting", "mtp" if draft == "on" else draft]
        if not gguf:
            ple = str(sc.get("qwen4_ple") or "q4").strip().lower()
            args += ["--ple", "q8" if ple == "q8" else "q4"]
        kv = str(sc.get("qwen4_kv") or "auto").strip().lower()
        if kv == "auto":
            kv = "q4_0" if context > 262144 else "int8"
        if kv in ("int8", "q4_0", "k8v4", "fp16", "fp8"):
            args += ["--kv", kv]
        effort = str(sc.get("qwen4_effort") or "auto").strip().lower()
        if effort == "auto":
            effort = "high" if sc.get("enable_thinking") else "off"
        if effort in ("off", "low", "high", "xhigh"):
            args += ["--effort", effort]
        loop_mode = str(sc.get("qwen4_loop") or "").strip().lower()
        if loop_mode in ("on", "true", "1"):
            args += ["--loop", "on"]
        elif loop_mode in ("off", "false", "0"):
            args += ["--loop", "off"]
        raw_reserve = sc.get("qwen4_vram_reserve_mb")
        try:
            custom_reserve = int(raw_reserve) if raw_reserve is not None else None
        except (TypeError, ValueError):
            custom_reserve = None
        if not gguf and custom_reserve is not None and custom_reserve >= 0:
            args += ["--set", f"vram-reserve={custom_reserve}"]
        if gguf:
            args += ["--set", f"kv-resident={32768 if context >= 65536 else 'off'}"]
            raw_conv = sc.get("qwen4_conv_cache_mib")
            try:
                conv_mib = QWEN4_DEFAULT_CONV_CACHE_MIB if raw_conv is None else int(raw_conv)
            except (TypeError, ValueError):
                conv_mib = QWEN4_DEFAULT_CONV_CACHE_MIB
            if conv_mib >= 0:
                args += ["--set", f"conversation-cache-mib={conv_mib}"]
            cal_profile = model.parent / "expert-profile-40x256-calibrated.bin"
            if cal_profile.is_file():
                args += ["--set", f"expert-profile={cal_profile}"]
            # Verified via 256K A/B benchmarks on RTX 5060 Ti: faster adaptive swaps + spec=4 raise hit rate and tok/s.
            args += ["--set", "adapt-every=1", "--set", "adapt-swaps=80", "--set", "adapt-decay=0.97"]
            if draft in ("on", "mtp"):
                args += ["--set", "spec=4", "--set", "spec-min-p=0.5"]
            multi_mode = str(sc.get("qwen4_multi_gpu") or "auto").strip().lower()
            if roles := _qwen4_gpu_roles(gpus, multi_mode):
                args += ["--gpu-roles", roles]
            main = main_gpu(gpus)
            if custom_reserve is not None and custom_reserve >= 0:
                args += ["--set", f"vram-reserve-mib={custom_reserve}"]
            elif main is not None and main["index"] in (display_gpus() if displays is None else displays):
                args += ["--set", f"vram-reserve-mib={QWEN4_DISPLAY_RESERVE_MIB}"]
        return command(*args)
    if is_qwen38_flash_next(model):
        multi_mode = str((cfg.get("gpu") or {}).get("multi_gpu") or "auto").strip().lower()
        single_gpu = multi_mode == "off"
        args += ["--drafting", "dflash2", "--kv", "int8",
                 "--set", f"kv-resident={32768 if context >= 65536 else 'off'}",
                 "--set", f"conversation-cache-mib={QWEN4_DEFAULT_CONV_CACHE_MIB}",
                 "--set", "adapt-every=1", "--set", "adapt-swaps=80", "--set", "adapt-decay=0.97"]
        if single_gpu:
            args += ["--set", "adapt-async=1"]
            usable = [g for g in gpus if g.get("index") is not None]
            main_g = main_gpu(usable)
            if len(usable) >= 2 and main_g is not None:
                roles = ",".join([f"{main_g['index']}=main"] + [f"{g['index']}=off" for g in usable if g is not main_g])
                args += ["--gpu-roles", roles]
        else:
            roles = gpu_roles(gpus)
            if roles:
                args += ["--gpu-roles", roles]
        main = main_gpu(gpus)
        if main is not None and main["index"] in (display_gpus() if displays is None else displays):
            args += ["--set", f"vram-reserve-mib={QWEN4_DISPLAY_RESERVE_MIB}"]
        return command(*args)
    roles = gpu_roles(gpus)
    if roles:
        args += ["--gpu-roles", roles]
    main = main_gpu(gpus)
    if main is not None and main["index"] in (display_gpus() if displays is None else displays):
        # Strata leaves ~22 MiB free on the main card. When the desktop, a browser or remote desktop on
        # that card wants memory, Windows pages Strata's out: measured 74 -> 20 t/s with 1 GB taken,
        # 66 -> 58 t/s with this reserve.
        args += ["--set", f"vram-reserve-mib={DISPLAY_RESERVE_MIB}"]
    return command(*args)


def display_gpus() -> set:
    """nvidia-smi indexes of the cards that drive a display."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,display_active", "--format=csv,noheader"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        return set()
    found = set()
    for line in (r.stdout or "").splitlines():
        index, _, state = line.partition(",")
        if index.strip().isdigit() and state.strip().lower() == "enabled":
            found.add(int(index))
    return found


def status(port: int, timeout: float = 2.0) -> dict:
    """Strata's /health, or {} when nothing (or something other than Strata) answers on the port."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}
    if data.get("service") != "strata":
        return {}
    # Control 0.1.75.2 reports only its external image encoder in /health.
    # Native QAT handles images inside the engine. Check its actual run config.
    for tier in ("compact", "balanced", "ultra"):
        if data.get("model") == "qwen4-35b-a3b-" + tier and not data.get("images"):
            ctx = int(data.get("max_context") or 0)
            path = HOME_DIR / f"Local/Strata/launch/{tier}-{ctx // 1024}k.json"
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                args = saved["args"]
                data["images"] = (saved["model_name"] == data["model"] and "--vision" in args
                                  and Path(args[args.index("--vision") + 1]).is_file())
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                pass
    return data


def stop(cfg: dict, timeout: int = 240) -> str:
    if not installed():
        return ""
    r = subprocess.run(command("launch", "--stop"), env=environment(cfg), cwd=str(CONTROL_DIR),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return (r.stdout or r.stderr or "").strip()


RELEASE_FILES = "https://github.com/Niko1221/Strata/releases/latest/download/"
FEED_URL = RELEASE_FILES + "strata-feed.json"
FEED_UNREADABLE = "update feed could not be read"
FEED_DIR = BASE_DIR / "engines" / "strata-feed"


# Used only for Strata, whose feed is signed and whose archive hash is pinned: GitHub drops TLS
# connections from here for minutes at a time while gh-proxy keeps answering. llama.cpp downloads
# are not hash-checked, so this list must not leak into download.github_mirror.
FALLBACK_MIRRORS = ("https://gh-proxy.com",)


def github_urls(cfg: dict, url: str) -> list:
    """The configured mirror, GitHub itself, then the fallback mirrors."""
    mirror = str((cfg.get("download") or {}).get("github_mirror") or "").strip().rstrip("/")
    prefixes = ([mirror] if mirror else []) + [""] + list(FALLBACK_MIRRORS)
    return list(dict.fromkeys(f"{m}/{url}" if m else url for m in prefixes))


def feed_urls(cfg: dict) -> list:
    return github_urls(cfg, FEED_URL)


def _curl() -> str:
    """curl.exe speaks TLS through Windows (Schannel). On some networks most handshakes from Python's
    OpenSSL are cut off (SSL UNEXPECTED_EOF) while Schannel ones get through, and Strata downloads
    with Python, so the release files are fetched with curl and handed to Strata as a local feed."""
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe"
    return shutil.which("curl") or (str(system) if system.exists() else "")


def fetch_release_file(cfg: dict, name: str, dest: Path, sha256: str = "", say=print) -> bool:
    curl = _curl()
    if not curl:
        return False
    if sha256 and dest.exists() and _sha256(dest) == sha256:
        return True
    part = dest.with_name(dest.name + ".part")
    for url in github_urls(cfg, RELEASE_FILES + name):
        r = subprocess.run([curl, "-sSfL", "--retry", "5", "--retry-all-errors", "--retry-delay", "3",
                            "--connect-timeout", "20", "-o", str(part), url],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            continue
        if sha256 and _sha256(part) != sha256:
            say(f"⚠️ {name} 的 SHA-256 与更新源不符，换下一个地址")
            continue
        os.replace(part, dest)
        return True
    part.unlink(missing_ok=True)
    return False


def _check(cfg: dict, source) -> dict:
    r = subprocess.run(command("update", "--check", "--feed", source, "--output", "json"),
                       env=environment(cfg), cwd=str(CONTROL_DIR), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=90)
    return json.loads((r.stdout or "").strip().splitlines()[-1])


def stage_feed(cfg: dict, packages: bool = False, say=print):
    """Copy the signed feed into engines/strata-feed, and with packages=True the files the update needs.
    Strata still verifies the signature and every hash itself. None when the files cannot be fetched."""
    FEED_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("strata-feed.json", "strata-feed.json.sig"):
        (FEED_DIR / name).unlink(missing_ok=True)  # never fall back to a stale copy
        if not fetch_release_file(cfg, name, FEED_DIR / name, say=say):
            return None
    if not packages:
        return FEED_DIR
    try:
        plan = _check(cfg, FEED_DIR)
        feed = json.loads((FEED_DIR / "strata-feed.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    if not plan.get("ok", True):
        return None
    wanted = []
    engine = plan.get("engine") or {}
    offered, installed = engine.get("offered") or {}, engine.get("installed") or {}
    if offered.get("url") and offered.get("version") != installed.get("version"):
        wanted.append((offered["url"], offered.get("sha256", "")))
    control = plan.get("control") or {}
    if control.get("offered") and control.get("offered") != control.get("installed"):
        platform = (plan.get("hardware") or {}).get("platform") or "windows-x86_64"
        pkg = next((p for p in (feed.get("control") or {}).get("packages", []) if p.get("platform") == platform), None)
        if pkg:
            wanted.append((pkg["url"], pkg.get("sha256", "")))
    # The signed feed cannot be rewritten, and Strata rejects remote references
    # when its feed source is a local directory. Let it use the remote feed so
    # absolute references keep their original release tags.
    for ref, _ in wanted:
        parsed = urlsplit(ref)
        if parsed.scheme or parsed.netloc:
            say("更新源包含远程软件包，改用在线签名更新源")
            return None
        if ref != Path(ref).name or ref in (".", "..") or parsed.query or parsed.fragment:
            say(f"⚠️ 无法在本地暂存软件包引用 {ref!r}，改用在线签名更新源")
            return None
    for name, sha in wanted:
        say(f"正在下载 {name} ...")
        if not fetch_release_file(cfg, name, FEED_DIR / name, sha, say=say):
            say(f"⚠️ 无法下载 {name}")
            return None
    return FEED_DIR


def update(cfg: dict, attempts: int = 2, delay: float = 10, say=print) -> int:
    """Run `strata update` from a local copy of the feed, falling back to Strata's own download, and retry
    only when the feed could not be read (GitHub drops connections from here)."""
    import time
    rc = 1
    staged = stage_feed(cfg, packages=True, say=say)
    for url in ([str(staged)] if staged else []) + feed_urls(cfg):
        for attempt in range(1, attempts + 1):
            proc = subprocess.Popen(command("update", "--feed", url), env=environment(cfg), cwd=str(CONTROL_DIR),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            output = []
            for line in proc.stdout:
                output.append(line)
                say(line.rstrip())
            rc = proc.wait()
            if rc == 0 and staged:
                for leftover in list(FEED_DIR.glob("*.tar.gz")) + list(FEED_DIR.glob("*.zip")):
                    leftover.unlink(missing_ok=True)  # installed now; do not keep ~600MB around
            if rc == 0 or FEED_UNREADABLE not in "".join(output):
                return rc
            if attempt < attempts:
                say(f"⚠️ 读取更新源时网络中断，{delay:.0f} 秒后重试（{attempt}/{attempts}）")
                time.sleep(delay)
        say(f"⚠️ 无法通过 {url} 读取更新源")
    return rc


def update_check(cfg: dict) -> dict:
    """Installed and offered engine / control versions from Strata's signed update feed."""
    data = {"error": "无法读取 Strata 更新信息"}
    staged = stage_feed(cfg)
    for url in ([str(staged)] if staged else []) + feed_urls(cfg):
        try:
            data = _check(cfg, url)
        except Exception as exc:
            data = {"error": f"无法读取 Strata 更新信息: {exc}"}
            continue
        if data.get("ok", True):
            break
    if "error" in data and "engine" not in data:
        return {"error": str(data["error"])}
    if not data.get("ok", True):
        return {"error": str(data.get("error") or "Strata 更新检查失败")}
    engine, control = data.get("engine") or {}, data.get("control") or {}
    info = {"engine": (engine.get("installed") or {}).get("version"),
            "engine_offered": (engine.get("offered") or {}).get("version"),
            "engine_variant": (engine.get("installed") or {}).get("variant"),
            "control": control.get("installed"), "control_offered": control.get("offered")}
    q4 = next((item for item in data.get("shape_engines", []) if item.get("shape") == "q4_lite"), {})
    info.update(qwen4_engine=q4.get("installed"), qwen4_offered=q4.get("offered"))
    info["update_available"] = any(
        offered and offered != current for current, offered in
        ((info["engine"], info["engine_offered"]), (info["control"], info["control_offered"]),
         (info["qwen4_engine"], info["qwen4_offered"])))
    return info


def launcher_running(pid: int) -> bool:
    """The `strata launch` process stays alive while it downloads, prepares and loads, then exits once serving."""
    if not pid:
        return False
    if os.name == "nt":
        # Check the command line, not just "python": a reused PID must never make stop() kill another program.
        query = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"
        try:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command", query],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return str(CONTROL_DIR / "strata.py").lower() in (r.stdout or "").lower()
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def runtime_running() -> bool:
    """Detect active Strata runtime/server processes even after strata.py launcher handover exits."""
    if os.name != "nt":
        return False
    ps = shutil.which("pwsh") or "powershell"
    script = (
        "Get-CimInstance Win32_Process "
        "-Filter \"Name='python.exe' OR Name='strata.exe' OR Name='strata-q4-lite.exe'\" | "
        "ForEach-Object { $_.CommandLine }"
    )
    try:
        r = subprocess.run(
            [ps, "-NoProfile", "-Command", script],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    home_marker = str(HOME_DIR).lower()
    markers = ("strata_control.runtime", "serve.server", "--serve")
    for line in (r.stdout or "").splitlines():
        low = line.lower()
        if home_marker in low and any(m in low for m in markers):
            return True
    return False


if __name__ == "__main__":
    # python strata_engine.py update  (the web manager's upgrade button runs this)
    import sys
    if sys.argv[1:] not in (["update"], ["prepare-qwen4"]):
        sys.exit("用法: python strata_engine.py update | prepare-qwen4")
    from run import CONFIG_FILE, parse_jsonc
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True, errors="replace")
    action = prepare_qwen4 if sys.argv[1] == "prepare-qwen4" else update
    sys.exit(action(parse_jsonc(CONFIG_FILE) or {}))
