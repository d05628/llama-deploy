#!/usr/bin/env python3
"""
llama-deploy 智能管理器
启动 Web UI，支持搜索模型、编辑配置、一键部署

用法：python manager.py [--port 9090]
"""

# ============================================================
#  Windows UTF-8 修复（必须在最前面）
# ============================================================
import sys
import io
import os

if sys.platform == "win32":
    try:
        os.system("chcp 65001 >nul 2>&1")
    except Exception:
        pass
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

import hmac
import http.server
import ipaddress
import json
import csv
import platform
import secrets
import re
import signal
import shutil
import socket
import subprocess
import threading
import time
import unicodedata

import agents
import engines
import smart_download
import strata_engine
import multi_gpu
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

# ============================================================
#  常量
# ============================================================

VERSION = "1.7.0"
BASE_DIR = Path(__file__).parent.resolve()
CONFIG_FILE = BASE_DIR / "config.jsonc"
PID_FILE = BASE_DIR / ".llama-server.pid"
COMPAT_PID_FILE = BASE_DIR / ".compat-server.pid"
COMPAT_LOG_FILE = BASE_DIR / ".compat-server.log"
LLAMA_DIR = BASE_DIR / "llama.cpp"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_PORT = 9090
LLAMA_VERSION_CACHE = {"key": None, "value": None, "ts": 0.0}
LLAMA_PREVIOUS_DIR = BASE_DIR / "llama.cpp.previous"
ENGINE_INFO_NAME = ".llama-deploy.json"   # deploy.py 安装时写入的包信息
LATEST_LLAMA_CACHE = {"value": None, "ts": 0.0}

# 管理器可以启动/停止进程、改配置、删模型，因此每次启动生成一枚会话令牌，
# 只随页面本体下发。同源脚本读得到，其它站点的脚本读不到，以此挡住 CSRF。
SESSION_TOKEN = secrets.token_urlsafe(32)
SERVER_HOST = "127.0.0.1"

# ============================================================
#  JSONC 解析器
# ============================================================

def parse_jsonc(filepath: Path) -> dict:
    if not filepath.exists():
        return {}
    text = filepath.read_text(encoding="utf-8")
    text = re.sub(r'(?<!:)//.*', '', text)
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
    text = re.sub(r',\s*([}\]])', r'\1', text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def save_config(config: dict):
    comments = {
        "model": "模型配置",
        "download": "下载配置（镜像加速）",
        "server": "服务器配置",
        "compat": "兼容网关（Ollama / Claude Code / OpenAI）",
        "gpu": "GPU 配置",
        "sampling": "采样参数",
        "performance": "性能优化",
        "build": "编译配置",
        "ui": "界面配置",
    }
    lines = ["{"]
    sections = list(config.items())
    for i, (key, value) in enumerate(sections):
        if key in comments:
            lines.append(f'  // --- {comments[key]} ---')
        val_str = json.dumps(value, ensure_ascii=False, indent=4)
        val_str = val_str.replace("\n", "\n  ")
        comma = "," if i < len(sections) - 1 else ""
        lines.append(f'  "{key}": {val_str}{comma}')
    lines.append("}")
    CONFIG_FILE.write_text("\n".join(lines), encoding="utf-8")


def default_config():
    """返回默认配置字典。字段需与 run.py runtime() 的读取逻辑保持一致。"""
    return {
        "model": {
            "repo_id": "",
            "model_file": "",
            "mmproj_file": "",
            "mmproj_use_xet": True,
            "mmproj_map": {},
            "mmproj_bindings": {},
        },
        "engine": {"provider": "auto", "directory": ""},
        "download": {
            "hf_mirror": "https://hf-mirror.com",
            "github_mirror": "",
            "timeout": 300,
            "retries": 3,
            "connections": 8,
            "segment_mb": 32,
            "reuse_local": True,
            "verify_sha256": True,
        },
        "server": {
            "host": "0.0.0.0",
            "port": 8080,
            "engine": "llama.cpp",
            "qwen4_drafting": "auto",
            "qwen4_effort": "auto",
            "qwen4_kv": "auto",
            "qwen4_ple": "q4",
            "qwen4_loop": "off",
            "qwen4_multi_gpu": "auto",
            "threads": 0,         # 0 = run.py 自动计算（物理核数）
            "ctx_size": 0,
            "enable_thinking": False,
            "reasoning_budget": 512,
        },
        "compat": {
            "enabled": True,
            "host": "0.0.0.0",
            "port": 11434,
            "upstream_url": "http://127.0.0.1:8080",
            "model_alias": "llama-deploy-local",
            "api_key": "local-no-key-needed",
            "claude_tool_mode": "repair",
            "request_timeout": 600,
        },
        "gpu": {
            "backend": "auto",
            "gpu_layers": -1,
            "flash_attention": True,
            "multi_gpu": "auto",
            "main_gpu": "auto",
            "split_mode": "layer",
            "tensor_split": "",
            "reserve_mb": 1024,
        },
        "sampling": {
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.8,
            "presence_penalty": 1.5,
            "max_tokens": 2048,
        },
        "performance": {
            "profile": "auto",
            "parallel": 1,
            "threads_batch": 0,   # 0 = run.py 自动计算（逻辑核数）
            "batch_size": 0,
            "ubatch_size": 0,
            "fit_target_mb": 0,
            "priority": 2,
            "priority_batch": 2,
            "cache_reuse": 512,
            "auto_gpu_layers": True,
            "cache_type_k": "auto",
            "cache_type_v": "auto",
            "spec_type": "off",
            "spec_draft_n_max": 2,
            "min_ctx_size": 8192,
            "spec_draft_ngl": "auto",
            "allow_experimental_mtp": False,
            "kv_unified": True,
            "ctx_checkpoints": 32,
            "cpu_moe": False,
            "n_cpu_moe": 0,
            "qwen38_preset": "off",
            "qwen38_moe_cache_mib": 0,
        },
        "build": {"use_openblas": True, "jobs": 0},
        "ui": {"language": "zh", "verbose": True},
    }


def process_name(pid: int) -> str:
    """返回该 PID 的进程名（取不到时返回空字符串）。"""
    try:
        if platform.system() == "Windows":
            r = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
                capture_output=True, encoding="utf-8", errors="replace", timeout=5,
            )
            if r.returncode != 0 or not (r.stdout or "").strip():
                return ""
            row = next(csv.reader(io.StringIO(r.stdout.strip())), [])
            return (row[0] if row else "").strip('"')
        r = subprocess.run(
            ["ps", "-p", str(pid), "-o", "comm="],
            capture_output=True, encoding="utf-8", errors="replace", timeout=5,
        )
        return (r.stdout or "").strip()
    except Exception:
        return ""


def pid_running(pid: int, expect: str = "") -> bool:
    """PID 是否存活。给了 expect 就同时核对进程名。

    PID 会被系统回收复用。只判断"存在这个 PID"就去 taskkill /F，
    在 PID 文件过期时会误杀一个毫不相干的进程。
    """
    if pid <= 0:
        return False
    name = process_name(pid)
    if not name:
        # 取不到进程名（权限不足等），退回到仅判断存活
        try:
            if platform.system() == "Windows":
                return False
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except Exception:
            return False
    return expect.lower() in name.lower() if expect else True


def running_llama_processes() -> list:
    names = []
    try:
        if platform.system() == "Windows":
            result = subprocess.run(
                ["tasklist", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            for row in csv.reader((result.stdout or "").splitlines()):
                name = row[0].strip() if row else ""
                if re.fullmatch(r"(?:llama(?:-[\w-]+)?|ggml-rpc-server|rpc-server|server|main)\.exe", name, re.I):
                    names.append(name)
        else:
            result = subprocess.run(
                ["ps", "-eo", "comm="],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            for line in (result.stdout or "").splitlines():
                name = Path(line.strip()).name
                if re.fullmatch(r"llama(?:-[\w-]+)?|ggml-rpc-server|rpc-server|server|main", name, re.I):
                    names.append(name)
    except Exception:
        return []
    return sorted(set(names), key=str.lower)


def get_lan_ips() -> list:
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.append(ip)
        finally:
            s.close()
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    def score(ip: str):
        try:
            addr = ipaddress.ip_address(ip)
            parts = [int(x) for x in ip.split(".")]
            if parts[0] == 192 and parts[1] == 168:
                return (0, ip)
            if parts[0] == 10:
                return (1, ip)
            if parts[0] == 172 and 16 <= parts[1] <= 31:
                return (2, ip)
            if parts[0] == 198 and parts[1] == 18:
                return (8, ip)
            if addr.is_private:
                return (3, ip)
        except Exception:
            pass
        return (9, ip)

    return sorted(ips, key=score) if ips else ["127.0.0.1"]


def ensure_compat_config(cfg: dict) -> dict:
    sc = cfg.setdefault("server", {})
    cc = cfg.setdefault("compat", {})
    cc.setdefault("enabled", True)
    cc.setdefault("host", "0.0.0.0")
    cc.setdefault("port", 11434)
    cc.setdefault("upstream_url", f"http://127.0.0.1:{sc.get('port', 8080)}")
    cc.setdefault("model_alias", "llama-deploy-local")
    cc.setdefault("api_key", "local-no-key-needed")
    cc.setdefault("claude_tool_mode", "repair")
    cc.setdefault("request_timeout", 600)
    return cc


def model_tokens(name: str) -> set:
    ignore = {
        "gguf", "mmproj", "model", "vision", "projector", "f16", "bf16", "f32",
        "q2", "q3", "q4", "q5", "q6", "q8", "iq2", "iq3", "iq4", "k", "m",
        "s", "l", "xl", "it", "instruct", "chat", "ud",
    }
    return {w for w in re.findall(r"[a-z0-9]+", name.lower()) if len(w) > 1 and w not in ignore}


def local_model_name(remote_name: str) -> str:
    """将仓库内相对路径规范化为本地文件名，同时保留原路径供下载使用。"""
    return str(remote_name or "").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def paired_mmproj_name(model_file: str, mmproj_file: str) -> str:
    """生成一眼可识别、复制到其他设备后仍可自动匹配的视觉模型名。"""
    model_name = local_model_name(model_file)
    mmproj_name = local_model_name(mmproj_file)
    if not model_name or not mmproj_name:
        return mmproj_name
    model_stem = re.sub(
        r"-\d{5}-of-\d{5}$", "", Path(model_name).stem, flags=re.I
    )
    if mmproj_name.lower().startswith((model_stem + ".mmproj").lower()):
        return mmproj_name
    variants = re.findall(
        r"(?:^|[-_.])(bf16|f16|f32|q[2-8](?:_[0-9a-z]+)?|iq[1-4](?:_[0-9a-z]+)?)(?=$|[-_.])",
        Path(mmproj_name).stem,
        flags=re.I,
    )
    suffix = "-" + variants[-1].lower() if variants else ""
    return f"{model_stem}.mmproj{suffix}.gguf"


def ensure_paired_mmproj_alias(model_file: str, mmproj_file: str) -> str:
    """为已存在的视觉模型创建配对别名；优先硬链接，不额外占用模型空间。"""
    source_name = local_model_name(mmproj_file)
    paired_name = paired_mmproj_name(model_file, source_name)
    if not source_name or paired_name == source_name:
        return source_name
    vision_dir = MODELS_DIR / "vision"
    source = next(
        (p for p in vision_dir.rglob("*.gguf") if p.name.casefold() == source_name.casefold()),
        None,
    ) if vision_dir.exists() else None
    target = vision_dir / paired_name
    if source and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(str(source), str(target))
        except OSError:
            shutil.copy2(source, target)
    return paired_name if target.exists() else source_name


# llama.cpp 支持的全部量化类型，外加 Unsloth 动态量化的 XL/L/M 变体。
# 顺序无关：detect_quant 按名字长度从长到短匹配，避免 F16 抢在 BF16 前面、
# Q4_K 抢在 Q4_K_M 前面这类误判。
QUANT_TYPES = (
    "F32", "F16", "BF16", "MXFP4_MOE", "MXFP4",
    "Q8_K_XL", "Q8_K_L", "Q8_0",
    "Q6_K_XL", "Q6_K_L", "Q6_K_M", "Q6_K",
    "Q5_K_XL", "Q5_K_M", "Q5_K_S", "Q5_K", "Q5_1", "Q5_0",
    "Q4_K_XL", "Q4_K_M", "Q4_K_S", "Q4_K", "Q4_1", "Q4_0",
    "Q3_K_XL", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q3_K",
    "Q2_K_XL", "Q2_K_S", "Q2_K", "Q2_0", "Q1_0",
    "IQ4_XS", "IQ4_NL",
    "IQ3_XXS", "IQ3_XS", "IQ3_M", "IQ3_S",
    "IQ2_XXS", "IQ2_XS", "IQ2_M", "IQ2_S",
    "IQ1_M", "IQ1_S",
    "TQ2_0", "TQ1_0", "PQ2_0", "PTQ1_0",
)

_QUANT_BY_LENGTH = tuple(sorted(QUANT_TYPES, key=len, reverse=True))


def detect_quant(filename: str) -> str:
    """从 GGUF 文件名解析量化类型，解析不出时返回 "unknown"。

    必须按长度从长到短匹配："mmproj-BF16.gguf" 里同时含有 "BF16" 和 "F16"，
    短的先匹配就会把 BF16 误标成 F16。

    视觉模块的配对命名会把主模型的量化写进文件名
    （如 "Qwen3.8-27B-UD-Q4_K_M-mmproj-BF16.gguf"），只取 "mmproj" 之后的部分，
    否则会把视觉模块标成主模型的量化。
    """
    low = str(filename or "").lower()
    if "mmproj" in low:
        low = low.rsplit("mmproj", 1)[1]
    for quant in _QUANT_BY_LENGTH:
        if quant.lower() in low:
            return quant
    return "unknown"


def safe_model_name(filename: str) -> bool:
    """文件名是否可以安全地当作 models/ 下的一个文件来处理。

    除了路径分隔符和 ..，还要挡掉 glob 元字符：这些函数里用 rglob 查找时，
    "*.gguf" 会被当成通配符匹配到任意模型。
    """
    name = str(filename or "")
    if not name or name in (".", ".."):
        return False
    if any(sep in name for sep in ("/", "\\", "\0")) or ".." in name:
        return False
    if any(ch in name for ch in "*?[]"):
        return False
    return name == Path(name).name


def model_family(name: str) -> str:
    text = str(name or "").lower().replace("_", "-")
    patterns = (
        (r"qwen-?(\d+(?:[.-]\d+)?)", "qwen"),
        (r"gemma-?(\d+(?:[.-]\d+)?)", "gemma"),
        (r"llama-?(\d+(?:[.-]\d+)?)", "llama"),
        (r"minicpm-?v?-?(\d+(?:[.-]\d+)?)?", "minicpm"),
        (r"internvl-?(\d+(?:[.-]\d+)?)?", "internvl"),
        (r"glm-?(\d+(?:[.-]\d+)?)?", "glm"),
        (r"pixtral", "pixtral"),
        (r"mistral", "mistral"),
        (r"phi-?(\d+(?:[.-]\d+)?)?", "phi"),
    )
    for pattern, prefix in patterns:
        match = re.search(pattern, text)
        if match:
            version = (match.group(1) if match.lastindex else "") or ""
            return prefix + version.replace("-", ".")
    return ""


def mmproj_match_score(model_file: str, mmproj_file: str) -> int:
    model_family_name = model_family(model_file)
    mmproj_family_name = model_family(mmproj_file)
    if model_family_name and mmproj_family_name and model_family_name != mmproj_family_name:
        return -1
    model = model_tokens(model_file)
    mmproj = model_tokens(mmproj_file)
    overlap = model & mmproj
    score = sum(max(2, len(token)) for token in overlap)
    if model_family_name and model_family_name == mmproj_family_name:
        score += 100
    return score


def mmproj_matches_model(model_file: str, mmproj_file: str) -> bool:
    return mmproj_match_score(model_file, mmproj_file) > 0


def find_matching_mmproj(model_file: str, preferred: str = "") -> str:
    vision_dir = MODELS_DIR / "vision"
    if not model_file or not vision_dir.exists():
        return ""
    preferred_name = local_model_name(preferred)
    if preferred_name:
        for candidate in vision_dir.rglob(preferred_name):
            if candidate.is_file() and candidate.stat().st_size > 1000:
                return candidate.name
    matches = []
    for cand in vision_dir.rglob("*.gguf"):
        if "mmproj" not in cand.name.lower():
            continue
        score = mmproj_match_score(model_file, cand.name)
        if score > 0:
            quality = 2 if re.search(r"(?:^|[-_.])(bf16|f16)(?:[-_.]|$)", cand.name, re.I) else 1
            matches.append((score, quality, cand.stat().st_size, cand.name))
    if not matches:
        return ""
    matches.sort(reverse=True)
    return matches[0][3]


# ============================================================
#  系统信息
# ============================================================

def get_system_info() -> dict:
    ram_gb = 0.0
    avail_gb = 0.0
    try:
        if platform.system() == "Windows":
            import ctypes
            class MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMSTAT()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_gb = stat.ullTotalPhys / (1024 ** 3)
            avail_gb = stat.ullAvailPhys / (1024 ** 3)
        elif platform.system() == "Darwin":
            total = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=5
            )
            if total.returncode == 0 and total.stdout.strip().isdigit():
                ram_gb = int(total.stdout.strip()) / (1024 ** 3)

            vm_stat = subprocess.run(
                ["vm_stat"],
                capture_output=True, text=True, timeout=5
            )
            if vm_stat.returncode == 0:
                page_size = 4096
                m = re.search(r"page size of (\d+) bytes", vm_stat.stdout)
                if m:
                    page_size = int(m.group(1))

                pages = {}
                for line in vm_stat.stdout.splitlines():
                    if ":" not in line:
                        continue
                    key, value = line.split(":", 1)
                    value = value.strip().rstrip(".").replace(".", "")
                    if value.isdigit():
                        pages[key.strip()] = int(value)

                avail_pages = (
                    pages.get("Pages free", 0) +
                    pages.get("Pages inactive", 0) +
                    pages.get("Pages speculative", 0)
                )
                avail_gb = avail_pages * page_size / (1024 ** 3)
        else:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal"):
                        ram_gb = int(line.split()[1]) / (1024 ** 2)
                    if line.startswith("MemAvailable"):
                        avail_gb = int(line.split()[1]) / (1024 ** 2)
    except Exception:
        pass

    try:
        st = os.statvfs(str(BASE_DIR))
        disk_free_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3)
        disk_total_gb = (st.f_blocks * st.f_frsize) / (1024 ** 3)
    except Exception:
        try:
            total, used, free = shutil.disk_usage(str(BASE_DIR))
            disk_free_gb = free / (1024 ** 3)
            disk_total_gb = total / (1024 ** 3)
        except Exception:
            disk_free_gb = 0
            disk_total_gb = 0

    # GPU 检测
    gpu_name = ""
    gpu_vram_mb = 0
    gpu_vram_free_mb = 0
    gpu_backend = "cpu"
    gpus = []
    # ── NVIDIA GPU 检测 ───────────────────────────────────────────────────────
    # nvidia-smi 格式：name, memory.total, memory.free
    # GPU 名字可能含逗号，从右侧取两个数字字段更安全
    try:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,uuid,name,memory.total,memory.free,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, timeout=5,
            encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, timeout=5, encoding="utf-8", errors="replace")
        if result.returncode == 0:
            gpus = multi_gpu.parse_nvidia_inventory(result.stdout)
            primary = multi_gpu.choose_primary(gpus)
            if primary:
                gpu_name = primary["name"]
                gpu_vram_mb = primary["vram_mb"]
                gpu_vram_free_mb = primary["vram_free_mb"]
                gpu_backend = "cuda"
    except FileNotFoundError:
        pass   # nvidia-smi 未安装
    except Exception:
        pass

    if not gpu_name and platform.system() == "Darwin":
        gpu_name = f"Apple Metal ({platform.machine()})"
        gpu_backend = "metal"
    elif not gpu_name:
        try:
            vulkaninfo = shutil.which("vulkaninfo")
            if vulkaninfo:
                result = subprocess.run(
                    [vulkaninfo, "--summary"],
                    capture_output=True, text=True, timeout=8
                )
                if result.returncode == 0:
                    gpu_name = "Vulkan GPU"
                    gpu_backend = "vulkan"
        except Exception:
            pass

    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count() or 4,
        "ram_gb": round(ram_gb, 1),
        "ram_avail_gb": round(avail_gb, 1),
        "disk_free_gb": round(disk_free_gb, 1),
        "disk_total_gb": round(disk_total_gb, 1),
        "python": platform.python_version(),
        "is_arm": platform.machine().lower() in ("aarch64", "armv7l", "arm64"),
        "gpu_name": gpu_name,
        "gpu_vram_mb": gpu_vram_mb,
        "gpu_vram_free_mb": gpu_vram_free_mb,
        "gpu_backend": gpu_backend,
        "gpus": gpus,
        "gpu_count": len(gpus),
    }


def find_llama_binary(name: str) -> Path:
    exe = f"{name}.exe" if platform.system() == "Windows" else name
    candidates = [
        LLAMA_DIR / exe,
        LLAMA_DIR / "build" / "bin" / exe,
        LLAMA_DIR / "build" / "bin" / "Release" / exe,
        LLAMA_DIR / "bin" / exe,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return LLAMA_DIR / exe


def get_llama_version() -> dict:
    binary = find_llama_binary("llama-server")
    if not binary.exists():
        return {"binary": str(binary), "version": "", "build": "", "available": False}

    try:
        cache_key = (str(binary), binary.stat().st_mtime)
    except Exception:
        cache_key = (str(binary), None)
    now = time.time()
    if (
        LLAMA_VERSION_CACHE["key"] == cache_key and
        LLAMA_VERSION_CACHE["value"] is not None and
        now - LLAMA_VERSION_CACHE["ts"] < 30
    ):
        return dict(LLAMA_VERSION_CACHE["value"])

    try:
        result = subprocess.run(
            [str(binary), "--version"],
            capture_output=True, text=True, timeout=10, cwd=str(binary.parent)
        )
        output = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
        version = ""
        build = ""
        for line in output.splitlines():
            line = line.strip()
            if line.lower().startswith("version:"):
                version = line.split(":", 1)[1].strip()
            elif line.lower().startswith("built with"):
                build = line
        value = {
            "binary": str(binary),
            "version": version,
            "build": build,
            "available": True,
        }
        LLAMA_VERSION_CACHE.update({"key": cache_key, "value": value, "ts": now})
        return dict(value)
    except Exception as e:
        value = {
            "binary": str(binary),
            "version": "",
            "build": str(e),
            "available": True,
        }
        LLAMA_VERSION_CACHE.update({"key": cache_key, "value": value, "ts": now})
        return dict(value)


def _engine_build(engine_dir: Path) -> int:
    exe = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
    for candidate in (engine_dir / exe, engine_dir / "build" / "bin" / exe, engine_dir / "bin" / exe):
        if candidate.exists():
            try:
                r = subprocess.run([str(candidate), "--version"], capture_output=True, text=True,
                                   timeout=10, cwd=str(candidate.parent), encoding="utf-8", errors="replace")
            except Exception:
                return 0
            m = re.search(r"\bbuild\s+(\d+)\b", (r.stdout or "") + (r.stderr or ""))
            return int(m.group(1)) if m else 0
    return 0


def _engine_variant(engine_dir: Path) -> str:
    """CUDA 13.4 / CUDA 12.4 / Vulkan / CPU。优先读安装记录，没有则按 DLL 推断。"""
    try:
        info = json.loads((engine_dir / ENGINE_INFO_NAME).read_text(encoding="utf-8"))
        asset = str(info.get("asset", ""))
        m = re.search(r"cuda-(\d+\.\d+)", asset, re.I)
        if m:
            return f"CUDA {m.group(1)}"
        if "vulkan" in asset.lower():
            return "Vulkan"
        if asset:
            return "CPU"
    except (OSError, ValueError):
        pass
    for dll in engine_dir.glob("cudart64_*.dll"):
        return f"CUDA {dll.stem.split('_')[-1]}"
    if any(engine_dir.glob("*vulkan*")):
        return "Vulkan"
    return "CUDA" if any(engine_dir.glob("*cuda*")) else ""


def latest_llama_release() -> dict:
    """查询 llama.cpp 最新 release 的构建号，缓存 30 分钟。失败不影响其它功能。"""
    now = time.time()
    if LATEST_LLAMA_CACHE["value"] is not None and now - LATEST_LLAMA_CACHE["ts"] < 1800:
        return LATEST_LLAMA_CACHE["value"]
    value = {"build": 0, "error": ""}
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "llama-deploy"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
        builds = [int(r["tag_name"][1:]) for r in releases
                  if not r.get("draft") and re.fullmatch(r"b\d+", str(r.get("tag_name", "")))]
        value["build"] = max(builds) if builds else 0
    except Exception as e:
        value["error"] = f"无法检查最新版本: {e}"
    LATEST_LLAMA_CACHE.update({"value": value, "ts": now})
    return value


def read_server_mode() -> dict:
    """run.py 启动服务时记录的模式（vision / agent）；PID 对不上说明是过期记录。"""
    try:
        mode = json.loads((BASE_DIR / ".llama-server.mode.json").read_text(encoding="utf-8"))
        if mode.get("engine") == "strata":
            return mode  # Strata 不写 PID 文件，由 strata_running() 按端口和启动进程判断
        pid = PID_FILE.read_text(encoding="utf-8").strip() if PID_FILE.exists() else ""
        return mode if str(mode.get("pid")) == pid else {}
    except (OSError, ValueError):
        return {}


def bench_reports(limit: int = 6) -> dict:
    """最近几次 agent_bench 的分数（workspace/bench/<时间>/results.json），给网页展示。"""
    root = agents.default_workspace() / "bench"
    runs = sorted((d for d in root.glob("2*") if (d / "results.json").is_file()), reverse=True)[:limit]
    reports = []
    for run_dir in runs:
        try:
            results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        try:
            meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}  # 1.6.1 之前的报告没有记录模型和引擎
        keep = ("agent", "task", "title", "passed", "total", "minutes", "timed_out")
        reports.append({"id": run_dir.name, "meta": meta, "report": str(run_dir / "report.md"),
                        "results": [{k: r.get(k) for k in keep} for r in results if isinstance(r, dict)]})
    return {"reports": reports, "agent_names": {k: v["name"] for k, v in agents.AGENTS.items()}}


def agents_launcher_path(agent: str, shell: str = "") -> Path:
    return BASE_DIR / "agents" / agents.launcher_filename(agent, agents.resolve_shell(shell or "auto"))


def get_engine_info(check_latest: bool = True) -> dict:
    current = {"build": _engine_build(LLAMA_DIR), "variant": _engine_variant(LLAMA_DIR)} if LLAMA_DIR.exists() else None
    previous = ({"build": _engine_build(LLAMA_PREVIOUS_DIR), "variant": _engine_variant(LLAMA_PREVIOUS_DIR)}
                if LLAMA_PREVIOUS_DIR.exists() else None)
    latest = latest_llama_release() if check_latest else {"build": 0, "error": ""}
    return {
        "current": current,
        "previous": previous,
        "latest": latest,
        "update_available": bool(current and latest.get("build") and latest["build"] > (current.get("build") or 0)),
    }


# ============================================================
#  模型源适配器
# ============================================================

class ModelSource:
    USER_AGENT = "llama-deploy/1.0"
    TIMEOUT = 15

    def _fetch_json(self, url: str) -> dict:
        req = urllib.request.Request(url, headers={"User-Agent": self.USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=self.TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"error": str(e)}

    def search(self, query: str, limit: int = 20) -> list:
        raise NotImplementedError

    def list_files(self, repo_id: str) -> list:
        raise NotImplementedError


STRATA_NATIVE_REPO = "strata-engine/Qwen4-35B-A3B-Strata"
STRATA_IQ4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
STRATA_IQ4_FILE = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
STRATA_NATIVE_PACKS = {
    f"Qwen4-35B-A3B-{tier}.strata": (tier, weight_gb, vram_gb)
    for tier, weight_gb, vram_gb in (("Compact", 11.49, 12), ("Balanced", 22.64, 24), ("Ultra", 28.08, 32))
}
STRATA_GGUF_PACKS = (
    ("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "UD-IQ4_XS", 20.52, "约 20 GB 显存 · 16GB 卡混合池极速且高保真（KL 0.0207），支持图文与 MTP"),
    ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL", 24.72, "约 22 GB 显存 · Unsloth 默认高保真（KL 0.0153），含 K-quant 融合内核"),
    ("Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "UD-IQ3_XXS", 17.21, "约 16 GB 显存 · 12–16 GB 显卡全驻留（KL 0.0337），支持图文与 MTP"),
    ("Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf", "UD-Q5_K_XL", 27.84, "约 31 GB 显存 · 更高质量（KL 0.0128），PLE 为 Q5_1（15.4 GB）"),
    ("Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", "UD-Q6_K_XL", 30.45, "约 48 GB 显存 · 接近无损（KL 0.0122），PLE 为 Q8_0（21.8 GB）"),
    ("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", "UD-Q8_K_XL", 40.53, "约 60 GB 显存 · 最高精度（KL 0.0120），PLE 为 Q8_0（21.8 GB）"),
)
STRATA_GGUF_FILES = {row[0].casefold(): row for row in STRATA_GGUF_PACKS}


def configure_strata_qwen4(cfg: dict, filename: str) -> None:
    """Set the Qwen4 engine and remove stale files associated with the previous model."""
    native = filename in STRATA_NATIVE_PACKS
    model = cfg.setdefault("model", {})
    old_repo = model.get("repo_id")
    old_mmproj = model.get("mmproj_file")
    if old_repo and old_mmproj:
        model.setdefault("mmproj_map", {})[old_repo] = old_mmproj
    model.update(
        repo_id=STRATA_NATIVE_REPO if native else STRATA_IQ4_REPO,
        source="huggingface", model_file=filename, mmproj_file="",
    )
    for key in ("model_repo_file", "model_size", "model_sha256", "model_download_url", "shard_files",
                "shard_count", "shard_file_sizes", "shard_file_hashes", "shard_download_urls",
                "mmproj_repo_file", "mmproj_size", "mmproj_sha256", "mmproj_download_url"):
        model.pop(key, None)
    cfg.setdefault("server", {})["engine"] = "strata"


class StrataSource(ModelSource):
    """Catalog of Qwen4 builds integrated with this manager."""

    def search(self, query: str, limit: int = 20) -> list:
        terms = re.findall(r"[a-z0-9]+", query.casefold())
        entries = (
            (STRATA_NATIVE_REPO, "compact balanced ultra native strata qwen4"),
            (STRATA_IQ4_REPO, "strata ud-iq4_xs ud-q4_k_xl ud-iq3_xxs ud-q5_k_xl ud-q6_k_xl ud-q8_k_xl qwen4"),
        )
        return [
            {"id": repo, "author": repo.split("/")[0], "source": "strata", "tags": ["strata"]}
            for repo, keywords in entries
            if terms and all(term in f"{repo} {keywords}".casefold() for term in terms)
        ][:limit]

    def list_files(self, repo_id: str) -> list:
        if repo_id == STRATA_NATIVE_REPO:
            return [
                {"filename": filename, "quant": tier, "size_gb": weight_gb,
                 "strata_native": True,
                 "strata_note": f"官方建议 {vram_gb} GB 显存 · 权重 {weight_gb:.2f} GB + PLE-Q4 11.52 GB（支持 Loop 二次精思）"}
                for filename, (tier, weight_gb, vram_gb) in STRATA_NATIVE_PACKS.items()
            ]
        if repo_id != STRATA_IQ4_REPO:
            return []
        shared_iq4nl = (
            "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            11_520_258_240,
            "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        )
        known_shards = {
            "UD-IQ4_XS": (20_516_282_464, "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c", shared_iq4nl),
            "UD-Q4_K_XL": (24_719_106_144, "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8", shared_iq4nl),
            "UD-IQ3_XXS": (17_214_963_808, "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb", shared_iq4nl),
            "UD-Q5_K_XL": (27_838_636_640, "763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a", ("Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf", 15_360_344_256, "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e")),
            "UD-Q6_K_XL": (30_450_999_392, "078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d", ("Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", 21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")),
            "UD-Q8_K_XL": (40_530_169_952, "fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7", ("Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", 21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")),
        }
        rows = []
        for filename, quant, size_gb, note in STRATA_GGUF_PACKS:
            info = known_shards.get(quant)
            row = {
                "filename": filename,
                "quant": quant,
                "size_gb": size_gb,
                "shard_count": 2,
                "strata_note": note,
            }
            if info:
                s1_bytes, s1_sha, (s2_name, s2_bytes, s2_sha) = info
                s2_local = filename.replace("-00001-", "-00002-")
                row["size"] = s1_bytes + s2_bytes
                row["shard_files"] = [filename, s2_local]
                row["shard_file_sizes"] = {filename: s1_bytes, s2_local: s2_bytes, s2_name: s2_bytes}
                row["shard_file_hashes"] = {filename: s1_sha, s2_local: s2_sha, s2_name: s2_sha}
            rows.append(row)
        return rows


class HuggingFaceSource(ModelSource):
    def __init__(self, mirror: str = ""):
        self.base = (mirror or "https://huggingface.co").rstrip("/")
        self.api_base = self.base

    def search(self, query: str, limit: int = 20) -> list:
        q = urllib.parse.quote(f"{query} gguf")
        url = f"{self.api_base}/api/models?search={q}&sort=downloads&direction=-1&limit={limit}"
        data = self._fetch_json(url)
        if isinstance(data, dict) and "error" in data:
            return [data]
        results = []
        for item in (data if isinstance(data, list) else []):
            model_id = item.get("modelId", "") or item.get("id", "")
            tags = item.get("tags", [])
            if not any(k in model_id.lower() for k in ["gguf"]) and \
               "gguf" not in [t.lower() for t in tags]:
                continue
            results.append({
                "id": model_id,
                "name": model_id.split("/")[-1] if "/" in model_id else model_id,
                "author": model_id.split("/")[0] if "/" in model_id else "",
                "downloads": item.get("downloads", 0),
                "likes": item.get("likes", 0),
                "tags": tags[:10],
                "updated": item.get("lastModified", ""),
                "source": "huggingface",
            })
        return results

    def list_files(self, repo_id: str) -> list:
        # 获取文件列表
        url = f"{self.api_base}/api/models/{repo_id}"
        data = self._fetch_json(url)
        if isinstance(data, dict) and "error" in data:
            return [data]

        siblings = data.get("siblings", [])

        # 尝试 tree API（recursive）获取文件大小与 SHA-256 指纹
        size_map = {}
        hash_map = {}
        for suffix in ("tree/main?recursive=true", "tree/main"):
            try:
                tree_url = f"{self.api_base}/api/models/{repo_id}/{suffix}"
                tree_data = self._fetch_json(tree_url)
                if isinstance(tree_data, list):
                    for item in tree_data:
                        if isinstance(item, dict):
                            path = item.get("path", "")
                            lfs = item.get("lfs") or {}
                            size = item.get("size", 0) or lfs.get("size", 0) or 0
                            oid = (lfs.get("oid") or "").strip().lower()
                            if path and size:
                                size_map[path] = size
                            if path and len(oid) == 64:
                                hash_map[path] = oid
                    if size_map or hash_map:
                        break
            except Exception:
                continue

        # 解析所有 GGUF 文件
        raw_files = []
        for sib in siblings:
            if not isinstance(sib, dict):
                continue
            fname = sib.get("rfilename", "")
            if not fname.lower().endswith(".gguf"):
                continue
            lfs = sib.get("lfs") or {}
            size = size_map.get(fname, 0) or sib.get("size", 0) or lfs.get("size", 0) or 0
            sha = hash_map.get(fname, "") or (lfs.get("oid") or "").strip().lower()
            quant = detect_quant(fname)
            is_mmproj = "mmproj" in fname.lower()
            raw_files.append({
                "filename": fname, "size": size, "sha256": sha, "quant": quant,
                "is_mmproj": is_mmproj,
            })

        # 检测并合并分片文件
        import re
        shard_pattern = re.compile(r'^(.+)-(\d{5})-of-(\d{5})\.gguf$')
        shard_groups = {}  # base_name -> [files]
        single_files = []

        for f in raw_files:
            m = shard_pattern.match(f["filename"])
            if m:
                base = m.group(1)
                total = int(m.group(3))
                key = f"{base}|{total}"
                if key not in shard_groups:
                    shard_groups[key] = {
                        "base": base, "total": total,
                        "quant": f["quant"], "is_mmproj": f["is_mmproj"],
                        "shards": [],
                    }
                shard_groups[key]["shards"].append(f)
            else:
                single_files.append(f)

        # 构建最终文件列表
        files = []

        # 单文件
        for f in single_files:
            size = f["size"]
            ram_est = round(size / (1024**3) * 1.2 + 0.8, 1) if size else 0
            files.append({
                "filename": f["filename"],
                "size": size,
                "size_mb": round(size / (1024**2)) if size else 0,
                "size_gb": round(size / (1024**3), 2) if size else 0,
                "quant": f["quant"],
                "ram_estimate_gb": ram_est,
                "sha256": f.get("sha256", ""),
                "is_mmproj": f["is_mmproj"],
                "is_shard": False,
                "shard_count": 1,
                "shard_files": [f["filename"]],
                "download_url": f"{self.base}/{repo_id}/resolve/main/{f['filename']}",
            })

        # 分片文件（合并为一个条目）
        for key, group in shard_groups.items():
            total_size = sum(s["size"] for s in group["shards"])
            shard_filenames = sorted([s["filename"] for s in group["shards"]])
            shard_file_sizes = {s["filename"]: s.get("size", 0) for s in group["shards"]}
            shard_file_hashes = {s["filename"]: s.get("sha256", "") for s in group["shards"] if s.get("sha256")}
            shard_download_urls = {
                name: f"{self.base}/{repo_id}/resolve/main/{name}"
                for name in shard_filenames
            }
            found = len(group["shards"])
            total_expected = group["total"]
            display_name = f"{group['base']}-*.gguf ({found}/{total_expected} 分片)"
            ram_est = round(total_size / (1024**3) * 1.2 + 0.8, 1) if total_size else 0
            # 第一个分片文件名（llama.cpp 自动检测后续分片）
            first_shard = shard_filenames[0] if shard_filenames else ""

            files.append({
                "filename": display_name,
                "size": total_size,
                "size_mb": round(total_size / (1024**2)) if total_size else 0,
                "size_gb": round(total_size / (1024**3), 2) if total_size else 0,
                "quant": group["quant"],
                "ram_estimate_gb": ram_est,
                "is_mmproj": group["is_mmproj"],
                "is_shard": True,
                "shard_count": total_expected,
                "shard_files": shard_filenames,
                "shard_file_sizes": shard_file_sizes,
                "shard_file_hashes": shard_file_hashes,
                "shard_download_urls": shard_download_urls,
                "first_shard": first_shard,
                "download_url": f"{self.base}/{repo_id}/resolve/main/{first_shard}",
            })

        files.sort(key=lambda x: (x["is_mmproj"], x["size"]))
        return files

class ModelScopeSource(ModelSource):
    """ModelScope 模型源"""

    def __init__(self):
        self.bases = [
            "https://www.modelscope.cn",
            "https://modelscope.cn",
        ]

    def search(self, query: str, limit: int = 20) -> list:
        q = urllib.parse.quote(query)
        # 基于网页 URL 参数构造 API 请求
        api_paths = [
            f"/api/v1/models?libraries=GGUF&Query={q}&PageSize={limit}&sort=latest",
            f"/api/v1/models?Query={q}&PageSize={limit}&SortBy=GmtModified",
            f"/api/v1/models?query={q}&pageSize={limit}&libraries=GGUF",
            f"/api/v1/dolphin/models?Query={q}&PageSize={limit}",
            f"/api/v1/hub/models?query={q}&pageSize={limit}",
        ]
        for base in self.bases:
            for path in api_paths:
                try:
                    data = self._fetch_json(base + path)
                    if isinstance(data, dict) and "error" not in data:
                        results = self._parse(data)
                        if results:
                            return results
                except Exception:
                    continue

        # 全部失败，回退到 HuggingFace 搜索
        hf = HuggingFaceSource("")
        hf_results = hf.search(query, limit)
        for r in hf_results:
            r["source"] = "modelscope(via HF)"
        return hf_results

    def _parse(self, data) -> list:
        models = []
        if isinstance(data, dict):
            # 递归搜索列表
            for k1 in ["Data", "data", "Result", "result"]:
                d = data.get(k1)
                if isinstance(d, list) and len(d) > 0:
                    models = d
                    break
                if isinstance(d, dict):
                    for k2 in ["Models","models","Model","Items","items","List","Records"]:
                        arr = d.get(k2)
                        if isinstance(arr, list) and len(arr) > 0:
                            models = arr
                            break
                    if models:
                        break
        elif isinstance(data, list):
            models = data

        results = []
        for item in models:
            if not isinstance(item, dict):
                continue
            model_id = (item.get("Path") or item.get("ModelId") or
                        item.get("Name") or item.get("id") or "")
            if not model_id:
                continue
            name = (item.get("ChineseName") or item.get("Name") or
                    item.get("name") or model_id)
            downloads = 0
            for k in ["Downloads","downloads","DownloadCount"]:
                v = item.get(k)
                if v:
                    try: downloads = int(v); break
                    except (TypeError, ValueError): pass
            likes = 0
            for k in ["Stars","stars","Likes","likes"]:
                v = item.get(k)
                if v:
                    try: likes = int(v); break
                    except (TypeError, ValueError): pass
            tags = item.get("Tags") or item.get("tags") or []
            if not isinstance(tags, list): tags = []
            clean_tags = []
            for t in tags[:8]:
                if isinstance(t, dict): clean_tags.append(str(t.get("Name","")))
                elif isinstance(t, str): clean_tags.append(t)
            results.append({
                "id": model_id, "name": name,
                "author": model_id.split("/")[0] if "/" in model_id else "",
                "downloads": downloads, "likes": likes, "tags": clean_tags,
                "updated": item.get("GmtModified") or item.get("LastUpdatedDate") or "",
                "source": "modelscope",
            })
        return results

    def list_files(self, repo_id: str) -> list:
        for base in self.bases:
            urls = [
                f"{base}/api/v1/models/{repo_id}/repo/files?Recursive=true&PageSize=200",
                f"{base}/api/v1/models/{repo_id}/repo?Recursive=true&PageSize=200",
            ]
            for url in urls:
                try:
                    data = self._fetch_json(url)
                    if isinstance(data, dict) and "error" not in data:
                        files = self._parse_files(data, repo_id)
                        if files:
                            return files
                except Exception:
                    continue

        # 回退 HuggingFace
        hf = HuggingFaceSource("")
        return hf.list_files(repo_id)

    def _parse_files(self, data, repo_id: str) -> list:
        raw = []
        if isinstance(data, list): raw = data
        elif isinstance(data, dict):
            for path in [["Data","Files"],["Data","files"],["Data"],["Files"],["files"]]:
                obj = data
                for k in path:
                    obj = obj.get(k) if isinstance(obj, dict) else None
                if isinstance(obj, list):
                    raw = obj; break
        files = []
        for item in (raw if isinstance(raw, list) else []):
            if not isinstance(item, dict): continue
            fname = ""
            for k in ["Path","path","Name","name","FilePath"]:
                v = item.get(k)
                if v: fname = str(v); break
            if not fname.lower().endswith(".gguf"): continue
            size = 0
            for k in ["Size","size","Bytes"]:
                v = item.get(k)
                if v:
                    try: size = int(v); break
                    except (TypeError, ValueError): pass
            ram_est = round(size/(1024**3)*1.2+0.8, 1) if size else 0
            quant = detect_quant(fname)
            is_mmproj = "mmproj" in fname.lower()
            base = self.bases[0]
            files.append({
                "filename": fname, "size": size,
                "size_mb": round(size/(1024**2)) if size else 0,
                "size_gb": round(size/(1024**3),2) if size else 0,
                "quant": quant, "ram_estimate_gb": ram_est, "is_mmproj": is_mmproj,
                "download_url": f"{base}/models/{repo_id}/resolve/master/{fname}",
            })
        files.sort(key=lambda x: (x["is_mmproj"], x["size"]))
        return files
class OllamaLibrarySource(ModelSource):
    """搜索主流 GGUF 发布者的模型（bartowski, unsloth, TheBloke 等）"""

    POPULAR_AUTHORS = ["bartowski", "unsloth", "TheBloke", "QuantFactory", "mradermacher"]

    def __init__(self):
        pass

    def search(self, query: str, limit: int = 20) -> list:
        q = urllib.parse.quote(f"{query} gguf")
        # 同时搜索多个知名 GGUF 发布者
        all_results = []
        # 先搜全局
        url = f"https://huggingface.co/api/models?search={q}&sort=downloads&direction=-1&limit={limit}"
        data = self._fetch_json(url)
        if isinstance(data, list):
            for item in data:
                model_id = item.get("modelId", "") or item.get("id", "")
                tags = item.get("tags", [])
                # 必须是 GGUF 相关
                if "gguf" not in model_id.lower() and "gguf" not in [t.lower() for t in tags]:
                    continue
                # 优先显示知名发布者
                author = model_id.split("/")[0] if "/" in model_id else ""
                is_popular = author.lower() in [a.lower() for a in self.POPULAR_AUTHORS]
                all_results.append({
                    "id": model_id,
                    "name": model_id.split("/")[-1] if "/" in model_id else model_id,
                    "author": author,
                    "downloads": item.get("downloads", 0),
                    "likes": item.get("likes", 0),
                    "tags": tags[:10],
                    "updated": item.get("lastModified", ""),
                    "source": "gguf",
                    "_popular": is_popular,
                })

        # 知名发布者排前面
        all_results.sort(key=lambda x: (not x.get("_popular", False), -(x.get("downloads", 0))))
        # 清理内部字段
        for r in all_results:
            r.pop("_popular", None)
        return all_results[:limit]

    def list_files(self, repo_id: str) -> list:
        hf = HuggingFaceSource("")
        return hf.list_files(repo_id)


class UnslothSource(ModelSource):
    """
    Unsloth 精选 GGUF 源。
    Unsloth 以高质量量化著称，支持动态量化（Dynamic GGUF），
    提供比 TheBloke 更新、更准确的量化版本。
    直接搜索 unsloth 账号下的全部模型。
    """

    def search(self, query: str, limit: int = 20) -> list:
        q = urllib.parse.quote(f"{query} gguf")
        # 只搜 unsloth 作者名下的模型，保证质量
        url = (
            f"https://huggingface.co/api/models"
            f"?search={q}&author=unsloth&sort=downloads&direction=-1&limit={limit}"
        )
        data = self._fetch_json(url)
        if isinstance(data, dict) and "error" in data:
            return [data]
        results = []
        for item in (data if isinstance(data, list) else []):
            model_id = item.get("modelId", "") or item.get("id", "")
            tags = item.get("tags", [])
            results.append({
                "id": model_id,
                "name": model_id.split("/")[-1] if "/" in model_id else model_id,
                "author": "unsloth",
                "downloads": item.get("downloads", 0),
                "likes": item.get("likes", 0),
                "tags": [t for t in tags if isinstance(t, str)][:8],
                "updated": item.get("lastModified", ""),
                "source": "unsloth",
            })
        return results

    def list_files(self, repo_id: str) -> list:
        hf = HuggingFaceSource("")
        return hf.list_files(repo_id)


class HFMirrorCNSource(ModelSource):
    """
    HuggingFace 国内加速镜像源（hf-mirror.com）。
    API 与 HuggingFace 完全兼容，国内无需代理直接访问。
    搜索走 hf-mirror API，下载链接也指向镜像。
    """

    MIRROR = "https://hf-mirror.com"

    def search(self, query: str, limit: int = 20) -> list:
        q = urllib.parse.quote(f"{query} gguf")
        url = f"{self.MIRROR}/api/models?search={q}&sort=downloads&direction=-1&limit={limit}"
        data = self._fetch_json(url)
        if isinstance(data, dict) and "error" in data:
            return [data]
        results = []
        for item in (data if isinstance(data, list) else []):
            model_id = item.get("modelId", "") or item.get("id", "")
            tags = item.get("tags", [])
            if not any(k in model_id.lower() for k in ["gguf"]) and \
               "gguf" not in [t.lower() for t in tags if isinstance(t, str)]:
                continue
            results.append({
                "id": model_id,
                "name": model_id.split("/")[-1] if "/" in model_id else model_id,
                "author": model_id.split("/")[0] if "/" in model_id else "",
                "downloads": item.get("downloads", 0),
                "likes": item.get("likes", 0),
                "tags": [t for t in tags if isinstance(t, str)][:8],
                "updated": item.get("lastModified", ""),
                "source": "hf-mirror",
            })
        return results

    def list_files(self, repo_id: str) -> list:
        # 文件列表 API 和 HuggingFace 相同，但 base 换成镜像地址
        hf = HuggingFaceSource(self.MIRROR)
        return hf.list_files(repo_id)


class GiteeAISource(ModelSource):
    """
    Gitee AI 模型库（ai.gitee.com）。
    国内自研平台，收录了大量主流中文模型的 GGUF 版本，
    访问速度快，对中文模型（Qwen、DeepSeek、GLM 等）收录完整。
    """

    BASE = "https://ai.gitee.com"

    def search(self, query: str, limit: int = 20) -> list:
        q = urllib.parse.quote(query)
        # Gitee AI 公开 API
        urls = [
            f"{self.BASE}/api/v1/models?q={q}&format=gguf&limit={limit}&sort=downloads",
            f"{self.BASE}/api/v1/models?search={q}&limit={limit}",
        ]
        for url in urls:
            try:
                data = self._fetch_json(url)
                results = self._parse(data)
                if results:
                    return results
            except Exception:
                continue
        # Gitee AI API 失败时回退到 HF 搜索（搜索结果标记来源）
        hf = HuggingFaceSource("")
        hf_results = hf.search(query, limit)
        for r in hf_results:
            r["source"] = "gitee-ai(via HF)"
        return hf_results

    def _parse(self, data) -> list:
        items = []
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            for key in ("data", "models", "items", "results"):
                val = data.get(key)
                if isinstance(val, list):
                    items = val
                    break
        results = []
        for item in items:
            if not isinstance(item, dict):
                continue
            model_id = item.get("path") or item.get("id") or item.get("name") or ""
            if not model_id:
                continue
            results.append({
                "id": model_id,
                "name": item.get("name") or model_id.split("/")[-1],
                "author": model_id.split("/")[0] if "/" in model_id else "",
                "downloads": item.get("downloads_count") or item.get("downloads", 0),
                "likes": item.get("stars_count") or item.get("likes", 0),
                "tags": item.get("tags", [])[:8] if isinstance(item.get("tags"), list) else [],
                "updated": item.get("updated_at") or item.get("lastModified", ""),
                "source": "gitee-ai",
            })
        return results

    def list_files(self, repo_id: str) -> list:
        # 优先尝试 Gitee AI 自有 API，失败回退 HF
        urls = [
            f"{self.BASE}/api/v1/repos/{repo_id}/git/trees/main?recursive=true",
        ]
        for url in urls:
            try:
                data = self._fetch_json(url)
                files = self._parse_files(data, repo_id)
                if files:
                    return files
            except Exception:
                pass
        hf = HuggingFaceSource("")
        return hf.list_files(repo_id)

    def _parse_files(self, data, repo_id: str) -> list:
        items = []
        if isinstance(data, dict):
            items = data.get("tree", [])
        elif isinstance(data, list):
            items = data
        files = []
        for item in items:
            if not isinstance(item, dict):
                continue
            fname = item.get("path", "") or item.get("name", "")
            if not str(fname).lower().endswith(".gguf"):
                continue
            size = int(item.get("size", 0) or 0)
            quant = detect_quant(fname)
            is_mmproj = "mmproj" in str(fname).lower()
            files.append({
                "filename": fname,
                "size": size,
                "size_mb": round(size / (1024**2)) if size else 0,
                "size_gb": round(size / (1024**3), 2) if size else 0,
                "quant": quant,
                "ram_estimate_gb": round(size / (1024**3) * 1.2 + 0.8, 1) if size else 0,
                "is_mmproj": is_mmproj,
                "download_url": f"{self.BASE}/{repo_id}/resolve/main/{fname}",
            })
        files.sort(key=lambda x: (x["is_mmproj"], x["size"]))
        return files


def get_source(name: str, config: dict = None) -> ModelSource:
    """
    根据名称返回对应的模型源实例。
    config 用于读取用户配置的镜像地址。
    """
    if config is None:
        config = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else {}
    mirror = config.get("download", {}).get("hf_mirror", "")

    source_map = {
        "strata":           StrataSource,
        "modelscope":       ModelScopeSource,
        "ollama":           OllamaLibrarySource,
        "gguf":             OllamaLibrarySource,    # 兼容旧名称
        "unsloth":          UnslothSource,
        "hf_mirror":        lambda: HFMirrorCNSource(),
        "huggingface_mirror": lambda: HFMirrorCNSource(),
        "giteeai":          GiteeAISource,
    }
    cls = source_map.get(name)
    if cls:
        return cls() if callable(cls) else cls()
    # 默认：HuggingFace（可带镜像）
    return HuggingFaceSource(mirror)

# ============================================================
#  RAM 推荐引擎
# ============================================================

def gpu_weight_budget_gb(vram_mb: int, vram_free_mb: int = 0) -> float:
    """权重能完整驻留显存的体积上限（GB）。

    显存不是全都能装权重：还要扣掉 KV cache、计算缓冲、CUDA context，
    独显还要负担桌面显示。实测 16GB 卡上空闲 14.6GB、运行开销约 0.6GB、
    16k 上下文 q8_0 KV 约 0.5GB，实际可放权重 13.45GB，与本式吻合。
    已知实际空闲显存时用空闲值更准，否则按总量打九折估算桌面占用。
    """
    if vram_mb <= 0:
        return 0.0
    usable_gb = (vram_free_mb if 0 < vram_free_mb <= vram_mb else vram_mb * 0.92) / 1024
    # 运行开销约 0.6GB，再按显存档位为 KV cache 预留一份
    reserve = 0.6 + (0.55 if usable_gb >= 12 else 0.3 if usable_gb >= 6 else 0.15)
    return max(0.0, round(usable_gb - reserve, 1))


def get_recommendations(ram_gb: float, vram_mb: int = 0, vram_free_mb: int = 0,
                        gpus=None, cfg=None, server_running=False) -> dict:
    usable = ram_gb * 0.65
    max_model_gb = usable - 0.3
    recs = {
        "max_model_size_gb": round(max_model_gb, 1),
        "recommended_ctx": 2048 if ram_gb >= 8 else (1024 if ram_gb >= 4 else 512),
        "recommended_quant": "Q4_K_M",
        "tips": [],
    }
    if vram_mb > 0:
        vram_gb = vram_mb / 1024
        budget = gpu_weight_budget_gb(vram_mb, vram_free_mb)
        recs["gpu_max_model_gb"] = budget
        # 上下文长度受限于权重之外剩下的显存，与系统内存无关。
        recs["recommended_ctx"] = 16384 if vram_gb >= 12 else (8192 if vram_gb >= 6 else 4096)
        recs["tips"].append(
            f"检测到 GPU 显存 {vram_gb:.1f}GB，权重 ≤{budget}GB 的模型可完整驻留显存"
        )
        recs["tips"].append(
            f"超过 {budget}GB 的模型会有部分层落在 CPU 上，吐字速度成倍下降；"
            f"宁可选小一档量化，也不要选装不下的档位"
        )
        recs["tips"].append("gpu_layers=-1 表示按实时显存自动拟合层数（不是强制全部卸载）")
    else:
        recs["tips"].append("未检测到可用 GPU，将以 CPU 模式运行，速度受内存带宽限制")
    if ram_gb <= 4:
        recs["tips"].extend(["建议 0.5-1B 参数模型", "关闭思考模式节省内存"])
    elif ram_gb <= 8:
        recs["tips"].append("内存可支撑 1-3B 参数模型")
    if gpus is not None and len(gpus) > 1:
        # Aggregate VRAM is not a contiguous allocation. Check every card and
        # model KV metadata before describing a particular context as fitting.
        import run
        cfg = cfg or {}
        gc, pc, sc = cfg.get("gpu", {}), cfg.get("performance", {}), cfg.get("server", {})
        recs["tips"] = [tip for tip in recs["tips"] if "GPU" not in tip and "显存" not in tip and "量化" not in tip]
        try:
            primary = multi_gpu.choose_primary(gpus, gc.get("main_gpu", "auto"))
            model_file = cfg.get("model", {}).get("model_file", "")
            model = run.resolve_model(MODELS_DIR / model_file, cfg.get("model", {})) if model_file else None
            meta = run.gguf_meta(model) if model else {}
            plan_devices = gpus
            if gc.get("tensor_split") or (gc.get("split_mode", "layer") == "row" and gc.get("multi_gpu", "auto") != "off"):
                # Custom ratios and row-mode global device indices both need
                # the complete actual engine enumeration.
                if not model:
                    raise ValueError("自定义分配比例或 row 模式需要先选择已下载的模型，才能验证对应引擎的设备顺序")
                provider = engines.provider_for(cfg, model)
                binary = (engines.select_prism_binary(BASE_DIR, cfg, model, "llama-server", "cuda", run.IS_WIN)
                          if provider == "prism" else run.find_binary("llama-server"))
                if not run.supports(binary, "--list-devices"):
                    raise ValueError("自定义分配比例或 row 模式需要支持 --list-devices 的引擎，请先安装或升级")
                result = run.rc([str(binary), "--list-devices"], 10)
                plan_devices = multi_gpu.match_engine_devices(gpus, multi_gpu.parse_engine_devices(
                    (result.stdout or "") + "\n" + (result.stderr or "")))
                if result.returncode != 0 or not plan_devices:
                    raise ValueError("当前引擎未列出可见 CUDA 设备，无法验证分配比例和 row 设备顺序")
                primary = multi_gpu.choose_primary(plan_devices, gc.get("main_gpu", "auto"))
            primary_gpu = {**primary, "selected_backend": "cuda"}
            ctx = run._safe_int(sc.get("ctx_size", 0), 0)
            tuning = run.performance_tuning(model, meta, primary_gpu, pc, ctx) if model else None
            weights = tuning["gpu_weight_mb"] if tuning else 0.0
            cache_k, cache_v = (tuning["cache_type_k"], tuning["cache_type_v"]) if tuning else ("q8_0", "q8_0")
            kv_per_token = run.kv_cache_mb(meta, 1024, cache_k, cache_v) / 1024
            floor_ctx = tuning["min_ctx"] if tuning else run._safe_int_min(pc.get("min_ctx_size", 8192), 8192, 512)
            reserve = multi_gpu.configured_reserve(gc, tuning["fit_target_mb"] if tuning else 0)
            target_kv = kv_per_token * (ctx if ctx > 0 else floor_ctx)
            plan = multi_gpu.build_plan(plan_devices, gc, weights, target_kv, reserve_mb=reserve)
            single = multi_gpu.build_plan(plan_devices, {**gc, "multi_gpu": "off"}, reserve_mb=reserve)
            recs["single_gpu_max_model_gb"] = round(single["payload_capacity_mb"] / 1024, 1)
            recs["gpu_max_model_gb"] = round(max(0, plan["payload_capacity_mb"] - target_kv) / 1024, 1)
            if gc.get("multi_gpu", "auto") != "off":
                try:
                    combined = multi_gpu.build_plan(plan_devices, {**gc, "multi_gpu": "force", "tensor_split": ""}, reserve_mb=reserve)
                    recs["multi_gpu_max_model_gb"] = round(combined["payload_capacity_mb"] / 1024, 1)
                except ValueError:
                    pass
            advised = multi_gpu.context_limit(plan, weights, kv_per_token, meta.get("context_length", 0))
            if advised is not None:
                recs["recommended_ctx"] = advised
                recs["context_basis"] = "model_metadata_per_device"
                recs["tips"].append(f"按所选模型的 KV 元数据逐卡估算，上下文上限约 {advised}；启动日志 n_ctx 和实测分配为准")
            else:
                recs["context_basis"] = "generic"
                recs["tips"].append("尚无完整的所选模型 KV 元数据，上下文建议仅作参考；ctx_size=0 交给引擎实际拟合")
            recs["gpu_plan"] = plan
            recs["capacity_basis"] = "current_free"
            recs["tips"].extend(plan["notes"])
            recs["tips"].append("当前计划权重预算已扣除所选模型目标上下文的 KV（元数据完整时）；单卡/多卡候选容量未计具体模型 KV，不能直接相加标称显存")
            if gc.get("backend", "auto") not in ("auto", "cuda") or run._safe_int(gc.get("gpu_layers", -1), -1) == 0:
                recs["tips"].append("当前配置未启用 CUDA GPU 卸载，上述 CUDA 容量仅供硬件参考")
            if server_running:
                recs["tips"].append("当前模型服务正在占用显存；以上是实时剩余容量，停止服务后可重新估算")
        except (ValueError, TypeError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            recs["gpu_plan"] = {"error": str(exc), "notes": [str(exc)]}
            recs["tips"].append(str(exc))
    return recs


# ============================================================
#  部署管理器
# ============================================================

class DeployManager:
    def __init__(self):
        self.deploy_process = None
        self.deploy_log = []
        self.is_deploying = False
        self.agent_state = {"agent": "", "state": "idle", "message": ""}
        self._agent_lock = threading.Lock()

    def _start_task(self, command: list, start_message: str, env: dict = None, cwd: Path = BASE_DIR):
        if self.is_deploying:
            return {"status": "error", "message": "已有任务在运行，请等待当前任务完成"}
        self.deploy_log = []
        self.is_deploying = True

        def _run():
            try:
                task_env = dict(env or os.environ)
                task_env["PYTHONIOENCODING"] = "utf-8"
                if sys.platform == "win32":
                    task_env["PYTHONUTF8"] = "1"
                proc = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    cwd=str(cwd), env=task_env,
                )
                self.deploy_process = proc
                for raw_line in iter(proc.stdout.readline, b''):
                    try:
                        line = raw_line.decode('utf-8', errors='replace').rstrip()
                    except Exception:
                        line = raw_line.decode('gbk', errors='replace').rstrip()
                    self.deploy_log.append(line)
                proc.wait()
                status = "✅ 完成" if proc.returncode == 0 else "❌ 失败"
                self.deploy_log.append(f"\n{status}")
            except Exception as e:
                self.deploy_log.append(f"❌ 错误: {e}")
            finally:
                self.is_deploying = False

        threading.Thread(target=_run, daemon=True).start()
        return {"status": "ok", "message": start_message}

    def start_deploy(self):
        """按所选模型启动后台部署任务。"""
        cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else default_config()
        filename = local_model_name(cfg.get("model", {}).get("model_file", ""))
        uses_strata = cfg.get("server", {}).get("engine") == "strata"
        if filename in STRATA_NATIVE_PACKS or (uses_strata and strata_engine.is_qwen4_gguf(Path(filename))):
            return self._start_task(
                [sys.executable, str(BASE_DIR / "strata_engine.py"), "prepare-qwen4"],
                "正在准备 Strata Qwen4 权重和配套文件",
            )
        return self._start_task(
            [sys.executable, str(BASE_DIR / "deploy.py")],
            "部署已启动"
        )

    def upgrade_llama(self):
        running = running_llama_processes()
        if running:
            return {
                "status": "error",
                "message": "请先停止所有 llama.cpp 进程再升级: " + ", ".join(running),
            }
        return self._start_task(
            [sys.executable, str(BASE_DIR / "deploy.py"), "--upgrade-llama"],
            "llama.cpp 升级已启动"
        )

    def strata_info(self) -> dict:
        if not strata_engine.installed():
            return {"status": "ok", "installed": False}
        cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else default_config()
        info = strata_engine.update_check(cfg)
        return {"status": "ok", "installed": True, **info}

    def upgrade_strata(self):
        if not strata_engine.installed():
            return {"status": "error", "message": "尚未安装 Strata：在配置里选 Strata 引擎并启动一次服务即可自动安装"}
        if read_server_mode().get("engine") == "strata" and self.get_server_status().get("server_running"):
            return {"status": "error", "message": "请先停止服务器，再升级 Strata"}
        # Strata 先试启动新引擎，失败自动保留旧版本；读不到更新源（GitHub 断线）时自动重试
        return self._start_task([sys.executable, str(BASE_DIR / "strata_engine.py"), "update"],
                                "Strata 升级已启动")

    # ---------- 一键启动 agent（Claude Code / Codex / Gemini CLI） ----------

    def list_agents(self, cwd: str = "") -> dict:
        shells = agents.detect_shells()
        default_shell = agents.preferred_shell()
        parsed_cwd = None
        if (cwd or "").strip():
            try:
                parsed_cwd = agents.validate_cwd(cwd)
            except ValueError:
                parsed_cwd = None
        items = []
        for key, info in agents.AGENTS.items():
            sessions = agents.list_sessions(BASE_DIR, key, cwd=parsed_cwd, limit=50)
            items.append({
                "id": key,
                "name": info["name"],
                "tag": info.get("tag", ""),
                "desc": info.get("desc", ""),
                "installed": agents.installed(key),
                "install": info["install"],
                "launcher": str(agents_launcher_path(key, default_shell)),
                "session_count": len(sessions),
                "latest_session": sessions[0] if sessions else None,
                "supports_resume": True,
            })
        return {
            "agents": items,
            "state": dict(self.agent_state),
            "default_cwd": str(agents.default_workspace()),
            "legacy_cwd": str(agents.legacy_workspace()),
            "home": str(Path.home()),
            "shells": shells,
            "default_shell": default_shell,
            "running_windows": len(agents.agent_window_pids(BASE_DIR)),
        }

    def list_agent_sessions(self, agent: str, cwd: str = "", limit: int = 30) -> dict:
        if agent not in agents.AGENTS:
            return {"status": "error", "message": f"未知 agent: {agent}", "sessions": []}
        parsed_cwd = None
        if (cwd or "").strip():
            try:
                parsed_cwd = agents.validate_cwd(cwd)
            except ValueError:
                parsed_cwd = None
        sessions = agents.list_sessions(BASE_DIR, agent, cwd=parsed_cwd, limit=limit)
        return {"status": "ok", "agent": agent, "sessions": sessions}

    def launch_agent(
        self,
        agent: str,
        cwd: str,
        vision: bool = False,
        shell: str = "auto",
        session_id: str = "",
        session_file: str = "",
        resume_last: bool = False,
    ) -> dict:
        if agent not in agents.AGENTS:
            return {"status": "error", "message": f"未知 agent: {agent}"}
        if not agents.installed(agent):
            return {"status": "error",
                    "message": f"未安装 {agents.AGENTS[agent]['name']}，请先运行: {agents.AGENTS[agent]['install']}"}
        try:
            resolved_shell = agents.resolve_shell(shell or "auto", require_available=True)
        except ValueError as e:
            return {"status": "error", "message": str(e)}
        try:
            workdir = agents.validate_cwd(cwd)
        except ValueError as e:
            return {"status": "error", "message": str(e)}
        name = agents.AGENTS[agent]["name"]
        is_resume = bool(session_id or session_file or resume_last)
        action_label = "恢复对话" if is_resume else "准备本地模型"
        with self._agent_lock:
            if self.agent_state.get("state") == "starting":
                return {"status": "error", "message": "上一个 agent 还在启动中，请稍候"}
            self.agent_state = {"agent": agent, "state": "starting", "message": f"正在为 {name} {action_label}..."}
        threading.Thread(
            target=self._launch_agent_worker,
            args=(agent, workdir, vision, resolved_shell, session_id, session_file, resume_last),
            daemon=True,
        ).start()
        return {"status": "ok", "message": f"正在为 {name} {action_label}..."}

    def _server_has_vision(self, port: int):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=3) as resp:
                return bool((json.loads(resp.read().decode("utf-8")).get("modalities") or {}).get("vision"))
        except Exception:
            return None

    def _gateway_reachable(self, port: int) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as resp:
                return 200 <= resp.status < 500
        except Exception:
            return False

    def _ensure_gateway_ready(self) -> dict:
        gw = self.start_gateway()
        if gw.get("status") != "ok":
            raise RuntimeError(gw.get("message", "兼容网关启动失败"))
        gw_port = int(gw.get("gateway_port") or 11434)
        for _ in range(4):
            if self._gateway_reachable(gw_port):
                return gw
            time.sleep(1)
        # 网关 PID 存在但端口无响应（或僵死）：重启一次自愈
        self.stop_gateway()
        gw = self.start_gateway()
        if gw.get("status") != "ok":
            raise RuntimeError(gw.get("message", "兼容网关重启失败"))
        gw_port = int(gw.get("gateway_port") or 11434)
        for _ in range(4):
            if self._gateway_reachable(gw_port):
                return gw
            time.sleep(1)
        raise RuntimeError(f"兼容网关端口 {gw_port} 无响应，请查看 .compat-server.log")

    def _launch_agent_worker(
        self,
        agent: str,
        workdir: Path,
        vision: bool = False,
        resolved_shell: str = "",
        session_id: str = "",
        session_file: str = "",
        resume_last: bool = False,
    ):
        name = agents.AGENTS[agent]["name"]
        target_shell = resolved_shell or agents.preferred_shell()

        def step(message):
            self.agent_state = {"agent": agent, "state": "starting", "message": message}

        try:
            cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else default_config()
            port = int(cfg.get("server", {}).get("port", 8080) or 8080)
            status = self.get_server_status()
            running = status.get("server_running")
            mode = read_server_mode()
            reusable_strata = (
                running
                and mode.get("engine") == "strata"
                and not status.get("server_loading")
                and int(status.get("strata_context") or 0) >= 65536
                and bool(status.get("strata_vision_active")) == bool(vision)
            )
            if running and not reusable_strata and (mode.get("agent") is not True or bool(mode.get("vision")) != vision):
                # 已在运行的服务不是 agent 模式（聊天配置上下文太小），或视觉开关不一致：切换
                step("正在把模型服务切换到 agent 模式（长上下文）...")
                self.stop_server()
                running = False
            if not running:
                step("正在启动 agent 模式的模型服务（约 10-60 秒）..." if not vision
                     else "正在启动 agent 模式的模型服务（含看图，视觉模块放 CPU，不占显存）...")
                started = self.start_server(vision, agent=True)
                if started.get("status") != "ok":
                    raise RuntimeError(started.get("message", "模型服务启动失败"))
            step("等待模型加载完成...")
            props = None
            # Strata 首次启动要先下载引擎和约 5GB 的草稿层
            engine_kind = read_server_mode().get("engine")
            deadline = time.time() + (3600 if engine_kind == "strata" else 600)
            missed_polls = 0
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=3) as resp:
                        props = json.loads(resp.read().decode("utf-8"))
                    break
                except Exception:
                    if self.get_server_status().get("server_running"):
                        missed_polls = 0
                    else:
                        missed_polls += 1
                        if missed_polls >= 3:
                            log_hint = "engines/strata-home/Local/Strata/runtime/ 或 .llama-server.log" if engine_kind == "strata" else ".llama-server.log"
                            raise RuntimeError(f"模型服务在加载过程中退出，请查看 {log_hint}")
                    time.sleep(2)
            if props is None:
                raise RuntimeError("等待模型加载超时")
            n_ctx = int((props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx") or 0)
            step("正在启动并校验兼容网关...")
            gw = self._ensure_gateway_ready()
            gateway = f"http://127.0.0.1:{gw['gateway_port']}"
            alias = gw.get("gateway_model_alias") or "llama-deploy-local"
            api_key = gw.get("gateway_api_key") or "local-no-key-needed"
            home = agents.agent_home(BASE_DIR, agent)
            agents.prepare_home(agent, home, gateway, alias, n_ctx, vision=vision)
            env = agents.build_env(agent, home, gateway, alias, api_key, n_ctx)
            # agent 自己的目录也加进 PATH：不在 PATH 里的安装位置（如 ~/.local/bin）同样能启动
            exe_dir = [agents.command_path(agent).parent] if agents.command_path(agent) else []
            is_resume = bool(session_id or session_file or resume_last)
            args = (
                agents.resume_args(
                    agent, home, alias, session_id=session_id,
                    resume_last=resume_last, session_file=session_file,
                )
                if is_resume
                else agents.command_args(agent, home, alias)
            )
            launcher_name = agents.launcher_filename(agent, target_shell, resume=is_resume)
            launcher = agents.write_launcher(
                BASE_DIR,
                agent,
                env,
                workdir,
                args,
                exe_dir + agents.find_tool_dirs(),
                shell=target_shell,
                filename=launcher_name,
                upstream_url=f"http://127.0.0.1:{port}",
                gateway_url=gateway,
            )
            agents.open_terminal(launcher, shell=target_shell)
            note = ""
            if n_ctx and n_ctx < 60000 and agent in ("claude", "codex", "qwen", "gemini", "opencode"):
                note = (f"；当前上下文仅 {n_ctx}，agent 的系统提示与工具定义约占 2-3 万 token，"
                        "很快就会触发压缩。可关闭占用显存的程序后重试以获得更长上下文")
            warn = agents.workspace_warning(workdir)
            if warn:
                note += "；⚠️ " + warn
            verb = "继续历史对话" if is_resume else "打开"
            shell_label = agents.SHELL_LABELS.get(target_shell, target_shell)
            self.agent_state = {
                "agent": agent,
                "state": "opened",
                "message": f"已在 {shell_label} 窗口{verb} {name}（上下文 {n_ctx}）{note}。"
                           f"启动器：{launcher}",
            }
        except Exception as e:
            self.agent_state = {"agent": agent, "state": "error", "message": f"{name} 启动失败: {e}"}

    def close_agents(self, stop_server: bool = True) -> dict:
        closed = agents.close_agent_windows(BASE_DIR)
        if stop_server:
            stopped = self.stop_server()
            detail = stopped.get("message", "")
        else:
            detail = "模型服务保持运行"
        self.agent_state = {"agent": "", "state": "idle", "message": ""}
        return {"status": "ok",
                "message": f"已关闭 {closed} 个 agent 窗口；{detail}".strip()}

    def rollback_llama(self):
        running = running_llama_processes()
        if running:
            return {
                "status": "error",
                "message": "请先停止所有 llama.cpp 进程再回退: " + ", ".join(running),
            }
        if not LLAMA_PREVIOUS_DIR.exists():
            return {"status": "error", "message": "没有可回退的上一版本"}
        return self._start_task(
            [sys.executable, str(BASE_DIR / "deploy.py"), "--rollback-llama"],
            "llama.cpp 回退已启动"
        )

    def get_deploy_log(self, since: int = 0) -> dict:
        return {
            "lines": self.deploy_log[since:],
            "total": len(self.deploy_log),
            "running": self.is_deploying,
        }

    def _compat_status(self, config: dict = None) -> dict:
        cfg = config or (parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else default_config())
        cc = ensure_compat_config(cfg)
        ips = get_lan_ips()
        port = int(cc.get("port", 11434) or 11434)
        pid = None
        running = False
        if COMPAT_PID_FILE.exists():
            try:
                pid_text = COMPAT_PID_FILE.read_text(encoding="utf-8").strip()
                if pid_text.isdigit():
                    pid = int(pid_text)
                    running = pid_running(pid, "python")
                if not running:
                    COMPAT_PID_FILE.unlink(missing_ok=True)
            except Exception:
                running = False
                COMPAT_PID_FILE.unlink(missing_ok=True)
        base_urls = [f"http://{ip}:{port}" for ip in ips]
        return {
            "gateway_running": running,
            "gateway_pid": pid if running else None,
            "gateway_port": port,
            "gateway_host": cc.get("host", "0.0.0.0"),
            "gateway_upstream": cc.get("upstream_url", ""),
            "gateway_model_alias": cc.get("model_alias", "llama-deploy-local"),
            "gateway_api_key": cc.get("api_key", "local-no-key-needed"),
            "gateway_urls": base_urls,
            "gateway_openai_urls": [u + "/v1" for u in base_urls],
            "gateway_ollama_urls": base_urls,
            "gateway_anthropic_urls": base_urls,
        }

    def start_gateway(self) -> dict:
        cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else default_config()
        ensure_compat_config(cfg)
        save_config(cfg)
        st = self._compat_status(cfg)
        if st["gateway_running"]:
            return {"status": "ok", "message": f"兼容网关已在运行 (PID: {st['gateway_pid']})", **st}
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if sys.platform == "win32":
            env["PYTHONUTF8"] = "1"
        result = subprocess.run(
            [sys.executable, str(BASE_DIR / "compat.py"), "start"],
            capture_output=True,
            timeout=20,
            cwd=str(BASE_DIR),
            env=env,
        )
        out = (result.stdout or b"").decode("utf-8", errors="replace")
        err = (result.stderr or b"").decode("utf-8", errors="replace")
        st = self._compat_status(cfg)
        if result.returncode == 0 and st["gateway_running"]:
            return {"status": "ok", "message": "兼容网关已启动", **st}
        log_tail = ""
        if COMPAT_LOG_FILE.exists():
            log_tail = COMPAT_LOG_FILE.read_text(encoding="utf-8", errors="replace")[-600:]
        return {"status": "error", "message": f"兼容网关启动失败:\n{out}\n{err}\n{log_tail}".strip(), **st}

    def stop_gateway(self) -> dict:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if sys.platform == "win32":
            env["PYTHONUTF8"] = "1"
        result = subprocess.run(
            [sys.executable, str(BASE_DIR / "compat.py"), "stop"],
            capture_output=True,
            timeout=15,
            cwd=str(BASE_DIR),
            env=env,
        )
        out = (result.stdout or b"").decode("utf-8", errors="replace").strip()
        st = self._compat_status()
        return {"status": "ok" if result.returncode == 0 else "error", "message": out or "操作完成", **st}

    def publish_lan(self) -> dict:
        cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else default_config()
        cfg.setdefault("server", {})["host"] = "0.0.0.0"
        server_port = int(cfg.get("server", {}).get("port", 8080) or 8080)
        cc = ensure_compat_config(cfg)
        cc["enabled"] = True
        cc["host"] = "0.0.0.0"
        cc["upstream_url"] = f"http://127.0.0.1:{server_port}"
        save_config(cfg)

        server_msg = ""
        if not self.get_server_status().get("server_running"):
            server_start = self.start_server(False)
            server_msg = server_start.get("message", "")
            if server_start.get("status") == "error":
                return {"status": "error", "message": "服务器启动失败，无法发布到局域网:\n" + server_msg}

        gateway_start = self.start_gateway()
        st = self.get_server_status()
        msg = "已发布到局域网"
        if server_msg:
            msg += "\n" + server_msg
        if gateway_start.get("status") == "error":
            msg += "\n兼容网关启动失败: " + gateway_start.get("message", "")
            return {"status": "error", "message": msg, **st}
        return {"status": "ok", "message": msg, **st}

    def open_firewall(self) -> dict:
        cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else default_config()
        cc = ensure_compat_config(cfg)
        server_port = int(cfg.get("server", {}).get("port", 8080) or 8080)
        gateway_port = int(cc.get("port", 11434) or 11434)
        ports = [server_port, gateway_port]
        if platform.system() != "Windows":
            return {"status": "ok", "message": f"非 Windows 系统，请自行放行端口: {', '.join(map(str, ports))}"}
        outputs = []
        ok = True
        for port in ports:
            name = f"llama-deploy {port}"
            cmd = [
                "netsh", "advfirewall", "firewall", "add", "rule",
                f"name={name}", "dir=in", "action=allow", "protocol=TCP", f"localport={port}",
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            outputs.append((r.stdout or r.stderr or "").strip())
            ok = ok and r.returncode == 0
        if ok:
            return {"status": "ok", "message": f"已尝试放行端口: {', '.join(map(str, ports))}"}
        commands = "\n".join(
            f'netsh advfirewall firewall add rule name="llama-deploy {p}" dir=in action=allow protocol=TCP localport={p}'
            for p in ports
        )
        return {
            "status": "error",
            "message": "防火墙规则添加失败，可能需要以管理员身份运行。\n\n请在管理员 PowerShell 执行:\n" + commands + "\n\n" + "\n".join(outputs),
        }

    def get_server_status(self) -> dict:
        pid = None
        running = False
        if PID_FILE.exists():
            try:
                pid_text = PID_FILE.read_text(encoding="utf-8").strip()
                if pid_text.isdigit():
                    pid = int(pid_text)
                    running = pid_running(pid, "llama-server")
                if not running:
                    PID_FILE.unlink(missing_ok=True)
            except Exception:
                running = False
                PID_FILE.unlink(missing_ok=True)
        engine, loading = "llama.cpp", False
        ready = {}
        mode = read_server_mode()
        if not running and mode.get("engine") == "strata":
            ready = strata_engine.status(int(mode.get("port") or 8080))
            if ready or strata_engine.launcher_running(mode.get("pid")) or strata_engine.runtime_running():
                running, engine, loading = True, "strata", not ready
        config = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else {}
        ensure_compat_config(config)
        model_cfg = config.get("model", {})
        model_file = model_cfg.get("model_file", "")
        model_path = MODELS_DIR / model_file
        if model_file and not model_path.is_file():
            from run import resolve_model
            model_path = resolve_model(model_path, model_cfg) or model_path
        model_exists = bool(model_file and model_path.exists())
        model_actual_size = model_path.stat().st_size if model_exists else 0
        model_expected_size = int(model_cfg.get("model_size", 0) or 0)
        model_complete = bool(model_exists and model_actual_size > 1000)
        model_size_mismatch = bool(
            model_complete and model_expected_size and model_actual_size != model_expected_size
        )
        mmproj_file = model_cfg.get("mmproj_file", "")
        mmproj_path = MODELS_DIR / "vision" / mmproj_file if mmproj_file else None
        llama_info = get_llama_version()
        server_port = config.get("server", {}).get("port", 8080)
        lan_ips = get_lan_ips()
        status = {
            "server_running": running,
            "server_pid": pid if running else None,
            "server_engine": engine,
            "server_loading": loading,
            "model_deployed": model_complete,
            "model_exists": model_exists,
            "model_complete": model_complete,
            "model_size_mismatch": model_size_mismatch,
            "model_file": model_file,
            "model_size_mb": round(model_actual_size / (1024**2)) if model_actual_size else 0,
            "model_expected_size_mb": round(model_expected_size / (1024**2)) if model_expected_size else 0,
            "mmproj_deployed": mmproj_path is not None and mmproj_path.exists() and mmproj_path.stat().st_size > 1000,
            "mmproj_file": mmproj_file,
            "strata_qwen4": config.get("server", {}).get("engine") == "strata" and (
                model_path.name in STRATA_NATIVE_PACKS or strata_engine.is_qwen4_gguf(model_path)
            ),
            "strata_vision_active": engine == "strata" and bool(ready.get("images")),
            "strata_context": ready.get("max_context") if engine == "strata" else None,
            "host": config.get("server", {}).get("host", "0.0.0.0"),
            "port": server_port,
            "lan_ips": lan_ips,
            "lan_urls": [f"http://{ip}:{server_port}" for ip in lan_ips],
            "openai_urls": [f"http://{ip}:{server_port}/v1" for ip in lan_ips],
            "llama_version": llama_info.get("version", ""),
            "llama_build": llama_info.get("build", ""),
            "llama_binary": llama_info.get("binary", ""),
        }
        status.update(self._compat_status(config))
        return status

    def start_server(self, vision: bool = False, agent: bool = False):
        st = self.get_server_status()
        if st["server_running"]:
            return {"status": "error", "message": "服务器已在运行"}

        cmd = [sys.executable, str(BASE_DIR / "run.py"), "server", "--background"]
        if vision:
            cmd.append("--vision")
        if agent:
            cmd.append("--agent")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if sys.platform == "win32":
            env["PYTHONUTF8"] = "1"

        try:
            result = subprocess.run(
                cmd, capture_output=True, timeout=15,
                cwd=str(BASE_DIR), env=env,
            )
            output = result.stdout.decode('utf-8', errors='replace')
            err = result.stderr.decode('utf-8', errors='replace')

            mode = read_server_mode()
            if result.returncode == 0 and mode.get("engine") == "strata":
                port = parse_jsonc(CONFIG_FILE).get("server", {}).get("port", 8080)
                vision_note = "\n当前模型使用文本模式，已关闭图片输入" if vision and not mode.get("vision") else ""
                return {"status": "ok",
                        "message": f"Strata 正在加载模型（首次启动会下载引擎和准备模型文件）{vision_note}\n地址: http://localhost:{port}"}
            if result.returncode == 0 and PID_FILE.exists():
                pid = PID_FILE.read_text().strip()
                port = parse_jsonc(CONFIG_FILE).get("server", {}).get("port", 8080)
                return {
                    "status": "ok",
                    "message": f"服务器已启动 (PID: {pid})\n地址: http://localhost:{port}",
                }
            else:
                # 读取日志获取详细错误
                log_msg = ""
                log_file = BASE_DIR / ".llama-server.log"
                if log_file.exists():
                    try:
                        log_msg = log_file.read_text(encoding='utf-8')[-300:]
                    except Exception:
                        pass
                return {
                    "status": "error",
                    "message": f"启动失败:\n{output}\n{err}\n{log_msg}".strip(),
                }
        except subprocess.TimeoutExpired:
            # 15 秒超时，检查是否实际已启动
            if PID_FILE.exists():
                pid = PID_FILE.read_text().strip()
                return {"status": "ok", "message": f"服务器启动中 (PID: {pid})"}
            return {"status": "error", "message": "启动超时"}
        except Exception as e:
            return {"status": "error", "message": f"启动异常: {e}"}
    def stop_server(self):
        killed = False
        if read_server_mode().get("engine") == "strata":
            # run.py stop 也会结束仍在下载或加载中的 strata launch 进程
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
            subprocess.run([sys.executable, str(BASE_DIR / "run.py"), "stop"], capture_output=True,
                           timeout=300, cwd=str(BASE_DIR), env=env)
            return {"status": "ok", "message": "✅ 已停止 Strata"}

        # 方法1：按 PID 文件杀。先确认这个 PID 确实还是 llama-server ——
        # PID 会被系统复用，PID 文件过期时直接 kill 会打到无关进程上。
        if PID_FILE.exists():
            try:
                pid = int(PID_FILE.read_text().strip())
                if pid_running(pid, "llama-server"):
                    if platform.system() == "Windows":
                        subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                                       capture_output=True)
                    else:
                        os.kill(pid, signal.SIGTERM)
                    killed = True
            except Exception as exc:
                print(f"按 PID 停止失败: {exc}")
            PID_FILE.unlink(missing_ok=True)

        # 方法2：按进程名杀（确保彻底）
        try:
            if platform.system() == "Windows":
                result = subprocess.run(
                    ["taskkill", "/F", "/IM", "llama-server.exe"],
                    capture_output=True, text=True
                )
                if "SUCCESS" in (result.stdout or ""):
                    killed = True
            else:
                subprocess.run(["pkill", "-f", "llama-server"],
                               capture_output=True)
                killed = True
        except Exception:
            pass

        PID_FILE.unlink(missing_ok=True)

        # taskkill /F 只是发出终止请求，进程退出、显存归还还要一点时间。
        # 此时立刻重新启动，--fit 会看到偏少的空闲显存，把层挤到 CPU，
        # 吐字速度直接掉到满速的 1/3 左右 —— 所以等旧进程真正退出再返回。
        if killed:
            deadline = time.time() + 15
            while time.time() < deadline and llama_server_running():
                time.sleep(0.5)

        if killed:
            return {"status": "ok", "message": "✅ 服务器已停止（已清理所有 llama-server 进程）"}
        else:
            return {"status": "ok", "message": "ℹ️ 没有找到运行中的服务器"}
# ============================================================
#  模型库管理
# ============================================================

def llama_server_running() -> bool:
    """是否还有任何 llama-server 进程存活（不论是否由本管理器启动）。"""
    try:
        if platform.system() == "Windows":
            r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/NH"],
                               capture_output=True, text=True, timeout=5)
            return "llama-server.exe" in (r.stdout or "").lower()
        r = subprocess.run(["pgrep", "-f", "llama-server"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


class ModelLibrary:
    """管理本地已下载的模型"""

    @staticmethod
    def scan() -> list:
        """扫描 GGUF 和可启动的 Strata 原生包。"""
        models = []
        if not MODELS_DIR.exists():
            return models

        for f in ModelLibrary.model_files():
            qwen4 = strata_engine.is_qwen4_gguf(f)
            native = STRATA_NATIVE_PACKS.get(f.name)
            # 跳过 vision 子目录中的 mmproj 文件
            is_mmproj = "mmproj" in f.name.lower()
            rel_path = f.relative_to(MODELS_DIR)

            # 解析量化类型
            quant = native[0] if native else detect_quant(f.name)

            size = f.stat().st_size
            models.append({
                "filename": f.name,
                "path": str(rel_path),
                "full_path": str(f),
                "size_mb": round(size / (1024**2)),
                "size_gb": round(size / (1024**3), 2),
                "quant": quant,
                "is_mmproj": is_mmproj,
                "is_active": False,  # 下面会标记
                "required_engine": "strata" if native else
                                   "prism" if engines.prism_quant(f) else "upstream",
                "strata_native": bool(native),
                "strata_vision": qwen4 or bool(native),
            })

        # 标记当前激活的模型
        cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else {}
        active_model = cfg.get("model", {}).get("model_file", "")
        active_mmproj = cfg.get("model", {}).get("mmproj_file", "")

        for m in models:
            if not m["is_mmproj"] and m["filename"] == active_model:
                m["is_active"] = True
            if m["is_mmproj"] and m["filename"] == active_mmproj:
                m["is_active"] = True

        # 排序：激活的在前，然后按大小
        models.sort(key=lambda x: (not x["is_active"], x["is_mmproj"], -x["size_mb"]))
        return models

    @staticmethod
    def model_files():
        for path in (*MODELS_DIR.rglob("*.gguf"), *MODELS_DIR.rglob("*.strata")):
            if not path.is_file():
                continue
            name = path.name.casefold()
            original = MODELS_DIR / path.name
            if path.parent == MODELS_DIR / "qwen4-35b-a3b" and original.is_file() and original.samefile(path):
                continue
            if path.name in STRATA_NATIVE_PACKS:
                yield path
            elif (path.suffix.casefold() == ".gguf"
                  and not name.startswith("trunk40")
                  and not name.startswith("qwen4-35b-a3b-ple-")
                  and not (name.startswith("qwen4-35b-a3b-") and "-00002-of-" in name)):
                yield path

    @staticmethod
    def activate(filename: str, is_mmproj: bool = False) -> dict:
        """切换激活的模型，自动匹配 mmproj"""
        filename = local_model_name(filename)
        # 此前不做任何校验，可以把 model_file 写成任意字符串，
        # 直到启动服务时才报错。
        if not safe_model_name(filename):
            return {"status": "error", "message": "非法文件名"}
        if not any(f.name == filename for f in ModelLibrary.model_files()):
            return {"status": "error", "message": f"models/ 下找不到该文件: {filename}"}

        cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else default_config()
        model_cfg = cfg.setdefault("model", {})
        mmproj_map = model_cfg.setdefault("mmproj_map", {})
        mmproj_bindings = model_cfg.setdefault("mmproj_bindings", {})

        if not is_mmproj and (filename in STRATA_NATIVE_PACKS or strata_engine.is_qwen4_gguf(Path(filename))):
            configure_strata_qwen4(cfg, filename)
            save_config(cfg)
            return {"status": "ok", "message": f"✅ 已切换为: {filename}（Strata）"}

        if is_mmproj:
            active_model = local_model_name(model_cfg.get("model_file", ""))
            model_cfg["mmproj_file"] = ensure_paired_mmproj_alias(active_model, filename)
            if active_model:
                mmproj_bindings[active_model] = model_cfg["mmproj_file"]
            # 绑定到当前 repo
            repo = model_cfg.get("repo_id", "")
            if repo:
                mmproj_map[repo] = model_cfg["mmproj_file"]
            save_config(cfg)
            return {"status": "ok", "message": f"✅ 视觉模块已切换为: {model_cfg['mmproj_file']}"}
        else:
            # 保存旧 repo 的 mmproj 映射
            old_repo = model_cfg.get("repo_id", "")
            old_mmproj = model_cfg.get("mmproj_file", "")
            if old_repo and old_mmproj:
                mmproj_map[old_repo] = old_mmproj

            previous = model_cfg.get("model_file", "")
            if previous in STRATA_NATIVE_PACKS or strata_engine.is_qwen4_gguf(Path(previous)):
                cfg.setdefault("server", {})["engine"] = "llama.cpp"
            model_cfg["model_file"] = filename
            # 清除分片信息（激活单文件）
            model_cfg.pop("shard_files", None)
            model_cfg.pop("shard_count", None)

            # 尝试自动匹配 mmproj（优先按模型文件名匹配，避免跨架构复用）
            preferred = mmproj_bindings.get(filename, "")
            matched = find_matching_mmproj(filename, preferred)
            if matched:
                model_cfg["mmproj_file"] = matched
                mmproj_bindings[filename] = matched

            # 方法1：从 mmproj_map 中按文件名关键词匹配
            name_lower = filename.lower()
            for repo_key, mmproj_name in mmproj_map.items() if not matched else []:
                # 检查 repo 名和模型文件名是否有共同关键词
                repo_parts = repo_key.lower().replace("/", " ").replace("-", " ").split()
                for part in repo_parts:
                    if len(part) > 3 and part in name_lower and mmproj_matches_model(filename, mmproj_name):
                        mmproj_path = MODELS_DIR / "vision" / mmproj_name
                        if mmproj_path.exists() and mmproj_path.stat().st_size > 1000:
                            matched = mmproj_name
                            model_cfg["mmproj_file"] = matched
                            mmproj_bindings[filename] = matched
                            break
                if matched:
                    break

            if not matched:
                model_cfg["mmproj_file"] = ""

            save_config(cfg)
            msg = f"✅ 已切换为: {filename}"
            if engines.prism_quant(filename):
                msg += "\n此量化需要 Prism 专用引擎，请先运行 python deploy.py --install-prism"
            if matched:
                msg += f"\n👁️ 自动匹配视觉模块: {matched}"
            else:
                msg += "\n💡 如需视觉功能，请在模型市场下载对应的 mmproj"
            return {"status": "ok", "message": msg}

    @staticmethod
    def delete(filename: str) -> dict:
        """删除模型文件"""
        if not safe_model_name(filename):
            return {"status": "error", "message": "非法文件名"}

        # 逐个比对文件名，不用 rglob：rglob 会把 * ? [] 当通配符解析，
        # 传入 "*.gguf" 就会匹配到任意模型并删掉。
        found = None
        for candidate in ModelLibrary.model_files():
            if candidate.name == filename:
                found = candidate
                break

        if not found or not found.exists():
            return {"status": "error", "message": f"文件不存在: {filename}"}

        # 确认解析后的真实路径仍在 models/ 内（防符号链接逃逸）
        try:
            found.resolve().relative_to(MODELS_DIR.resolve())
        except ValueError:
            return {"status": "error", "message": "拒绝删除 models/ 之外的文件"}

        # 不允许删除当前激活的模型
        cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else {}
        active = cfg.get("model", {}).get("model_file", "")
        if filename == active:
            return {"status": "error", "message": "不能删除当前激活的模型，请先切换到其他模型"}

        size_mb = found.stat().st_size // (1024 * 1024)
        found.unlink()
        return {"status": "ok", "message": f"✅ 已删除: {filename} ({size_mb}MB)"}


model_lib = ModelLibrary()
deploy_mgr = DeployManager()


# ============================================================
#  HTTP Handler
# ============================================================

class APIHandler(http.server.SimpleHTTPRequestHandler):

    def log_message(self, format, *args):
        """安全的日志方法，不会因为类型错误崩溃"""
        try:
            msg = str(format) % args if args else str(format)
            if "/api/" in msg:
                sys.stderr.write(f"{self.address_string()} - [{self.log_date_time_string()}] {msg}\n")
        except Exception:
            pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        params = dict(urllib.parse.parse_qsl(parsed.query))

        if path == "/" or path == "/index.html":
            if not self._host_ok():
                self._deny("Host 头不是本机地址")
                return
            self._serve_html()
            return
        if not self._authorized():
            self._deny("缺少有效的管理器令牌，请从 http://localhost 页面操作")
            return

        if path == "/api/system":
            self._json_resp(get_system_info())
        elif path == "/api/config/default":
            # 前端不再自带一份默认值副本，统一以 default_config() 为准
            self._json_resp(default_config())
        elif path == "/api/config":
            cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else {}
            self._json_resp(cfg)
        elif path == "/api/search":
            src = params.get("source", "huggingface")
            q = params.get("q", "")
            lim = int(params.get("limit", "20"))
            if not q:
                self._json_resp({"error": "请输入搜索关键词"})
                return
            source = get_source(src)
            results = source.search(q, lim)
            self._json_resp({"results": results, "source": src})
        elif path.startswith("/api/files/"):
            repo_id = urllib.parse.unquote(path[len("/api/files/"):])
            src = params.get("source", "huggingface")
            try:
                source = get_source(src)
                files = source.list_files(repo_id)
                suggestions = []
                if isinstance(files, list) and not (files and isinstance(files[0], dict) and files[0].get("error")):
                    hw = get_system_info()
                    files, suggestions = smart_download.DownloadAdvisor.annotate_repo_files(
                        repo_id, files, smart_download.LocalBlobIndex(MODELS_DIR), hw=hw, source=src
                    )
                self._json_resp({"files": files, "suggestions": suggestions, "repo_id": repo_id})
            except Exception as e:
                self._json_resp({"files": [], "suggestions": [], "repo_id": repo_id, "error": str(e)})
        elif path == "/api/recommend":
            info = get_system_info()
            cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else default_config()
            self._json_resp(get_recommendations(
                info["ram_gb"], info["gpu_vram_mb"], info["gpu_vram_free_mb"],
                info["gpus"], cfg, deploy_mgr.get_server_status().get("server_running", False)))

        elif path == "/api/models":
            self._json_resp({"models": model_lib.scan()})

        elif path == "/api/status":
            self._json_resp(deploy_mgr.get_server_status())
        elif path == "/api/agents":
            self._json_resp(deploy_mgr.list_agents(params.get("cwd", "")))
        elif path == "/api/agents/sessions":
            try:
                limit = int(params.get("limit", "30") or 30)
            except ValueError:
                limit = 30
            self._json_resp(deploy_mgr.list_agent_sessions(params.get("agent", ""), params.get("cwd", ""), limit))
        elif path == "/api/llama/info":
            self._json_resp(get_engine_info(params.get("latest", "1") != "0"))
        elif path == "/api/strata/info":
            self._json_resp(deploy_mgr.strata_info())
        elif path == "/api/bench/reports":
            self._json_resp(bench_reports())
        elif path == "/api/deploy/log":
            since = int(params.get("since", "0"))
            self._json_resp(deploy_mgr.get_deploy_log(since))
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len).decode("utf-8") if content_len else "{}"
        try:
            data = json.loads(body) if body.strip() else {}
        except json.JSONDecodeError:
            data = {}

        if not self._authorized():
            self._deny("缺少有效的管理器令牌，请从 http://localhost 页面操作")
            return

        if path == "/api/config":
            save_config(data)
            self._json_resp({"status": "ok", "message": "配置已保存"})
        elif path == "/api/config/model":
            cfg = parse_jsonc(CONFIG_FILE) if CONFIG_FILE.exists() else default_config()
            model_cfg = cfg.setdefault("model", {})
            mmproj_map = model_cfg.setdefault("mmproj_map", {})
            mmproj_bindings = model_cfg.setdefault("mmproj_bindings", {})

            old_repo = model_cfg.get("repo_id", "")
            old_mmproj = model_cfg.get("mmproj_file", "")
            new_repo = data.get("repo_id", old_repo)

            resp_extra = {}
            filename = local_model_name(data.get("model_file", ""))
            if data.get("source") == "strata":
                if filename not in STRATA_NATIVE_PACKS and filename.casefold() not in STRATA_GGUF_FILES:
                    self._json_resp({"status": "error", "message": "请选择已接入的 Strata 模型"})
                    return
                configure_strata_qwen4(cfg, filename)
                save_config(cfg)
                self._json_resp({"status": "ok", "message": "已选择 Strata 模型，可到部署管理下载权重和配套文件"})
                return
            elif filename and (old_repo == STRATA_NATIVE_REPO or (
                    cfg.get("server", {}).get("engine") == "strata"
                    and strata_engine.is_qwen4_gguf(Path(model_cfg.get("model_file", ""))))):
                cfg.setdefault("server", {})["engine"] = "llama.cpp"

            # 保存当前 repo 的 mmproj 映射（切换前先记住）
            if old_repo and old_mmproj:
                mmproj_map[old_repo] = old_mmproj

            # 更新基本字段
            if "repo_id" in data:
                model_cfg["repo_id"] = data["repo_id"]
            if "source" in data:
                model_cfg["source"] = data["source"]
            if "model_file" in data:
                remote_model_file = data.get("model_repo_file", data["model_file"])
                model_cfg["model_file"] = local_model_name(data["model_file"])
                model_cfg["model_repo_file"] = remote_model_file
                if "model_size" in data:
                    model_cfg["model_size"] = data.get("model_size", 0)
                if "model_sha256" in data:
                    model_cfg["model_sha256"] = data.get("model_sha256", "")
                if "model_download_url" in data:
                    model_cfg["model_download_url"] = data.get("model_download_url", "")
                if "shard_file_sizes" in data:
                    model_cfg["shard_file_sizes"] = data.get("shard_file_sizes", {})
                if "shard_file_hashes" in data:
                    model_cfg["shard_file_hashes"] = data.get("shard_file_hashes", {})

            # 视觉模块处理
            if data.get("bind_mmproj"):
                # 用户手动选了 mmproj，绑定到当前 repo
                mmproj_remote = data.get("mmproj_repo_file", data.get("mmproj_file", ""))
                active_model = local_model_name(model_cfg.get("model_file", ""))
                model_cfg["mmproj_file"] = paired_mmproj_name(
                    active_model, data.get("mmproj_file", "") or mmproj_remote
                )
                model_cfg["mmproj_repo_file"] = mmproj_remote
                if "mmproj_size" in data:
                    model_cfg["mmproj_size"] = data.get("mmproj_size", 0)
                if "mmproj_sha256" in data:
                    model_cfg["mmproj_sha256"] = data.get("mmproj_sha256", "")
                if "mmproj_download_url" in data:
                    model_cfg["mmproj_download_url"] = data.get("mmproj_download_url", "")
                bound_mmproj = model_cfg["mmproj_file"]
                mmproj_map[new_repo] = bound_mmproj
                if active_model and bound_mmproj:
                    mmproj_bindings[active_model] = bound_mmproj
                if bound_mmproj:
                    resp_extra["mmproj_matched"] = bound_mmproj
            elif "mmproj_file" in data:
                mmproj_remote = data.get("mmproj_repo_file", data["mmproj_file"])
                active_model = local_model_name(model_cfg.get("model_file", ""))
                model_cfg["mmproj_file"] = paired_mmproj_name(
                    active_model, data["mmproj_file"] or mmproj_remote
                )
                model_cfg["mmproj_repo_file"] = mmproj_remote
                if "mmproj_size" in data:
                    model_cfg["mmproj_size"] = data.get("mmproj_size", 0)
                if "mmproj_download_url" in data:
                    model_cfg["mmproj_download_url"] = data.get("mmproj_download_url", "")
                if model_cfg["mmproj_file"]:
                    mmproj_map[new_repo] = model_cfg["mmproj_file"]
                    if active_model:
                        mmproj_bindings[active_model] = model_cfg["mmproj_file"]
                    resp_extra["mmproj_matched"] = model_cfg["mmproj_file"]

            # 切换主模型时自动匹配 mmproj
            if data.get("auto_match_mmproj") and "mmproj_file" not in data and ("model_file" in data or new_repo != old_repo):
                active_model = model_cfg.get("model_file", "")
                preferred = mmproj_bindings.get(local_model_name(active_model), "")
                matched = find_matching_mmproj(active_model, preferred) or mmproj_map.get(new_repo, "")
                if matched:
                    # 检查文件是否真的存在
                    mmproj_path = MODELS_DIR / "vision" / matched
                    if mmproj_path.exists() and mmproj_path.stat().st_size > 1000 and mmproj_matches_model(active_model, matched):
                        model_cfg["mmproj_file"] = matched
                        mmproj_bindings[local_model_name(active_model)] = matched
                        resp_extra["mmproj_matched"] = matched
                    else:
                        model_cfg["mmproj_file"] = ""
                        model_cfg.pop("mmproj_size", None)
                        resp_extra["mmproj_cleared"] = True
                else:
                    model_cfg["mmproj_file"] = ""
                    model_cfg.pop("mmproj_size", None)
                    resp_extra["mmproj_cleared"] = True

            if "mmproj_use_xet" in data:
                model_cfg["mmproj_use_xet"] = data["mmproj_use_xet"]

            # 分片信息
            if "shard_files" in data:
                model_cfg["shard_files"] = data["shard_files"]
                model_cfg["shard_count"] = data.get("shard_count", len(data["shard_files"]))
                if "shard_download_urls" in data:
                    model_cfg["shard_download_urls"] = data.get("shard_download_urls", {})
                if "shard_file_hashes" in data:
                    model_cfg["shard_file_hashes"] = data.get("shard_file_hashes", {})
            elif "model_file" in data and "shard_files" not in data:
                model_cfg.pop("shard_files", None)
                model_cfg.pop("shard_count", None)
                model_cfg.pop("shard_download_urls", None)
                model_cfg.pop("shard_file_hashes", None)

            save_config(cfg)
            resp = {"status": "ok", "message": "模型配置已更新"}
            resp.update(resp_extra)
            self._json_resp(resp)
        elif path == "/api/deploy":
            self._json_resp(deploy_mgr.start_deploy())
        elif path == "/api/llama/update":
            self._json_resp(deploy_mgr.upgrade_llama())
        elif path == "/api/strata/update":
            self._json_resp(deploy_mgr.upgrade_strata())
        elif path == "/api/llama/rollback":
            self._json_resp(deploy_mgr.rollback_llama())
        elif path == "/api/agents/close":
            self._json_resp(deploy_mgr.close_agents(stop_server=bool(data.get("stop_server", True))))
        elif path == "/api/agents/launch":
            self._json_resp(deploy_mgr.launch_agent(
                str(data.get("agent", "")),
                str(data.get("cwd", "")),
                bool(data.get("vision")),
                str(data.get("shell", "auto") or "auto"),
                str(data.get("session_id", "") or ""),
                str(data.get("session_file", "") or ""),
                bool(data.get("resume_last", False)),
            ))
        elif path == "/api/server/start":
            vision = data.get("vision", False)
            self._json_resp(deploy_mgr.start_server(vision))
        elif path == "/api/server/stop":
            self._json_resp(deploy_mgr.stop_server())
        elif path == "/api/gateway/start":
            self._json_resp(deploy_mgr.start_gateway())
        elif path == "/api/gateway/stop":
            self._json_resp(deploy_mgr.stop_gateway())
        elif path == "/api/lan/publish":
            self._json_resp(deploy_mgr.publish_lan())
        elif path == "/api/lan/firewall":
            self._json_resp(deploy_mgr.open_firewall())

        elif path == "/api/models/activate":
            filename = data.get("filename", "")
            is_mmproj = data.get("is_mmproj", False)
            self._json_resp(model_lib.activate(filename, is_mmproj))
        elif path == "/api/models/delete":
            filename = data.get("filename", "")
            self._json_resp(model_lib.delete(filename))

        else:
            self.send_response(404)
            self.end_headers()

    def do_OPTIONS(self):
        # 管理界面与 API 同源，不需要跨域。此前发 Allow-Origin:* 且无鉴权，
        # 等于允许任意网页读写本机管理器（读配置、改配置、删模型、启停进程）。
        self.send_response(204)
        self.end_headers()

    # ── 访问控制 ─────────────────────────────────────────────────────────────
    def _origin_ok(self) -> bool:
        """拒绝跨站请求：浏览器无法伪造 Origin/Sec-Fetch-Site，据此挡掉 CSRF。"""
        site = self.headers.get("Sec-Fetch-Site")
        if site and site not in ("same-origin", "same-site", "none"):
            return False
        origin = self.headers.get("Origin")
        if origin:
            host = urllib.parse.urlparse(origin).netloc
            if host and host != self.headers.get("Host"):
                return False
        return True

    def _host_ok(self) -> bool:
        """挡 DNS rebinding：只接受回环地址或本机实际网卡地址作为 Host。"""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if not host:
            return True
        if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
            return True
        return host in set(get_lan_ips()) | {SERVER_HOST}

    def _authorized(self) -> bool:
        if not self._host_ok() or not self._origin_ok():
            return False
        # 页面加载时注入的一次性令牌；外站脚本读不到它，因此无法冒充。
        token = self.headers.get("X-Manager-Token") or ""
        return hmac.compare_digest(token, SESSION_TOKEN)

    def _deny(self, reason: str):
        self._json_resp({"status": "error", "message": f"拒绝访问：{reason}"}, status=403)

    def _json_resp(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", len(body))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _serve_html(self):
        # 令牌只随页面本体下发；同源脚本读得到，跨站脚本读不到。
        html = HTML_PAGE.replace("__MANAGER_TOKEN__", SESSION_TOKEN).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", len(html))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(html)


# ============================================================
#  完整 HTML 页面
# ============================================================

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>llama-deploy 管理器</title>
<style>
:root {
  --bg:#0f1117;--bg2:#1a1d27;--bg3:#252832;--text:#e4e4e7;--text2:#a1a1aa;--text3:#71717a;
  --primary:#3b82f6;--primary-hover:#2563eb;--primary-bg:#1e3a5f;
  --green:#22c55e;--green-bg:#14532d;--red:#ef4444;--red-bg:#450a0a;
  --yellow:#eab308;--yellow-bg:#422006;--border:#2e3140;--radius:10px;
}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,"Noto Sans SC","Microsoft YaHei",sans-serif;
     background:var(--bg);color:var(--text);line-height:1.6}
a{color:var(--primary);text-decoration:none}
.app{display:flex;min-height:100vh}
.sidebar{width:220px;background:var(--bg2);border-right:1px solid var(--border);
         padding:20px 0;flex-shrink:0;position:fixed;height:100vh;overflow-y:auto}
.main{margin-left:220px;flex:1;padding:24px 32px;max-width:1200px}
.logo{padding:0 20px 20px;border-bottom:1px solid var(--border);margin-bottom:12px}
.logo h1{font-size:20px;display:flex;align-items:center;gap:8px}
.logo span{font-size:12px;color:var(--text3)}
.nav-item{display:flex;align-items:center;gap:10px;padding:10px 20px;cursor:pointer;
          color:var(--text2);transition:all 0.2s;font-size:14px}
.nav-item:hover{background:var(--bg3);color:var(--text)}
.nav-item.active{background:var(--primary-bg);color:var(--primary);border-right:3px solid var(--primary)}
.nav-item .icon{font-size:18px;width:24px;text-align:center}
.sys-info{padding:16px 20px;border-top:1px solid var(--border);font-size:12px;
          color:var(--text3);position:absolute;bottom:0;width:100%}
.sys-info div{margin:3px 0}
.page{display:none}.page.active{display:block}
.page-title{font-size:22px;font-weight:600;margin-bottom:20px;display:flex;align-items:center;gap:10px}
.card{background:var(--bg2);border:1px solid var(--border);border-radius:var(--radius);
      padding:20px;margin-bottom:16px}
.card-title{font-size:16px;font-weight:600;margin-bottom:12px;display:flex;align-items:center;gap:8px}
.search-bar{display:flex;gap:10px;margin-bottom:20px}
.search-bar input{flex:1;padding:10px 16px;background:var(--bg3);border:1px solid var(--border);
                  border-radius:var(--radius);color:var(--text);font-size:14px;outline:none}
.search-bar input:focus{border-color:var(--primary)}
.search-bar select{padding:10px 12px;background:var(--bg3);border:1px solid var(--border);
                   border-radius:var(--radius);color:var(--text);font-size:14px}
.btn{padding:8px 18px;border-radius:var(--radius);border:none;cursor:pointer;font-size:14px;
     font-weight:500;transition:all 0.2s;display:inline-flex;align-items:center;gap:6px}
.btn-primary{background:var(--primary);color:white}
.btn-primary:hover{background:var(--primary-hover)}
.btn-success{background:var(--green);color:white}
.btn-danger{background:var(--red);color:white}
.btn-ghost{background:transparent;border:1px solid var(--border);color:var(--text2)}
.btn-ghost:hover{background:var(--bg3);color:var(--text)}
.btn-sm{padding:5px 12px;font-size:12px}
.btn:disabled{opacity:0.5;cursor:not-allowed}
.tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:500}
.tag-blue{background:var(--primary-bg);color:var(--primary)}
.tag-green{background:var(--green-bg);color:var(--green)}
.tag-red{background:var(--red-bg);color:var(--red)}
.tag-yellow{background:var(--yellow-bg);color:var(--yellow)}
.model-list{display:grid;gap:12px}
.model-card{background:var(--bg3);border:1px solid var(--border);border-radius:var(--radius);
            padding:16px;cursor:pointer;transition:all 0.2s}
.model-card:hover{border-color:var(--primary);transform:translateY(-1px)}
.model-card .name{font-weight:600;font-size:15px;margin-bottom:6px}
.model-card .meta{display:flex;gap:12px;color:var(--text3);font-size:12px;margin-bottom:8px}
.model-card .tags{display:flex;gap:4px;flex-wrap:wrap}
.file-table{width:100%;border-collapse:collapse}
.file-table th{text-align:left;padding:10px 12px;color:var(--text3);font-size:12px;
               border-bottom:1px solid var(--border);font-weight:500}
.file-table td{padding:10px 12px;border-bottom:1px solid var(--border);font-size:13px}
.file-table tr:hover{background:var(--bg3)}
.ram-bar{height:6px;border-radius:3px;background:var(--bg);overflow:hidden;width:100px}
.ram-bar-fill{height:100%;border-radius:3px;transition:width 0.3s}
.form-group{margin-bottom:16px}
.form-label{display:block;font-size:13px;color:var(--text2);margin-bottom:4px}
.form-hint{font-size:11px;color:var(--text3);margin-top:2px}
.form-input{width:100%;padding:8px 12px;background:var(--bg3);border:1px solid var(--border);
            border-radius:6px;color:var(--text);font-size:14px;outline:none}
.form-input:focus{border-color:var(--primary)}
.form-row{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.form-toggle{display:flex;align-items:center;gap:8px;cursor:pointer}
.toggle-switch{width:40px;height:22px;background:var(--bg);border-radius:11px;
               position:relative;transition:0.3s;border:1px solid var(--border)}
.toggle-switch.on{background:var(--primary);border-color:var(--primary)}
.toggle-switch::after{content:'';position:absolute;width:16px;height:16px;border-radius:50%;
                      background:white;top:2px;left:2px;transition:0.3s}
.toggle-switch.on::after{left:20px}
.log-box{background:#0a0c10;border:1px solid var(--border);border-radius:var(--radius);
         padding:16px;font-family:"JetBrains Mono","Fira Code",monospace;font-size:13px;
         max-height:400px;overflow-y:auto;white-space:pre-wrap;color:#8b949e;line-height:1.8}
.log-box .log-ok{color:var(--green)}.log-box .log-err{color:var(--red)}
.log-box .log-warn{color:var(--yellow)}.log-box .log-info{color:var(--primary)}
.status-dot{width:10px;height:10px;border-radius:50%;display:inline-block}
.status-dot.green{background:var(--green);box-shadow:0 0 6px var(--green)}
.status-dot.red{background:var(--red)}
.status-dot.yellow{background:var(--yellow);animation:pulse 1.5s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.4}}
.loading{display:inline-block;width:16px;height:16px;border:2px solid var(--border);
         border-top-color:var(--primary);border-radius:50%;animation:spin 0.8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.empty{text-align:center;padding:40px;color:var(--text3)}
.empty .icon{font-size:48px;margin-bottom:12px}
.modal-overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,0.7);z-index:100;
               align-items:center;justify-content:center;padding:20px}
.modal-overlay.show{display:flex}
.modal-box{background:var(--bg2);border:1px solid var(--border);border-radius:12px;
           max-width:900px;width:100%;max-height:80vh;overflow:auto;padding:24px}
/* 宽表格在窄屏必须能自己横向滚动，否则会把整页撑出横向滚动条 */
.table-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.file-table{min-width:520px}

@media(max-width:1024px){
  .main{padding:20px 24px}
}
@media(max-width:768px){
  .sidebar{width:60px}.sidebar .nav-text,.sidebar .logo span{display:none}
  .main{margin-left:60px;padding:16px}
  .form-row{grid-template-columns:1fr}
  /* 此前这里是 .sys-info{display:none}：窄屏下把显存预算这类最该看的信息
     整块藏掉了。改为收进侧栏底部之外单独成块，仍然可见。 */
  .sys-info{position:static;padding:12px 16px;font-size:11px}
}
@media(max-width:560px){
  /* 手机竖屏：侧栏变顶部横向导航，主内容整宽 */
  .sidebar{position:static;width:100%;height:auto;border-right:none;
    border-bottom:1px solid var(--border);display:flex;align-items:center;
    overflow-x:auto;padding:0 8px}
  .sidebar .logo{padding:10px 8px}
  .sidebar .nav-item{white-space:nowrap;padding:10px 12px;flex:0 0 auto}
  .sys-info{display:none}          /* 顶部横向导航里塞不下，系统页仍可查看 */
  body{flex-direction:column}
  .main{margin-left:0;padding:12px;max-width:100%}
  .card{padding:14px}
  .modal-content{width:96vw;max-height:88vh}
  .btn{padding:8px 12px}
}
</style>
</head>
<body>
<div class="app">
  <nav class="sidebar" role="tablist" aria-label="主导航">
    <div class="logo"><h1>🦙 <span>llama-deploy</span></h1><span>智能管理器</span></div>
    <div class="nav-item active" role="tab" tabindex="0" aria-selected="true" onclick="switchPage('market',this)">
      <span class="icon">🔍</span><span class="nav-text">模型市场</span></div>
    <div class="nav-item" role="tab" tabindex="0" aria-selected="false" onclick="switchPage('library',this)">
      <span class="icon">📚</span><span class="nav-text">模型库</span></div>
    <div class="nav-item" role="tab" tabindex="0" aria-selected="false" onclick="switchPage('config',this)">
      <span class="icon">⚙️</span><span class="nav-text">配置编辑</span></div>
    <div class="nav-item" role="tab" tabindex="0" aria-selected="false" onclick="switchPage('deploy',this)">
      <span class="icon">🚀</span><span class="nav-text">部署管理</span></div>
    <div class="nav-item" role="tab" tabindex="0" aria-selected="false" onclick="switchPage('system',this)">
      <span class="icon">📊</span><span class="nav-text">系统信息</span></div>
    <div class="sys-info" id="sidebarInfo"></div>
  </nav>

  <div class="main">
    <!-- 模型市场 -->
    <div id="page-market" class="page active">
      <div class="page-title">🔍 模型市场</div>
      <div class="card">
        <div class="search-bar">
          <select id="searchSource" onchange="onSourceChange()">
            <optgroup label="🌍 国际">
              <option value="strata">Strata</option>
              <option value="huggingface">🤗 HuggingFace</option>
              <option value="gguf">🔥 GGUF精选发布者</option>
              <option value="unsloth">⚡ Unsloth精选</option>
            </optgroup>
            <optgroup label="🇨🇳 国内加速">
              <option value="hf_mirror" selected>🪞 HF镜像(推荐·国内)</option>
              <option value="modelscope">🏠 魔搭社区(ModelScope)</option>
              <option value="giteeai">🔴 Gitee AI</option>
            </optgroup>
          </select>
          <input type="text" id="searchInput" placeholder="搜索模型，例如：qwen3、llama3、gemma、deepseek..."
                 onkeydown="if(event.key==='Enter')doSearch()">
          <button class="btn btn-primary" onclick="doSearch()">🔍 搜索</button>
        </div>
        <div id="sourceHint" style="font-size:12px;color:var(--text3);padding:4px 0 8px">
          🪞 HF镜像：HuggingFace 国内加速，速度快，资源与官方同步
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px">
          <span style="font-size:12px;color:var(--text3);align-self:center">快捷搜索：</span>
          <button class="btn btn-ghost btn-sm" onclick="quickStrata()">Qwen4 Strata</button>
          <button class="btn btn-ghost btn-sm" onclick="quickSearch('qwen3')">Qwen3</button>
          <button class="btn btn-ghost btn-sm" onclick="quickSearch('deepseek')">DeepSeek</button>
          <button class="btn btn-ghost btn-sm" onclick="quickSearch('llama3')">LLaMA3</button>
          <button class="btn btn-ghost btn-sm" onclick="quickSearch('gemma3')">Gemma3</button>
          <button class="btn btn-ghost btn-sm" onclick="quickSearch('glm4')">GLM4</button>
          <button class="btn btn-ghost btn-sm" onclick="quickSearch('mistral')">Mistral</button>
          <button class="btn btn-ghost btn-sm" onclick="quickSearch('phi4')">Phi-4</button>
        </div>
        <div id="ramHint" class="card" style="padding:12px;margin-bottom:16px;display:none"></div>
        <div id="searchResults" class="model-list">
          <div class="empty"><div class="icon">🔍</div>输入关键词搜索 GGUF 或 Strata 模型<br>
          <span style="font-size:13px;color:var(--text3)">推荐国内用户选「🪞 HF镜像」，速度更快</span></div>
        </div>
      </div>
      <div id="fileModal" class="modal-overlay" onclick="if(event.target===this)closeFileModal()">
        <div class="modal-box">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px">
            <div>
              <h3 id="fileModalTitle">选择模型文件</h3>
              <div id="fileModalSubtitle" style="font-size:12px;color:var(--text3);margin-top:2px"></div>
            </div>
            <button class="btn btn-ghost btn-sm" onclick="closeFileModal()">✕ 关闭</button>
          </div>
          <div id="fileModalTabs" style="display:flex;gap:6px;margin-bottom:12px;border-bottom:1px solid var(--border);padding-bottom:10px">
            <button class="btn btn-sm" id="tabAll" onclick="filterFiles('all')" style="background:var(--primary);color:#fff">全部</button>
            <button class="btn btn-ghost btn-sm" id="tabMain" onclick="filterFiles('main')">主模型</button>
            <button class="btn btn-ghost btn-sm" id="tabMmproj" onclick="filterFiles('mmproj')">视觉模块</button>
            <span style="margin-left:auto;font-size:12px;color:var(--text3);align-self:center">
              ✅ 可同时勾选主模型+视觉模块一键下载
            </span>
          </div>
          <div id="fileSuggestions" style="display:none;margin-bottom:12px;padding:10px 12px;border-radius:8px;background:rgba(99,102,241,.08);border:1px solid rgba(99,102,241,.28);font-size:12px"></div>
          <div id="fileModalContent"></div>
          <div id="fileModalFooter" style="display:none;margin-top:14px;padding-top:12px;border-top:1px solid var(--border)">
            <div id="selectedSummary" style="font-size:13px;color:var(--text2);margin-bottom:10px"></div>
            <div style="display:flex;gap:8px">
              <button class="btn btn-primary" onclick="confirmMultiSelect()">⬇️ 设为待部署并下载</button>
              <button class="btn btn-ghost btn-sm" onclick="clearSelection()">✕ 取消选择</button>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- 模型库 -->
    <div id="page-library" class="page">
      <div class="page-title">📚 模型库</div>
      <div class="card">
        <div class="card-title" style="display:flex;align-items:center">
          <span>📦 已下载的模型</span>
          <button class="btn btn-ghost btn-sm" onclick="refreshLibrary()" style="margin-left:auto">🔄 刷新</button>
        </div>
        <div id="libraryContent">加载中...</div>
      </div>
      <div class="card" style="padding:12px;font-size:13px;color:var(--text3)">
        💡 在「模型市场」下载新模型后，自动出现在这里。点「激活」切换当前使用的模型，需重启服务器生效。
      </div>
    </div>

    <!-- 配置编辑 -->
    <div id="page-config" class="page">
      <div class="page-title">⚙️ 配置编辑</div>
      <div class="card">
        <div class="card-title">📦 模型配置</div>
        <div class="form-group">
          <label class="form-label" for="cfg-repo_id">仓库 ID (repo_id)</label>
          <input class="form-input" id="cfg-repo_id" placeholder="例如：unsloth/Qwen3.5-0.8B-GGUF">
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-model_file">模型文件 (model_file)</label>
            <input class="form-input" id="cfg-model_file" placeholder="例如：Qwen3.5-0.8B-Q4_K_M.gguf">
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-mmproj_file">视觉模块 (mmproj_file)</label>
            <input class="form-input" id="cfg-mmproj_file" placeholder="留空则不启用视觉功能">
          </div>
        </div>
      </div>
      <div class="card">
        <div class="card-title">🌐 下载配置</div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-hf_mirror">HuggingFace 镜像</label>
            <input class="form-input" id="cfg-hf_mirror" placeholder="https://hf-mirror.com">
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-github_mirror">GitHub 镜像</label>
            <input class="form-input" id="cfg-github_mirror" placeholder="可选；留空使用 GitHub 官方直链">
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-dl_connections">并发分段数 (Range 多线程)</label>
            <input class="form-input" id="cfg-dl_connections" type="number" min="1" max="16" value="8">
            <div class="form-hint">默认 8 线程并发断点下载；支持断点续传、尾段窃取与镜像自动切换</div>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-dl_reuse_local">复用本地同指纹文件</label>
            <select class="form-input" id="cfg-dl_reuse_local">
              <option value="true">开启 — 自动硬链接跨版本共享分片 / mmproj（零流量、零额外占盘）</option>
              <option value="false">关闭 — 每次均重新下载</option>
            </select>
          </div>
        </div>
      </div>
       <div class="card">
        <div class="card-title">🎮 GPU 配置</div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-gpu_backend">计算后端</label>
            <select class="form-input" id="cfg-gpu_backend">
              <option value="auto">auto — 自动检测（推荐）</option>
              <option value="cuda">cuda — NVIDIA CUDA</option>
              <option value="vulkan">vulkan — 通用 GPU</option>
              <option value="cpu">cpu — 仅 CPU</option>
            </select>
            <div class="form-hint">auto 自动检测：CUDA > Vulkan > CPU</div>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-gpu_layers_preset">GPU 卸载层数</label>
            <select class="form-input" id="cfg-gpu_layers_preset" onchange="onGpuLayerPreset()">
              <option value="-1">🤖 自动（推荐）— 根据模型大小和显存自动计算</option>
              <option value="99">💪 全部卸载 — 强制全部放入 GPU（小模型用）</option>
              <option value="0">🚫 不使用 GPU — 纯 CPU 运行</option>
              <option value="custom">🔧 手动指定层数</option>
            </select>
            <input class="form-input" id="cfg-gpu_layers" type="number" value="-1"
                   style="display:none;margin-top:4px" placeholder="输入层数">
            <div class="form-hint" id="gpuLayersHint">自动模式：系统会根据模型大小和可用显存计算最佳层数，大模型自动部分卸载</div>
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-multi_gpu">多 GPU 策略（CUDA）</label>
            <select class="form-input" id="cfg-multi_gpu">
              <option value="auto">auto — 按模型大小自动选择（推荐）</option>
              <option value="off">off — 只使用主 GPU</option>
              <option value="force">force — 使用多张 GPU</option>
            </select>
            <div class="form-hint">auto：模型及目标上下文预计能放入所选主卡时使用单卡，需要更多显存时再分配到多卡。force 需要至少两张可用 CUDA 显卡。</div>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-main_gpu">主 GPU</label>
            <select class="form-input" id="cfg-main_gpu"><option value="auto">auto — 按可用显存选择</option></select>
            <div class="form-hint">编号来自 NVIDIA 设备列表；配置文件也支持 GPU UUID。显示器、TTS、VRM 等程序占用的显存会影响计划。</div>
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-split_mode">多卡拆分方式</label>
            <select class="form-input" id="cfg-split_mode">
              <option value="layer">layer — 按层拆分（推荐）</option>
              <option value="row">row — 按行拆分</option>
            </select>
            <div class="form-hint">layer 通常适合作为起点；row 的表现取决于设备互联和模型，需实测速度。</div>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-tensor_split">自定义显存分配权重</label>
            <input class="form-input" id="cfg-tensor_split" placeholder="留空自动，例如 2,1">
            <div class="form-hint">按引擎设备顺序填入逗号分隔的非负数，至少一个大于 0，每张候选显卡一个值。2,1 表示约 2:1；不表示 GiB，也不合并物理显存。</div>
          </div>
        </div>
        <div class="form-group">
          <label class="form-label" for="cfg-gpu_reserve_mb">每张 GPU 额外预留显存（MiB）</label>
          <input class="form-input" id="cfg-gpu_reserve_mb" type="number" min="0" step="1" value="1024">
          <div class="form-hint">多卡规划默认每卡额外预留 1024 MiB。与 TTS、VRM 等共用 GPU 时可提高；规划依据当前可用显存，后续其他程序仍可能继续占用。</div>
        </div>
        <div class="form-group">
          <label class="form-label" for="cfg-flash_attn">Flash Attention</label>
          <div class="form-toggle" onclick="toggleSwitch('cfg-flash_attn')">
            <div class="toggle-switch on" id="cfg-flash_attn"></div>
            <span>启用（减少显存占用，推荐开启）</span>
          </div>
        </div>
        <div id="gpuDetectInfo" style="margin-top:8px;padding:10px;background:var(--bg3);border-radius:6px;font-size:13px"></div>
        <div id="gpuPlanInfo" style="margin-top:8px;padding:10px;background:var(--bg3);border-radius:6px;font-size:13px" aria-live="polite"></div>
        <div id="gpuGuide" style="margin-top:8px;padding:10px;background:var(--bg3);border-radius:6px;font-size:12px;color:var(--text3);display:none"></div>
      </div>
      <div class="card">
        <div class="card-title">🖥️ 服务器配置</div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-port">监听端口</label>
            <input class="form-input" id="cfg-port" type="number" value="8080">
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-threads">CPU 线程数 (0=自动)</label>
            <input class="form-input" id="cfg-threads" type="number" value="0">
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-ctx_size">上下文长度（token）</label>
            <input class="form-input" id="cfg-ctx_size" type="number" min="0" step="1" value="0" list="ctx-sizes">
            <datalist id="ctx-sizes">
              <option value="0">自动</option>
              <option value="65536">64K</option>
              <option value="131072">128K</option>
              <option value="262144">256K</option>
            </datalist>
            <div class="form-hint">设置为 0 时，Strata Qwen4 使用 128K，llama.cpp 按显存自动拟合。修改后重启模型服务生效。</div>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-reasoning_budget">思考预算 (tokens)</label>
            <input class="form-input" id="cfg-reasoning_budget" type="number" value="512">
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-max_tokens">命令行聊天输出预算（token）</label>
            <input class="form-input" id="cfg-max_tokens" type="number" min="-1" step="1" value="2048">
            <div class="form-hint">用于 llama.cpp 命令行聊天。API 输出预算由调用方设置。</div>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-thinking">思考模式</label>
            <div class="form-toggle" onclick="toggleSwitch('cfg-thinking')">
              <div class="toggle-switch" id="cfg-thinking"></div>
              <span>enable_thinking</span>
            </div>
          </div>
        </div>
      </div>
      <div class="card">
        <div class="card-title">🎛️ 采样参数</div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-temperature">Temperature</label>
            <input class="form-input" id="cfg-temperature" type="number" step="0.1" value="0.7">
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-top_k">Top-K</label>
            <input class="form-input" id="cfg-top_k" type="number" value="20">
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-top_p">Top-P</label>
            <input class="form-input" id="cfg-top_p" type="number" step="0.05" value="0.8">
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-presence_penalty">Presence Penalty</label>
            <input class="form-input" id="cfg-presence_penalty" type="number" step="0.1" value="1.5">
          </div>
        </div>
      </div>
      <div class="card">
        <div class="card-title">🎯 使用场景（推荐从这里选）</div>
        <div class="form-hint">按用途选一套配置，会自动填好下方「高级性能」里的各项参数；点「保存配置」并重启模型服务后生效。
          括号里是参考数据（RTX 5060 Ti 16GB + Qwen3.8-27B UD-IQ4_XS 实测），不同显卡和模型会有差异。
          「一键启动 Agent」会自动使用长上下文配置，不受这里影响。</div>
        <div id="presetCards" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin-top:10px"></div>
      </div>
      <div class="card">
        <div class="card-title">⚡ 高级性能</div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-performance_profile">性能策略</label>
            <select class="form-input" id="cfg-performance_profile">
              <option value="speed">极速（MTP 推测解码）</option>
              <option value="balanced">平衡（q8 KV，输出逐字节无损）</option>
              <option value="quality">质量（f16 KV）</option>
              <option value="compatible">兼容（老旧显卡/驱动）</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-fit_target_mb">GPU 预留显存 MB（0=自动）</label>
            <input class="form-input" id="cfg-fit_target_mb" type="number" min="0" value="0">
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-spec_type">Speculative / MTP</label>
            <select class="form-input" id="cfg-spec_type">
              <option value="auto">跟随性能策略（极速档开 MTP）</option>
              <option value="ngram">ngram（无损、不占显存）</option>
              <option value="draft-mtp">draft-mtp（最快，需额外显存）</option>
              <option value="off">关闭</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-spec_draft_n_max">MTP 草稿长度</label>
            <input class="form-input" id="cfg-spec_draft_n_max" type="number" value="2">
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-cache_type_k">KV Cache K</label>
            <select class="form-input" id="cfg-cache_type_k">
              <option value="auto">自动</option><option value="f16">f16</option><option value="q8_0">q8_0</option><option value="q4_0">q4_0</option><option value="q4_1">q4_1</option><option value="iq4_nl">iq4_nl</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-cache_type_v">KV Cache V</label>
            <select class="form-input" id="cfg-cache_type_v">
              <option value="auto">自动</option><option value="f16">f16</option><option value="q8_0">q8_0</option><option value="q4_0">q4_0</option><option value="q4_1">q4_1</option><option value="iq4_nl">iq4_nl</option>
            </select>
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-n_cpu_moe">前 N 层 MoE 放 CPU</label>
            <input class="form-input" id="cfg-n_cpu_moe" type="number" value="0">
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-kv_unified">统一 KV</label>
            <div class="form-toggle" onclick="toggleSwitch('cfg-kv_unified')">
              <div class="toggle-switch on" id="cfg-kv_unified"></div>
              <span>kv_unified</span>
            </div>
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-engine">推理引擎</label>
            <select class="form-input" id="cfg-engine">
              <option value="llama.cpp">llama.cpp（所有模型）</option>
              <option value="strata">Strata（Flash-Next / Qwen4-35B-A3B）</option>
            </select>
            <div class="form-hint">Qwen4-35B-A3B 支持原生 Compact、Balanced、Ultra 和 Unsloth GGUF 系列。首次启动会准备引擎和配套文件。</div>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-qwen4_drafting">Qwen4 MTP 草稿加速</label>
            <select class="form-input" id="cfg-qwen4_drafting">
              <option value="auto">自动</option>
              <option value="on">开启</option>
              <option value="off">关闭</option>
            </select>
            <div class="form-hint">应用于 Strata 的 Qwen4 模型，保存后重启模型服务生效。</div>
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-qwen4_effort">Qwen4 思考强度（Effort）</label>
            <select class="form-input" id="cfg-qwen4_effort">
              <option value="auto">自动（跟随 enable_thinking）</option>
              <option value="off">Off（直接回答）</option>
              <option value="low">Low（轻量思考）</option>
              <option value="high">High（标准深度思考）</option>
              <option value="xhigh">X-High（极限推理）</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-qwen4_kv">Qwen4 KV 缓存精度</label>
            <select class="form-input" id="cfg-qwen4_kv">
              <option value="auto">自动（≤256K 用 int8，&gt;256K 用 q4_0）</option>
              <option value="int8">int8（高速且与 fp16 同质）</option>
              <option value="q4_0">q4_0（超长上下文省一半显存）</option>
              <option value="k8v4">k8v4（混合精度，适合原生档位）</option>
              <option value="fp16">fp16（无压缩基准）</option>
            </select>
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-qwen4_loop">Qwen4 Loop 二次思考（2 steps）</label>
            <select class="form-input" id="cfg-qwen4_loop">
              <option value="off">关闭（高速模式，保留 MTP）</option>
              <option value="on">开启（高质量精思模式，需 147MB Loop 文件）</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-qwen4_multi_gpu">Qwen4 多卡协同（GGUF）</label>
            <select class="form-input" id="cfg-qwen4_multi_gpu">
              <option value="auto">自动（按实测最优拓扑）</option>
              <option value="off">单主卡优先（避免慢速 PCIe 副卡拖累）</option>
              <option value="on">开启副卡协同（主卡 + Helper 分担专家）</option>
            </select>
          </div>
        </div>
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="cfg-qwen38_preset">Qwen3.8 Flash-Next 专属预设</label>
            <select class="form-input" id="cfg-qwen38_preset">
              <option value="off">关闭，使用通用配置</option>
              <option value="fast_quality">高速高质量（主卡 + 自动最大专家缓存）</option>
            </select>
            <div class="form-hint">仅针对 Qwen3.8 Flash-Next。主模型放在空闲显存最大的卡，其余显卡承载视觉模块；上下文为 0 时按 65536 启动。启用时自动开启思考模式、使用 f16 KV，并关闭实验性 MTP；不会修改其他模型或保存覆盖通用参数。</div>
          </div>
          <div class="form-group">
            <label class="form-label" for="cfg-qwen38_moe_cache_mib">Qwen3.8 专家缓存 MiB</label>
            <input class="form-input" id="cfg-qwen38_moe_cache_mib" type="number" min="0" max="32768" step="512" value="0">
            <div class="form-hint">0 = 自动用满主卡余量（推荐，缓存越大越快）；手动值超出余量时会自动降低，避免显存溢出崩溃。</div>
          </div>
        </div>
      </div>
      <div style="display:flex;gap:10px;margin-top:10px">
        <button class="btn btn-primary" onclick="saveConfig()">💾 保存配置</button>
        <button class="btn btn-ghost" onclick="loadConfig()">🔄 重新加载</button>
        <button class="btn btn-ghost" onclick="resetConfig()">↩️ 恢复默认</button>
      </div>
    </div>

    <!-- 部署管理 -->
    <div id="page-deploy" class="page">
      <div class="page-title">🚀 部署管理</div>
      <div class="card">
        <div class="card-title">📡 当前状态</div>
        <div id="statusContent">加载中...</div>
      </div>
      <div class="card">
        <div class="card-title">🔧 操作</div>
        <div style="display:flex;gap:10px;flex-wrap:wrap">
          <button class="btn btn-primary" onclick="startDeploy()" id="btnDeploy">📦 一键部署</button>
          <button class="btn btn-success" onclick="startServer(false)">▶️ 启动服务器</button>
          <button class="btn btn-success" onclick="startServer(true)">👁️ 启动视觉服务</button>
          <button class="btn btn-danger" onclick="stopServer()">⏹️ 停止服务器</button>
        </div>
      </div>
      <div class="card">
        <div class="card-title">🧩 推理引擎（llama.cpp）</div>
        <div id="engineContent">加载中...</div>
        <div class="form-hint">升级会自动选择与本机显卡、驱动最匹配的包（RTX 50 优先 CUDA 13 原生 sm_120），
          并在确认新引擎能识别 GPU 后才替换；失败自动回滚，成功后保留上一版本可随时一键回退。</div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:12px">
          <button class="btn btn-primary" onclick="upgradeLlama()" id="btnUpgradeLlama">⬆️ 一键升级到最新</button>
          <button class="btn btn-ghost" onclick="rollbackLlama()" id="btnRollbackLlama" disabled>↩️ 回退到上一版本</button>
        </div>
      </div>
      <div class="card">
        <div class="card-title">🧩 推理引擎（Strata）</div>
        <div id="strataContent">加载中...</div>
        <div class="form-hint">从 Strata 官方签名更新源升级引擎与控制程序；新引擎先试启动，失败自动保留当前版本。
          首次使用请在「配置」里把推理引擎选为 Strata 并启动一次服务，会自动安装。</div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:12px">
          <button class="btn btn-primary" onclick="upgradeStrata()" id="btnUpgradeStrata" disabled>⬆️ 一键升级 Strata</button>
        </div>
      </div>
      <div class="card">
        <div class="card-title">🤖 一键启动 Agent（本地模型）<span id="agentWinCount" class="tag tag-blue" style="display:none;margin-left:auto"></span></div>
        <div class="form-hint">自动启动模型服务与兼容网关，并在新终端窗口打开所选工具（支持 PowerShell 7 / Windows PowerShell / CMD）。
          只对打开的窗口生效、使用独立配置目录，不改动官方配置和登录；平时直接运行 claude / codex / gemini 等仍走官方通道。</div>
        <div class="form-row" style="margin-top:10px">
          <div class="form-group" style="margin-bottom:8px">
            <label class="form-label" for="agentCwd">工作目录（agent 在这里读写代码）</label>
            <div style="display:flex;gap:6px">
              <input class="form-input" id="agentCwd" type="text" placeholder="例如 I:\llama-deploy\workspace" onchange="onAgentCwdChange()">
              <button class="btn btn-ghost btn-sm" type="button" onclick="resetAgentCwd()" title="恢复默认隔离工作目录">📁 默认</button>
            </div>
          </div>
          <div class="form-group" style="margin-bottom:8px">
            <label class="form-label" for="agentShell">终端类型（快捷方式环境）</label>
            <select class="form-input" id="agentShell" onchange="onAgentShellChange()">
              <option value="auto">自动选择推荐终端</option>
            </select>
          </div>
        </div>
        <label style="display:flex;gap:8px;align-items:center;margin-bottom:10px;cursor:pointer">
          <input type="checkbox" id="agentVision" checked> 允许看图（截图、操作桌面软件、视频画面等）：视觉模块放 CPU，不占显存、不缩上下文，每张图多花几秒
        </label>
        <div class="form-hint" style="margin-bottom:8px">按用途选：要准 → <b>Codex</b>；要快 → <b>OpenCode</b>；
          想边聊边确认 → <b>Qwen Code</b>；只改代码 → <b>Aider</b>。每张卡片支持「新对话」与「选择历史记录继续」。</div>
        <div id="agentButtons" style="display:flex;gap:10px;flex-wrap:wrap">加载中...</div>
        <div id="agentSessionPanel" style="display:none;margin-top:12px;background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:12px">
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px">
            <strong id="agentSessionTitle">历史聊天记录</strong>
            <input class="form-input" id="agentSessionFilter" type="text" placeholder="按标题或目录筛选..." oninput="renderAgentSessions()" style="flex:1;min-width:160px;padding:5px 10px;font-size:12px">
            <button class="btn btn-ghost btn-sm" type="button" onclick="refreshAgentSessions()">🔄 刷新</button>
            <button class="btn btn-ghost btn-sm" type="button" onclick="closeAgentSessions()">✕ 关闭</button>
          </div>
          <div id="agentSessionList" style="max-height:300px;overflow-y:auto;display:grid;gap:8px"></div>
        </div>
        <div id="agentState" class="form-hint" style="margin-top:8px"></div>
        <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap">
          <button class="btn btn-ghost" type="button" onclick="closeAgents(false)">🪟 仅关闭 agent 窗口</button>
          <button class="btn btn-ghost" type="button" onclick="closeAgents(true)">⏹️ 关闭窗口并释放显存</button>
        </div>
        <details style="margin-top:14px" ontoggle="if(this.open)loadBench()">
          <summary style="cursor:pointer;font-weight:600">📊 测试题组结果（最近几次 agent_bench）</summary>
          <div class="form-hint" style="margin:6px 0">分数是自动检查通过的项数；每次运行的完整明细在对应目录的 report.md。
            运行：<code>python agent_bench/run_bench.py</code></div>
          <div id="benchContent">加载中...</div>
        </details>
      </div>
      <div class="card">
        <div class="card-title">🌐 局域网与兼容网关</div>
        <div id="lanContent">加载中...</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px">
          <button class="btn btn-primary" onclick="publishLan()">📡 发布到局域网</button>
          <button class="btn btn-success" onclick="startGateway()">🔌 启动兼容网关</button>
          <button class="btn btn-danger" onclick="stopGateway()">⏹️ 停止网关</button>
          <button class="btn btn-ghost" onclick="openFirewall()">🛡️ 放行防火墙</button>
        </div>
      </div>
      <div class="card">
        <div class="card-title">📋 部署日志</div>
        <div class="log-box" id="deployLog">等待操作...</div>
      </div>
    </div>

    <!-- 系统信息 -->
    <div id="page-system" class="page">
      <div class="page-title">📊 系统信息</div>
      <div id="systemInfo">加载中...</div>
    </div>
  </div>
</div>

<script>
var sysInfo={},currentConfig={},logPollTimer=null,logLineCount=0;
function stopLogPolling(){if(logPollTimer){clearInterval(logPollTimer);logPollTimer=null}}
var deviceRec=null;   // /api/recommend 的结果，renderFiles 判定显存是否装得下时复用

// 模型源返回的 id / 作者 / 文件名会被直接拼进 innerHTML。HuggingFace 官方
// repo id 字符集受限，但管理器同时支持 ModelScope / Gitee / 用户可配置镜像，
// 恶意或被劫持的源可借此注入脚本，故一律转义。
function esc(v){
  return String(v==null?'':v)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}
// 供 onclick="fn(...)" 这类内联属性使用。属性值会先被 HTML 解码再当 JS 解析，
// 所以必须先转成合法的 JS 字符串字面量（含引号），再做 HTML 属性转义。
// 用 JSON.stringify 生成字面量，避免手写反斜杠转义出错。
function escArg(v){
  return esc(JSON.stringify(String(v==null?'':v)));
}
var MANAGER_TOKEN='__MANAGER_TOKEN__';
async function api(url,method,body){
  try{
    var opts={method:method||'GET',headers:{
      'Content-Type':'application/json',
      'X-Manager-Token':MANAGER_TOKEN
    },credentials:'same-origin'};
    if(body)opts.body=JSON.stringify(body);
    var r=await fetch(url,opts);
    var data;
    try{ data=await r.json(); }catch(e){ data=null; }
    // 此前只 return r.json()，从不看状态码：服务端返回 404/500 只要 body 是
    // 合法 JSON 就会被当成正常数据继续渲染。
    if(!r.ok){
      var msg=(data&&(data.message||data.error))||('HTTP '+r.status+' '+r.statusText);
      if(r.status===403) msg+='（请刷新页面重新获取管理器令牌）';
      return {error:msg,status:r.status};
    }
    return data===null?{error:'服务端返回了非 JSON 内容'}:data;
  }catch(e){return{error:e.message}}
}

function switchPage(name,el){
  document.querySelectorAll('.page').forEach(function(p){p.classList.remove('active')});
  document.querySelectorAll('.nav-item').forEach(function(n){
    n.classList.remove('active'); n.setAttribute('aria-selected','false');
  });
  document.getElementById('page-'+name).classList.add('active');
  if(el){el.classList.add('active'); el.setAttribute('aria-selected','true')}
  if(name==='library')refreshLibrary();
}
// 导航项加了 tabindex，就必须支持键盘激活，否则只能用鼠标
document.addEventListener('keydown',function(e){
  if(e.key!=='Enter'&&e.key!==' ')return;
  var el=document.activeElement;
  if(el&&el.classList&&el.classList.contains('nav-item')){e.preventDefault();el.click()}
});

function formatNum(n){if(!n)return'0';if(n>=1e6)return(n/1e6).toFixed(1)+'M';if(n>=1e3)return(n/1e3).toFixed(1)+'K';return String(n)}

function onGpuLayerPreset(){
  var sel=document.getElementById('cfg-gpu_layers_preset');
  var inp=document.getElementById('cfg-gpu_layers');
  var hint=document.getElementById('gpuLayersHint');
  var v=sel.value;
  if(v==='custom'){
    inp.style.display='block';
    inp.value=inp.value==='99'||inp.value==='-1'?'20':inp.value;
    hint.textContent='手动指定要卸载到 GPU 的层数，数字越大 GPU 占用越多';
  }else{
    inp.style.display='none';
    inp.value=v;
    if(v==='-1')hint.textContent='自动模式：系统会根据模型大小和可用显存计算最佳层数，大模型自动部分卸载';
    else if(v==='99')hint.textContent='全部层放入 GPU，如果显存不足会启动失败（适合小模型）';
    else if(v==='0')hint.textContent='完全不使用 GPU，仅用 CPU 运算（最慢但最稳定）';
  }
}

function toggleSwitch(id){document.getElementById(id).classList.toggle('on')}
function setVal(id,v){var e=document.getElementById(id);if(e)e.value=v!=null?v:''}
function getVal(id){var e=document.getElementById(id);return e?e.value.trim():''}
function getNum(id,d){var v=parseInt(getVal(id));return isNaN(v)?d:v}
function getFloat(id,d){var v=parseFloat(getVal(id));return isNaN(v)?d:v}
function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,function(c){return{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]})}
function firstLanIp(st){return ((st.lan_ips&&st.lan_ips[0])||location.hostname||'127.0.0.1')}
function copyText(txt){navigator.clipboard.writeText(txt).then(function(){showToast('已复制')}).catch(function(){prompt('复制以下内容',txt)})}

async function init(){
  sysInfo=await api('/api/system');
  renderHardwareSummary();
  await loadDefaultCfg();
  await loadConfig();
  pollStatus();loadEngineInfo();loadStrataInfo();loadAgents();
  // 支持 #deploy 这类地址直接打开对应页面（可收藏）
  var hashPage=location.hash.replace('#','');
  if(hashPage&&document.getElementById('page-'+hashPage)){
    var navEl=Array.prototype.filter.call(document.querySelectorAll('.nav-item'),function(n){
      return (n.getAttribute('onclick')||'').indexOf("'"+hashPage+"'")>=0})[0];
    switchPage(hashPage,navEl);
  }
  document.addEventListener('change',function(e){if(e.target&&e.target.id&&e.target.id.indexOf('cfg-')===0)renderPresets()});
  await refreshDeviceRecommendations(false);
}

function gpuInventoryHtml(info){
  var gpus=info.gpus||[];
  if(!gpus.length){
    return info.gpu_name?'<strong>'+esc(info.gpu_name)+'</strong> · 显存: '+((info.gpu_vram_mb||0)/1024).toFixed(1)+' GiB':
      '<span class="tag tag-yellow">未检测到 GPU</span>';
  }
  return gpus.map(function(g){
    return '<div style="margin:4px 0"><strong>GPU '+esc(g.index)+' · '+esc(g.name)+'</strong> · 总显存: '+
      ((g.vram_mb||0)/1024).toFixed(1)+' GiB · 当前可用: '+
      (g.free_known===false?'未知':((g.vram_free_mb||0)/1024).toFixed(1)+' GiB')+
      (g.uuid?'<div class="form-hint" style="overflow-wrap:anywhere">'+esc(g.uuid)+'</div>':'')+'</div>';
  }).join('');
}

function populateMainGpuOptions(value){
  var sel=document.getElementById('cfg-main_gpu');if(!sel)return;
  var selected=String(value==null?'auto':value),seen=selected==='auto';
  var options='<option value="auto">auto — 按可用显存选择</option>';
  (sysInfo.gpus||[]).forEach(function(g){
    if(String(g.index)===selected)seen=true;
    options+='<option value="'+esc(g.index)+'">GPU '+esc(g.index)+' · '+esc(g.name)+'</option>';
  });
  // 保留离线设备或按 UUID 保存的选择，避免打开页面后静默改成 auto。
  if(!seen)options+='<option value="'+esc(selected)+'">已配置: '+esc(selected)+'</option>';
  sel.innerHTML=options;sel.value=selected;
}

function gpuPlanHtml(rec){
  var error=rec&&(rec.error||(rec.gpu_plan&&rec.gpu_plan.error));
  if(error)return '<strong>GPU 计划暂不可用</strong><div class="form-hint">'+esc(error)+'</div>';
  var plan=rec&&rec.gpu_plan;
  if(!plan)return '<div class="form-hint">GPU 分配详情见模型启动日志；修改配置后请保存并重启模型服务。</div>';
  var mode=plan.use_multi_gpu?'多 GPU':(plan.main_gpu==null?'未分配 CUDA GPU':'单 GPU');
  var primary=plan.primary_index!=null?plan.primary_index:plan.main_gpu;
  var split=Array.isArray(plan.tensor_split)?plan.tensor_split.join(', '):(plan.tensor_split||'');
  var names=(plan.device_names||[]).map(esc).join(' + ');
  return '<strong>当前配置计划：'+mode+'</strong>'+
    (names?' · '+names:'')+
    (primary!=null&&primary!==''?'<div>主 GPU: '+esc(primary)+'</div>':'')+
    (plan.use_multi_gpu&&plan.split_mode?'<div>拆分方式: '+esc(plan.split_mode)+'</div>':'')+
    (plan.use_multi_gpu&&split?'<div>分配权重: '+esc(split)+'</div>':'')+
    (plan.notes||[]).map(function(n){return '<div class="form-hint">• '+esc(n)+'</div>'}).join('')+
    '<div class="form-hint">依据已保存的配置和当前设备估算；实际显存、上下文和速度以模型启动及实测为准。修改后请保存，并重启模型服务。</div>';
}

function renderHardwareSummary(){
  document.getElementById('sidebarInfo').innerHTML=
    '<div>💻 '+esc(sysInfo.os)+' '+esc(sysInfo.arch)+'</div>'+
    '<div>🧠 内存: '+sysInfo.ram_gb+'GB</div>'+
    '<div>💾 磁盘: '+sysInfo.disk_free_gb+'GB 可用</div>'+
    '<div>⚡ CPU: '+sysInfo.cpu_count+' 核</div>'+
    ((sysInfo.gpus||[]).length?'<div>🎮 '+sysInfo.gpus.length+' 张 GPU</div>':
      (sysInfo.gpu_name?'<div>🎮 '+esc(sysInfo.gpu_name)+'</div>':'<div>🎮 无独显</div>'));
  var gpuEl=document.getElementById('gpuDetectInfo');
  if(gpuEl)gpuEl.innerHTML=gpuInventoryHtml(sysInfo);
}

async function refreshDeviceRecommendations(refreshHardware){
  if(refreshHardware){
    var info=await api('/api/system');
    if(info&&!info.error){sysInfo=info;renderHardwareSummary();populateMainGpuOptions(getVal('cfg-main_gpu'))}
  }
  // 由后端读取已保存的 GPU 策略和模型，避免旧单卡查询参数覆盖多卡预算。
  var rec=await api('/api/recommend');
  if(!rec||rec.error){
    deviceRec=rec||{error:'无法读取 GPU 建议'};
    var planEl=document.getElementById('gpuPlanInfo');
    if(planEl)planEl.innerHTML=gpuPlanHtml(deviceRec);
    var staleHint=document.getElementById('ramHint');if(staleHint)staleHint.style.display='none';
    updateSystemPage();
    return;
  }
  deviceRec=rec;
  var hint=document.getElementById('ramHint');
  if(rec&&rec.tips){
    hint.style.display='block';
    hint.innerHTML='<div style="font-size:13px"><strong>💡 设备: '+sysInfo.ram_gb+'GB 内存'+
      ((sysInfo.gpus||[]).length?' + '+sysInfo.gpus.length+' 张 GPU':(sysInfo.gpu_name?' + '+esc(sysInfo.gpu_name):''))+
      '</strong>'+
      (rec.gpu_max_model_gb
        ?' · 估算权重预算: <span class="tag tag-blue">约 '+rec.gpu_max_model_gb+' GiB</span>'
        :' · 推荐量化: <span class="tag tag-green">'+esc(rec.recommended_quant)+'</span>')+
      ' · 参考 ctx: <span class="tag tag-yellow">'+rec.recommended_ctx+'</span>'+
      '<br><span style="color:var(--text3)">'+(rec.tips||[]).map(esc).join(' · ')+'</span></div>';
  }
  var planEl=document.getElementById('gpuPlanInfo');if(planEl)planEl.innerHTML=gpuPlanHtml(rec);
  var guideEl=document.getElementById('gpuGuide');
  if(guideEl&&sysInfo.gpu_name){
    guideEl.style.display='block';
    guideEl.innerHTML='<strong>💡 显存规划参考：</strong><br>'+
      '• auto 优先使用所选主卡；模型放不下时才启用多卡。多卡不保证更快。<br>'+
      '• 权重、KV cache、视觉投影与计算缓冲区都占显存；可用上下文还受模型结构影响。<br>'+
      '• 与 TTS、VRM 共用设备时请提高每卡预留，并用实际工作负载验证。';
  }
  updateSystemPage();
}

// 各源的提示文字
var SOURCE_HINTS = {
  'strata':      'Strata · 搜索 Qwen4 的原生档位和兼容 GGUF 量化',
  'huggingface': '🌍 HuggingFace 官方：资源最全，国内可能需要代理',
  'hf_mirror':   '🪞 HF镜像：HuggingFace 国内加速，速度快，与官方同步',
  'huggingface_mirror': '🪞 HF镜像：HuggingFace 国内加速，速度快，与官方同步',
  'modelscope':  '🏠 魔搭社区：阿里巴巴运营，中文模型丰富，国内速度极快',
  'gguf':        '🔥 GGUF精选：bartowski / unsloth / mradermacher 等知名量化发布者',
  'unsloth':     '⚡ Unsloth精选：高质量动态量化(Dynamic GGUF)，推理速度更快',
  'giteeai':     '🔴 Gitee AI：国内自研平台，中文模型收录完整，访问无障碍',
};

function onSourceChange(){
  var src = document.getElementById('searchSource').value;
  var hint = document.getElementById('sourceHint');
  if(hint) hint.textContent = SOURCE_HINTS[src] || '';
}

function quickStrata(){
  document.getElementById('searchSource').value='strata';
  onSourceChange();
  quickSearch('Qwen4');
}

function quickSearch(kw){
  document.getElementById('searchInput').value = kw;
  doSearch();
}

// ===== 搜索 =====
async function doSearch(){
  var q = document.getElementById('searchInput').value.trim();
  var source = document.getElementById('searchSource').value;
  if(!q) return;
  var c = document.getElementById('searchResults');
  c.innerHTML = '<div class="empty"><div class="loading"></div><br>搜索中...</div>';
  var data = await api('/api/search?q='+encodeURIComponent(q)+'&source='+encodeURIComponent(source));
  if(data.error){c.innerHTML='<div class="empty"><div class="icon">❌</div>'+esc(data.error)+'</div>';return}
  var results = (data.results||[]).filter(function(m){
    return m&&m.id&&m.id!=='undefined'&&String(m.id).length>1;
  });
  if(!results.length){
    c.innerHTML='<div class="empty"><div class="icon">🔍</div>未找到相关模型<br>'+
      '<span style="color:var(--text3)">建议换一个关键词，或切换到其他源试试</span></div>';
    return;
  }
  var srcForFiles = data.source || source;
  c.innerHTML = results.map(function(m){
    var id = m.id || '';
    // 提取关键标签：架构/大小/格式
    var keyTags = (m.tags||[]).filter(function(t){
      if(typeof t!=='string') return false;
      t = t.toLowerCase();
      return (t==='gguf'||t==='strata')||t.match(/^\d+b$/)||t.match(/^(text-generation|conversational|chat|instruct|vision)$/);
    }).slice(0,5);
    var tagHtml = keyTags.map(function(t){
      var cls = t==='gguf'?'tag-green':t.match(/^\d+b$/)?'tag-yellow':'tag-blue';
      return '<span class="tag '+cls+'">'+esc(t)+'</span>';
    }).join('');
    // 提取模型大小（从名字中匹配 7B/13B/70B 等）
    var sizeMatch = id.match(/[_\-](\d+\.?\d*[bBmMkK])[_\-\s.]/);
    var sizeTag = sizeMatch ? '<span class="tag tag-yellow">'+sizeMatch[1].toUpperCase()+'</span>' : '';
    // 发布者
    var author = m.author||id.split('/')[0]||'';
    return '<div class="model-card" onclick="showFiles('+escArg(id)+','+escArg(srcForFiles||'')+')">'+
      '<div class="name" style="display:flex;align-items:center;gap:8px">'+
        '<span>'+esc(id)+'</span>'+sizeTag+
      '</div>'+
      '<div class="meta">'+
        (author?'<span>👤 '+esc(author)+'</span>':'')+
        '<span>⬇️ '+formatNum(m.downloads||0)+'</span>'+
        '<span>❤️ '+formatNum(m.likes||0)+'</span>'+
        (m.updated?'<span>📅 '+esc(String(m.updated||'').slice(0,10))+'</span>':'')+
        '<span style="color:var(--text3)">📦 '+esc(m.source||srcForFiles)+'</span>'+
      '</div>'+
      '<div class="tags">'+tagHtml+'</div>'+
    '</div>';
  }).join('');
}

// ===== 文件选择（支持多选 + 标签过滤）=====
var _allFiles = [], _visibleFiles = [], _curRepo = '', _curSrc = '', _selectedMain = null, _selectedMmproj = null, _selectedMmprojAuto = false;

async function showFiles(repoId, source){
  _curRepo = repoId; _curSrc = source;
  _selectedMain = null; _selectedMmproj = null; _selectedMmprojAuto = false;
  var modal = document.getElementById('fileModal');
  modal.classList.add('show');
  document.getElementById('fileModalTitle').textContent = repoId;
  var sub = document.getElementById('fileModalSubtitle');
  if(sub) sub.textContent = '来源：' + source;
  document.getElementById('fileModalContent').innerHTML =
    '<div class="empty"><div class="loading"></div><br>加载文件列表...</div>';
  var sugBox = document.getElementById('fileSuggestions');
  if(sugBox){ sugBox.style.display='none'; sugBox.innerHTML=''; }
  var footer = document.getElementById('fileModalFooter');
  if(footer) footer.style.display = 'none';

  var data = await api('/api/files/'+encodeURIComponent(repoId)+'?source='+encodeURIComponent(source));
  if(!data || data.error){
    document.getElementById('fileModalContent').innerHTML =
      '<div class="empty"><div class="icon">❌</div>'+(data?data.error:'请求失败')+
      '<br><br><a href="https://huggingface.co/'+repoId+'" target="_blank" class="btn btn-ghost btn-sm">🔗 HuggingFace</a> '+
      '<a href="https://www.modelscope.cn/models/'+repoId+'" target="_blank" class="btn btn-ghost btn-sm">🔗 ModelScope</a>'+
      '<a href="https://ai.gitee.com/'+repoId+'" target="_blank" class="btn btn-ghost btn-sm">🔗 Gitee AI</a></div>';
    return;
  }
  _allFiles = (data.files||[]).filter(function(f){return f&&f.filename&&!f.error});
  if(sugBox && data.suggestions && data.suggestions.length){
    sugBox.innerHTML = '<div style="font-weight:600;margin-bottom:6px;color:var(--primary)">💡 智能下载与关联建议</div>' +
      data.suggestions.map(function(s){
        var btn = s.filename ? ' <button class="btn btn-ghost btn-sm" style="padding:2px 8px;font-size:11px" onclick="selectSuggestedFile('+escArg(s.filename)+')">一键勾选</button>' : '';
        return '<div style="margin-top:4px;line-height:1.5">• <b>'+esc(s.title)+'</b>'+(s.detail?'：<span style="color:var(--text2)">'+esc(s.detail)+'</span>':'')+btn+'</div>';
      }).join('');
    sugBox.style.display = 'block';
  }
  if(!_allFiles.length){
    document.getElementById('fileModalContent').innerHTML =
      '<div class="empty"><div class="icon">📭</div>未找到可用权重<br>'+
      '<a href="https://huggingface.co/'+repoId+'" target="_blank" class="btn btn-ghost btn-sm" style="margin-top:8px">🔗 在 HuggingFace 查看</a></div>';
    return;
  }
  // 显示 tab 统计
  var mainCount = _allFiles.filter(function(f){return !f.is_mmproj}).length;
  var mmprojCount = _allFiles.filter(function(f){return f.is_mmproj}).length;
  document.getElementById('tabMain').textContent = '主模型(' + mainCount + ')';
  document.getElementById('tabMmproj').textContent = '视觉模块(' + mmprojCount + ')';
  if(mmprojCount===0) document.getElementById('tabMmproj').style.opacity='0.4';
  filterFiles('all');
}

function filterFiles(tab){
  // 更新 tab 按钮样式
  ['all','main','mmproj'].forEach(function(t){
    var btn = document.getElementById('tab' + t.charAt(0).toUpperCase() + t.slice(1));
    if(btn){ btn.style.background = t===tab?'var(--primary)':''; btn.style.color = t===tab?'#fff':''; btn.className = t===tab?'btn btn-sm':'btn btn-ghost btn-sm'; }
  });
  var files = _allFiles;
  if(tab==='main') files = _allFiles.filter(function(f){return !f.is_mmproj});
  if(tab==='mmproj') files = _allFiles.filter(function(f){return f.is_mmproj});
  renderFiles(files);
}

function renderFiles(files){
  _visibleFiles = files || [];
  var QUANT_COLOR = {
    'F32':'tag-blue','F16':'tag-blue','BF16':'tag-blue',
    'Q8_0':'tag-green','Q8_K_XL':'tag-green','Q8_K_L':'tag-green',
    'Q6_K':'tag-green','Q6_K_XL':'tag-green','Q6_K_L':'tag-green','Q6_K_M':'tag-green',
    'Q5_K_M':'tag-green','Q5_K_S':'tag-green','Q5_K_XL':'tag-green','Q5_K':'tag-green',
    'Q4_K_M':'tag-yellow','Q4_K_S':'tag-yellow','Q4_K_XL':'tag-yellow','Q4_K':'tag-yellow',
    'Q4_0':'tag-yellow','Q4_1':'tag-yellow','MXFP4_MOE':'tag-yellow','MXFP4':'tag-yellow',
    'IQ4_XS':'tag-yellow','IQ4_NL':'tag-yellow',
    'Q3_K_XL':'tag-red','Q3_K_L':'tag-red','Q3_K_M':'tag-red','Q3_K_S':'tag-red','Q3_K':'tag-red',
    'IQ3_M':'tag-red','IQ3_S':'tag-red','IQ3_XS':'tag-red','IQ3_XXS':'tag-red',
    'Q2_K':'tag-red','Q2_K_S':'tag-red','Q2_K_XL':'tag-red',
    'IQ2_M':'tag-red','IQ2_S':'tag-red','IQ2_XS':'tag-red','IQ2_XXS':'tag-red',
    'IQ1_M':'tag-red','IQ1_S':'tag-red','TQ1_0':'tag-red','TQ2_0':'tag-red',
  };
  // 困惑度数据来自本项目实测（同架构 2B 模型，统一 imatrix，留出评测集），
  // 详见 docs/performance-tuning.md 第 7 节。百分比为相对 BF16 的劣化。
  var QUANT_TIP = {
    'F16':'全精度，质量最佳，文件最大','BF16':'全精度，质量最佳，文件最大','F32':'未量化，体积极大',
    'Q8_0':'几乎无损，文件很大','Q6_K':'质量极佳，约 6.6bpw',
    'Q5_K_M':'质量佳，约 5.5bpw','Q5_K_S':'质量佳，略小于 Q5_K_M',
    'Q4_K_M':'质量/体积均衡（实测 +2.5% 困惑度）','Q4_K_S':'略小于 Q4_K_M（+2.9%）',
    'Q4_0':'老格式，同体积下不如 Q4_K_M','Q4_1':'老格式，同体积下不如 Q4_K_M',
    'IQ4_XS':'体积比 Q4_K_M 小约 12%，质量几乎持平（+3.1%）；显存吃紧时的首选',
    'IQ4_NL':'非线性 4bit，质量接近 Q4_K_M',
    'MXFP4_MOE':'MoE 专用 4bit 浮点格式','MXFP4':'4bit 浮点格式',
    'Q3_K_XL':'3bit 档，质量下降明显（Q3 档实测 +9.7%）',
    'Q3_K_M':'质量损失明显（+9.7%），显存实在不够才用',
    'Q3_K_L':'3bit 档，质量下降明显','Q3_K_S':'3bit 档，质量下降明显',
    'IQ3_M':'3bit iQuant，优于同体积 Q3','IQ3_S':'3bit iQuant，优于同体积 Q3',
    'IQ3_XS':'3bit iQuant，质量已明显下降','IQ3_XXS':'3bit iQuant，质量已明显下降',
    'Q2_K':'质量较差，仅限显存极小的设备','Q2_K_S':'质量较差','Q2_K_XL':'质量较差',
    'IQ2_M':'2bit，质量损失很大','IQ2_S':'2bit，质量损失很大',
    'IQ2_XS':'2bit，质量损失很大','IQ2_XXS':'2bit，质量损失很大',
    'IQ1_M':'1bit，通常不可用','IQ1_S':'1bit，通常不可用',
    'TQ1_0':'三值量化，实验性','TQ2_0':'三值量化，实验性',
  };
  var vram = (sysInfo&&sysInfo.gpu_vram_mb||0)/1024;
  var c = document.getElementById('fileModalContent');
  if(!_visibleFiles.length){ c.innerHTML='<div class="empty">该分类下没有文件</div>'; return; }
  c.innerHTML = _visibleFiles.map(function(f, idx){
    var isMain = !f.is_mmproj;
    var checked = isMain ? (_selectedMain&&_selectedMain.filename===f.filename) :
                           (_selectedMmproj&&_selectedMmproj.filename===f.filename);
    var qColor = QUANT_COLOR[f.quant]||'tag-blue';
    var qTip = QUANT_TIP[f.quant]||f.quant;
    var sizeGb = f.size_gb||0;
    var ramOk = !f.ram_estimate_gb || sysInfo.ram_gb >= f.ram_estimate_gb;
    // 用规划预算提供筛选参考；不同模型的 KV cache 和缓冲区不同，不能保证加载成功。
    var singleBudget=(deviceRec&&deviceRec.single_gpu_max_model_gb)||0;
    var budget=(deviceRec&&deviceRec.gpu_max_model_gb)||0;
    var configuredSplit=(currentConfig.gpu||{}).tensor_split;
    var hasCustomSplit=Array.isArray(configuredSplit)?configuredSplit.length>0:!!String(configuredSplit||'').trim();
    if(((currentConfig.gpu||{}).multi_gpu||'auto')!=='off'&&!hasCustomSplit){
      budget=Math.max(budget,(deviceRec&&deviceRec.multi_gpu_max_model_gb)||0);
    }
    var compat;
    if(!ramOk){
      compat = '<span class="tag tag-red">⚠️ 内存不足</span>';
    } else if(!sizeGb || vram<=0 || !budget){
      compat = '';   // 信息不足就不下结论
    } else if(sizeGb <= budget){
      compat = '<span class="tag tag-green">'+(singleBudget&&sizeGb>singleBudget?'预计需要多 GPU，需启动验证':'预计在 GPU 权重预算内，需启动验证')+'</span>';
    } else if(sizeGb <= budget + vram*0.25){
      compat = '<span class="tag tag-yellow">⚠️ 超出当前权重预算 '+(sizeGb-budget).toFixed(1)+'GB，可能需要多卡或 CPU 卸载</span>';
    } else {
      compat = '<span class="tag tag-red">⚠️ 超出当前 GPU 权重预算 '+budget.toFixed(1)+'GB，请检查分配计划</span>';
    }
    var checkboxId = 'chk-' + f.filename.replace(/[^a-zA-Z0-9]/g,'_');
    var reuseTag = '';
    if(f.already_complete){
      reuseTag = '<span class="tag tag-green">✅ 本地已完整就绪（零流量）</span>';
    } else if(f.reusable_gb>0 || f.resumable_gb>0){
      var parts = [];
      if(f.reusable_gb>0) parts.push('复用 '+f.reusable_gb.toFixed(2)+'GB');
      if(f.resumable_gb>0) parts.push('断点 '+f.resumable_gb.toFixed(2)+'GB');
      reuseTag = '<span class="tag tag-green">♻️ '+parts.join(' + ')+' · 实需 '+Number(f.net_download_gb||0).toFixed(2)+'GB</span>';
    }
    var recTag = f.recommended ? '<span class="tag tag-blue">⭐ 推荐适配</span>' : '';
    return '<div class="model-card" style="cursor:default;'+(checked?'border-color:var(--primary);background:var(--primary-bg)':'')+'" id="card-'+checkboxId+'">'+
      '<div style="display:flex;align-items:flex-start;gap:10px">'+
        '<input type="checkbox" id="'+checkboxId+'" '+(checked?'checked':'')+
          ' onchange="toggleSelectByIndex(this,'+idx+')"'+
          ' style="margin-top:4px;width:16px;height:16px;cursor:pointer;flex-shrink:0">'+
        '<div style="flex:1;min-width:0">'+
          '<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">'+
            '<span style="font-weight:600;word-break:break-all">'+(f.is_shard?'📦 ':'📄 ')+esc(f.filename)+'</span>'+
            (f.is_mmproj?'<span class="tag tag-blue">视觉模块</span>':'')+
            recTag + reuseTag +
          '</div>'+
          '<div class="meta" style="margin-top:4px">'+
            (sizeGb&&!f.strata_native?'<span>📦 '+sizeGb.toFixed(2)+'GB</span>':'')+
            (f.ram_estimate_gb?'<span>🧠 需约 '+f.ram_estimate_gb+'GB 内存</span>':'')+
            (f.shard_count&&f.shard_count>1?'<span>🔀 '+f.shard_count+' 分片</span>':'')+
          '</div>'+
          '<div style="margin-top:4px;display:flex;gap:6px;flex-wrap:wrap;align-items:center">'+
            '<span class="tag '+qColor+'" title="'+esc(qTip)+'">'+esc(f.quant)+'</span>'+
            (f.strata_note?'<span class="tag tag-blue">'+esc(f.strata_note)+'</span>':compat)+
            (f.recommend_reason?'<span style="font-size:11px;color:var(--primary)">'+esc(f.recommend_reason)+'</span>':'')+
            (!f.strata_note&&f.quant&&QUANT_TIP[f.quant]?'<span style="font-size:11px;color:var(--text3)">'+esc(qTip)+'</span>':'')+
          '</div>'+
        '</div>'+
      '</div>'+
    '</div>';
  }).join('');
}

function toggleSelectByIndex(el, idx){
  var file = _visibleFiles[idx];
  if(!file){ return; }
  toggleSelect(el, file, !file.is_mmproj);
}

function selectSuggestedFile(filename){
  var target = (_allFiles||[]).find(function(f){return f.filename===filename;});
  if(!target) return;
  toggleSelect({checked: true}, target, !target.is_mmproj);
}

function toggleSelect(el, file, isMain){
  if(isMain){
    if(!el.checked){ _selectedMain=null; }
    else {
      _selectedMain=file;
      if(!_selectedMmproj || _selectedMmprojAuto){
        _selectedMmproj=findPairedMmproj(file);
        _selectedMmprojAuto=!!_selectedMmproj;
      }
    }
  } else {
    if(!el.checked){ _selectedMmproj=null; _selectedMmprojAuto=false; }
    else { _selectedMmproj=file; _selectedMmprojAuto=false; }
  }
  renderFiles(_visibleFiles);
  updateFooter();
}

function updateFooter(){
  var footer = document.getElementById('fileModalFooter');
  var summary = document.getElementById('selectedSummary');
  var hasAny = _selectedMain || _selectedMmproj;
  if(footer) footer.style.display = hasAny ? 'block' : 'none';
  if(summary && hasAny){
    var lines = [];
    if(_selectedMain) lines.push('📄 主模型：'+_selectedMain.filename+(_selectedMain.size_gb?' ('+_selectedMain.size_gb.toFixed(2)+'GB)':''));
    if(_selectedMmproj){
      var pairedName=_selectedMain?pairedMmprojName(_selectedMain.filename,_selectedMmproj.filename):fileBaseName(_selectedMmproj.filename);
      lines.push('👁️ 视觉模块'+(_selectedMmprojAuto?'（自动匹配）':'')+'：'+_selectedMmproj.filename+
        (pairedName!==fileBaseName(_selectedMmproj.filename)?' → '+pairedName:'')+
        (_selectedMmproj.size_gb?' ('+_selectedMmproj.size_gb.toFixed(2)+'GB)':''));
    }
    summary.innerHTML = lines.join('<br>');
  }
}

function clearSelection(){
  _selectedMain=null; _selectedMmproj=null; _selectedMmprojAuto=false;
  document.querySelectorAll('#fileModalContent input[type=checkbox]').forEach(function(cb){cb.checked=false;});
  document.querySelectorAll('#fileModalContent .model-card').forEach(function(card){
    card.style.borderColor=''; card.style.background='';
  });
  updateFooter();
}

async function confirmMultiSelect(){
  if(!_selectedMain && !_selectedMmproj){showToast('请先勾选文件', 5000);return;}
  var names = [_selectedMain&&_selectedMain.filename, _selectedMmproj&&_selectedMmproj.filename].filter(Boolean);
  if(!await applySelectedFilesForDeploy())return;
  closeFileModal();
  if(names.length){
    showToast('已选择：'+names.join(' + ')+'，请到「部署管理」下载');
  }
}

async function applySelectedFilesForDeploy(){
  if(!_selectedMain && !_selectedMmproj) return false;
  var main = _selectedMain, mmproj = _selectedMmproj;
  // 主模型
  if(main){
    var result=await selectFile(_curRepo, main, _curSrc, true);
    if(!result||result.status!=='ok'){
      showToast((result&&result.message)||'切换模型失败');
      return false;
    }
  }
  // 视觉模块（bind_mmproj 方式写入）
  if(mmproj){
    var body = {
      repo_id: _curRepo,
      source: _curSrc,
      mmproj_file: main?pairedMmprojName(main.filename,mmproj.filename):fileBaseName(mmproj.filename),
      mmproj_repo_file: mmproj.filename,
      mmproj_download_url: mmproj.download_url||'',
      mmproj_size: mmproj.size||0,
      mmproj_sha256: mmproj.sha256||'',
      bind_mmproj: true,
    };
    await api('/api/config/model','POST',body);
  }
  _selectedMain=null; _selectedMmproj=null; _selectedMmprojAuto=false;
  updateFooter();
  await loadConfig();
  return true;
}

function closeFileModal(){document.getElementById('fileModal').classList.remove('show')}

function fileWords(name){
  return String(name||'').toLowerCase().split(/[^a-z0-9]+/).filter(function(w){
    return w.length>1&&!['gguf','mmproj','f16','q4','q5','q6','q8','k','m','it','instruct'].includes(w);
  });
}

function fileBaseName(name){
  return String(name||'').replace(/\\/g,'/').split('/').pop();
}

function pairedMmprojName(mainName, mmName){
  var main=fileBaseName(mainName), mm=fileBaseName(mmName);
  if(!main||!mm)return mm;
  var stem=main.replace(/\.gguf$/i,'').replace(/-\d{5}-of-\d{5}$/i,'');
  if(mm.toLowerCase().indexOf((stem+'.mmproj').toLowerCase())===0)return mm;
  var variants=mm.replace(/\.gguf$/i,'').match(/(?:^|[-_.])(bf16|f16|f32|q[2-8](?:_[0-9a-z]+)?|iq[1-4](?:_[0-9a-z]+)?)(?=$|[-_.])/ig)||[];
  var variant=variants.length?variants[variants.length-1].replace(/^[-_.]/,'').toLowerCase():'';
  return stem+'.mmproj'+(variant?'-'+variant:'')+'.gguf';
}

function modelFamily(name){
  var t=String(name||'').toLowerCase().replace(/_/g,'-');
  var specs=[[/qwen-?(\d+(?:[.-]\d+)?)/,'qwen'],[/gemma-?(\d+(?:[.-]\d+)?)/,'gemma'],
    [/llama-?(\d+(?:[.-]\d+)?)/,'llama'],[/minicpm-?v?-?(\d+(?:[.-]\d+)?)?/,'minicpm'],
    [/internvl-?(\d+(?:[.-]\d+)?)?/,'internvl'],[/glm-?(\d+(?:[.-]\d+)?)?/,'glm'],
    [/pixtral/,'pixtral'],[/mistral/,'mistral'],[/phi-?(\d+(?:[.-]\d+)?)?/,'phi']];
  for(var i=0;i<specs.length;i++){
    var m=t.match(specs[i][0]);
    if(m)return specs[i][1]+String(m[1]||'').replace(/-/g,'.');
  }
  return '';
}

function mmprojMatches(mainName, mmName){
  var mf=modelFamily(mainName),vf=modelFamily(mmName);
  if(mf&&vf)return mf===vf;
  var mw=fileWords(mainName),vw=fileWords(mmName);
  return mw.some(function(w){return vw.indexOf(w)>=0});
}

function findPairedMmproj(mainFile){
  var files=_allFiles||[];
  var matches=files.filter(function(f){return f.is_mmproj&&mmprojMatches(mainFile.filename,f.filename)});
  if(!matches.length){
    var all=files.filter(function(f){return f.is_mmproj});
    if(all.length===1)return all[0];
    return null;
  }
  matches.sort(function(a,b){return (b.size||0)-(a.size||0)});
  return matches[0];
}

// selectFile：新版，接受文件对象（供 confirmMultiSelect 调用）
async function selectFile(repoId, fileObj, source, skipClose){
  if(!fileObj) return;
  var data = {repo_id: repoId, source: source};
  if(fileObj.is_mmproj){
    var remoteMmproj = fileObj.is_shard ? fileObj.first_shard : fileObj.filename;
    data.mmproj_file = fileBaseName(remoteMmproj);
    data.mmproj_repo_file = remoteMmproj;
    data.mmproj_download_url = fileObj.download_url||'';
    data.mmproj_size = fileObj.size||0;
    data.mmproj_sha256 = fileObj.sha256||'';
    data.mmproj_use_xet = true;
    data.bind_mmproj = true;
  } else {
    if(fileObj.is_shard && fileObj.shard_files){
      var sorted = fileObj.shard_files.slice().sort();
      data.model_file = fileBaseName(sorted[0]);
      data.model_repo_file = sorted[0];
      data.shard_files = sorted;
      data.shard_count = fileObj.shard_count;
      data.model_size = fileObj.size||0;
      data.shard_file_sizes = fileObj.shard_file_sizes||{};
      data.shard_file_hashes = fileObj.shard_file_hashes||{};
      data.shard_download_urls = fileObj.shard_download_urls||{};
    } else {
      data.model_file = fileBaseName(fileObj.filename);
      data.model_repo_file = fileObj.filename;
      data.model_download_url = fileObj.download_url||'';
      data.model_size = fileObj.size||0;
      data.model_sha256 = fileObj.sha256||'';
    }
    data.auto_match_mmproj = true;
  }
  var result = await api('/api/config/model','POST',data);
  if(!skipClose) closeFileModal();
  await loadConfig();
  return result;
}

function showToast(msg, duration){
  var t = document.getElementById('toast');
  if(!t){ t=document.createElement('div'); t.id='toast';
    t.setAttribute('role','status'); t.setAttribute('aria-live','polite');
    t.style.cssText='position:fixed;bottom:24px;left:50%;transform:translateX(-50%);'+
      'background:var(--bg3);border:1px solid var(--border);color:var(--text);'+
      'padding:10px 20px;border-radius:8px;font-size:13px;z-index:9999;max-width:80vw;text-align:center';
    document.body.appendChild(t); }
  t.textContent=msg; t.style.display='block';
  clearTimeout(t._timer);
  t._timer=setTimeout(function(){t.style.display='none'}, duration||3000);
}

// ===== 模型库 =====
async function refreshLibrary(){
  var el=document.getElementById('libraryContent');
  el.innerHTML='<div class="empty"><div class="loading"></div><br>扫描中...</div>';
  var data=await api('/api/models');
  var models=(data&&data.models)||[];
  if(!models.length){
    el.innerHTML='<div class="empty"><div class="icon">📭</div>还没有下载任何模型<br>请到「🔍 模型市场」搜索并下载</div>';
    return;
  }
  var mainModels=models.filter(function(m){return !m.is_mmproj});
  var visionModels=models.filter(function(m){return m.is_mmproj});
  var html='<div class="table-scroll"><table class="file-table"><thead><tr><th>模型</th><th>量化</th><th>大小</th><th>状态</th><th>操作</th></tr></thead><tbody>';
  mainModels.forEach(function(m){
    html+='<tr><td><div style="font-weight:500">'+esc(m.filename)+'</div>'+
      '<div style="font-size:11px;color:var(--text3)">'+esc(m.path)+'</div></td>'+
      '<td><span class="tag tag-blue">'+esc(m.quant)+'</span>'+
      (m.required_engine==='prism'?'<br><span class="tag tag-yellow">需 Prism 引擎</span>':'')+
      (m.strata_native?'<br><span class="tag tag-blue">Strata 原生包</span>':'')+
      (m.strata_vision?'<br><span class="tag tag-blue">Strata 0.2.28 支持图文</span>':'')+'</td>'+
      '<td>'+(m.size_mb>1024?m.size_gb+' GB':m.size_mb+' MB')+'</td>'+
      '<td>'+(m.is_active?'<span class="tag tag-green">🟢 使用中</span>':'<span class="tag tag-yellow">待命</span>')+'</td>'+
      '<td style="white-space:nowrap">'+(m.is_active?'<span style="font-size:12px;color:var(--text3)">当前模型</span>':
      '<button class="btn btn-primary btn-sm" onclick="activateModel('+escArg(m.filename)+',false)">激活</button> '+
      '<button class="btn btn-danger btn-sm" onclick="deleteModel('+escArg(m.filename)+')">删除</button>')+'</td></tr>';
  });
  html+='</tbody></table></div>';
  if(visionModels.length){
    html+='<div class="card-title" style="margin-top:16px">🔭 视觉模块</div>';
    html+='<div class="table-scroll"><table class="file-table"><thead><tr><th>文件</th><th>大小</th><th>状态</th><th>操作</th></tr></thead><tbody>';
    visionModels.forEach(function(m){
      html+='<tr><td>'+esc(m.filename)+'</td>'+
        '<td>'+(m.size_mb>1024?m.size_gb+' GB':m.size_mb+' MB')+'</td>'+
        '<td>'+(m.is_active?'<span class="tag tag-green">🟢 使用中</span>':'<span class="tag tag-yellow">待命</span>')+'</td>'+
        '<td>'+(m.is_active?'<span style="font-size:12px;color:var(--text3)">当前模块</span>':
        '<button class="btn btn-primary btn-sm" onclick="activateModel('+escArg(m.filename)+',true)">激活</button>')+'</td></tr>';
    });
    html+='</tbody></table></div>';
  }
  el.innerHTML=html;
}

async function activateModel(filename,isMmproj){
  if(!confirm('切换为: '+filename+' ？\n需重启服务器生效'))return;
  var r=await api('/api/models/activate','POST',{filename:filename,is_mmproj:isMmproj});
  showToast((r&&r.message)?r.message:'完成');
  refreshLibrary();loadConfig();
}

async function deleteModel(filename){
  if(!confirm('⚠️ 确定删除 '+filename+' ？\n不可恢复！'))return;
  var r=await api('/api/models/delete','POST',{filename:filename});
  showToast((r&&r.message)?r.message:'完成');
  refreshLibrary();
}

// ===== 配置 =====
var PRESETS=[
  {id:'chat',name:'💬 日常对话（推荐）',ref:'约 2.2 万上下文 · 40–55 t/s',
   desc:'MTP 推测解码，速度最快。每个 token 都由主模型验证，不降智，但输出与不开时不逐字相同。',
   v:{'cfg-performance_profile':'speed','cfg-spec_type':'auto','cfg-spec_draft_n_max':2,'cfg-cache_type_k':'q8_0','cfg-cache_type_v':'q8_0','cfg-ctx_size':0}},
  {id:'long',name:'📚 长对话 / 长文档',ref:'约 5.1 万上下文 · 27 t/s',
   desc:'不开 MTP，KV 用 q8（几乎无损），输出与参考解码逐字节一致；ngram 推测解码不占显存。',
   v:{'cfg-performance_profile':'balanced','cfg-spec_type':'ngram','cfg-cache_type_k':'q8_0','cfg-cache_type_v':'q8_0','cfg-ctx_size':0}},
  {id:'xlong',name:'🗂️ 超长上下文',ref:'约 8.8 万上下文 · 短对话 27 t/s，7 万时约 16 t/s',
   desc:'KV 压到 q4 换取最长上下文，长上下文下精度略有损失。agent 模式用的就是这一套。',
   v:{'cfg-performance_profile':'balanced','cfg-spec_type':'ngram','cfg-cache_type_k':'q4_0','cfg-cache_type_v':'q4_0','cfg-ctx_size':0}},
  {id:'quality',name:'🎯 质量优先',ref:'约 2.7 万上下文 · 27 t/s',
   desc:'KV 全精度（f16），不做任何推测解码，适合对输出一致性要求最高的场合。',
   v:{'cfg-performance_profile':'quality','cfg-spec_type':'off','cfg-cache_type_k':'f16','cfg-cache_type_v':'f16','cfg-ctx_size':0}}
];
function currentPreset(){
  for(var i=0;i<PRESETS.length;i++){
    var ok=true,v=PRESETS[i].v;
    for(var k in v){if(k==='cfg-spec_draft_n_max'&&getVal('cfg-spec_type')!=='auto')continue;if(String(getVal(k))!==String(v[k])){ok=false;break}}
    if(ok)return PRESETS[i].id;
  }
  return '';
}
function renderPresets(){
  var box=document.getElementById('presetCards');if(!box)return;
  var cur=currentPreset();
  box.innerHTML=PRESETS.map(function(p){
    var on=p.id===cur;
    return '<div role="button" tabindex="0" onclick="applyPreset('+esc(JSON.stringify(p.id))+')" style="cursor:pointer;border-radius:8px;padding:10px;border:2px solid '+(on?'var(--accent,#3b82f6)':'var(--border)')+';background:var(--bg3)">'+
      '<div style="font-weight:600">'+esc(p.name)+(on?' ✅':'')+'</div>'+
      '<div class="tag tag-blue" style="margin:6px 0;display:inline-block">'+esc(p.ref)+'</div>'+
      '<div class="form-hint">'+esc(p.desc)+'</div></div>';
  }).join('')+(cur?'':'<div class="form-hint">当前为自定义参数（不对应任何预设）。</div>');
}
function applyPreset(id){
  var p=PRESETS.filter(function(x){return x.id===id})[0];if(!p)return;
  for(var k in p.v)setVal(k,p.v[k]);
  renderPresets();
  showToast('已套用「'+p.name.replace(/^\S+\s/,'')+'」，点「保存配置」并重启模型服务后生效',5000);
}

async function loadConfig(){
  currentConfig=await api('/api/config');
  if(!currentConfig||currentConfig.error||!currentConfig.model)currentConfig=defaultCfg();
  var m=currentConfig.model||{},d=currentConfig.download||{},s=currentConfig.server||{},
      sp=currentConfig.sampling||{},g=currentConfig.gpu||{},p=currentConfig.performance||{};
  setVal('cfg-repo_id',m.repo_id);setVal('cfg-model_file',m.model_file);
  setVal('cfg-mmproj_file',m.mmproj_file);setVal('cfg-hf_mirror',d.hf_mirror);
  setVal('cfg-github_mirror',d.github_mirror);setVal('cfg-port',s.port);
  setVal('cfg-dl_connections',d.connections!=null?d.connections:8);
  setVal('cfg-dl_reuse_local',d.reuse_local!==false?'true':'false');
  setVal('cfg-threads',s.threads);setVal('cfg-ctx_size',s.ctx_size!=null?s.ctx_size:0);
  setVal('cfg-reasoning_budget',s.reasoning_budget!=null?s.reasoning_budget:512);
  setVal('cfg-temperature',sp.temperature);setVal('cfg-top_k',sp.top_k);
  setVal('cfg-max_tokens',sp.max_tokens??2048);setVal('cfg-top_p',sp.top_p);setVal('cfg-presence_penalty',sp.presence_penalty);
  setVal('cfg-spec_type',p.spec_type==='ngram-map-k'?'ngram':(p.spec_type||'auto'));setVal('cfg-spec_draft_n_max',p.spec_draft_n_max!=null?p.spec_draft_n_max:2);
  var prof=({auto:'balanced',maximum:'balanced','质量':'quality','平衡':'balanced','极速':'speed'})[p.profile]||p.profile||'balanced';
  setVal('cfg-performance_profile',prof);setVal('cfg-fit_target_mb',p.fit_target_mb!=null?p.fit_target_mb:0);
  setVal('cfg-cache_type_k',p.cache_type_k||'auto');setVal('cfg-cache_type_v',p.cache_type_v||'auto');
  setVal('cfg-n_cpu_moe',p.n_cpu_moe!=null?p.n_cpu_moe:0);
  setVal('cfg-qwen38_preset',p.qwen38_preset||'off');
  setVal('cfg-engine',s.engine||'llama.cpp');
  setVal('cfg-qwen4_drafting',s.qwen4_drafting||'auto');
  setVal('cfg-qwen4_effort',s.qwen4_effort||'auto');
  setVal('cfg-qwen4_kv',s.qwen4_kv||'auto');
  setVal('cfg-qwen4_loop',s.qwen4_loop||'off');
  setVal('cfg-qwen4_multi_gpu',s.qwen4_multi_gpu||'auto');
  setVal('cfg-qwen38_moe_cache_mib',p.qwen38_moe_cache_mib!=null?p.qwen38_moe_cache_mib:0);
  renderPresets();
  var bk=document.getElementById('cfg-gpu_backend');if(bk)bk.value=g.backend||'auto';
  setVal('cfg-multi_gpu',g.multi_gpu||'auto');
  populateMainGpuOptions(g.main_gpu);
  setVal('cfg-split_mode',g.split_mode||'layer');
  setVal('cfg-tensor_split',Array.isArray(g.tensor_split)?g.tensor_split.join(','):g.tensor_split||'');
  setVal('cfg-gpu_reserve_mb',g.reserve_mb!=null?g.reserve_mb:1024);
  var glVal=g.gpu_layers!=null?g.gpu_layers:-1;
  setVal('cfg-gpu_layers',glVal);
  var glPreset=document.getElementById('cfg-gpu_layers_preset');
  if(glPreset){
    if(glVal===-1)glPreset.value='-1';
    else if(glVal===99)glPreset.value='99';
    else if(glVal===0)glPreset.value='0';
    else{glPreset.value='custom';document.getElementById('cfg-gpu_layers').style.display='block';}
  }
  var fa=document.getElementById('cfg-flash_attn');
  if(fa){if(g.flash_attention!==false)fa.classList.add('on');else fa.classList.remove('on')}
  var tk=document.getElementById('cfg-thinking');
  if(tk){if(s.enable_thinking)tk.classList.add('on');else tk.classList.remove('on')}
  var kvu=document.getElementById('cfg-kv_unified');
  if(kvu){if(p.kv_unified!==false)kvu.classList.add('on');else kvu.classList.remove('on')}
}

// 默认配置只有一个来源：后端的 default_config()。
// 此前这里维护着第二份副本，与 Python 端和 config.example.jsonc 三份并存，
// 加字段漏改一处就会静默漂移。启动时拉取一次并缓存。
var _defaultCfg=null;
async function loadDefaultCfg(){
  if(_defaultCfg) return _defaultCfg;
  var d=await api('/api/config/default');
  if(d&&!d.error&&d.model) _defaultCfg=d;
  return _defaultCfg||{};
}
function defaultCfg(){
  // 返回深拷贝，避免调用方就地修改污染缓存
  return _defaultCfg?JSON.parse(JSON.stringify(_defaultCfg)):{};
}

async function saveConfig(){
  var outputText=getVal('cfg-max_tokens').trim();
  var outputBudget=Number(outputText);
  if(!outputText||!Number.isSafeInteger(outputBudget)||outputBudget < -1){
    showToast('输出预算须为 -1 或非负整数');return;
  }
  var contextLength=Number(getVal('cfg-ctx_size'));
  if(!Number.isInteger(contextLength)||contextLength<0){
    showToast('上下文长度请输入大于等于 0 的整数',6000);return;
  }
  var tensorSplit=getVal('cfg-tensor_split');
  if(tensorSplit){
    var weights=tensorSplit.split(',');
    if(weights.some(function(v){return !v.trim()||!Number.isFinite(Number(v))||Number(v)<0})||
       !weights.some(function(v){return Number(v)>0})){
      showToast('分配权重请输入逗号分隔的非负数，至少一个大于 0，例如 2,1',6000);return;
    }
  }
  var gpuReserve=Number(getVal('cfg-gpu_reserve_mb'));
  if(!Number.isInteger(gpuReserve)||gpuReserve<0){showToast('每卡预留显存必须是大于等于 0 的整数 MiB',6000);return}
  var qwen38Cache=Number(getVal('cfg-qwen38_moe_cache_mib'));
  if(!Number.isInteger(qwen38Cache)||(qwen38Cache!==0&&(qwen38Cache<512||qwen38Cache>32768))){showToast('Qwen3.8 专家缓存须为 0（自动）或 512 到 32768 MiB',6000);return}
  var oldModel=(currentConfig&&currentConfig.model)||{};
  var oldPerf=(currentConfig&&currentConfig.performance)||defaultCfg().performance;
  var oldCompat=(currentConfig&&currentConfig.compat)||defaultCfg().compat;
  var serverPort=getNum('cfg-port',8080);
  oldCompat.upstream_url='http://127.0.0.1:'+serverPort;
  oldPerf.spec_type=getVal('cfg-spec_type')||'auto';
  oldPerf.spec_draft_n_max=getNum('cfg-spec_draft_n_max',2);
  oldPerf.profile=getVal('cfg-performance_profile')||'balanced';
  oldPerf.fit_target_mb=getNum('cfg-fit_target_mb',0);
  oldPerf.cache_type_k=getVal('cfg-cache_type_k')||'auto';
  oldPerf.cache_type_v=getVal('cfg-cache_type_v')||'auto';
  oldPerf.n_cpu_moe=getNum('cfg-n_cpu_moe',0);
  oldPerf.qwen38_preset=getVal('cfg-qwen38_preset')||'off';
  oldPerf.qwen38_moe_cache_mib=qwen38Cache;
  oldPerf.kv_unified=document.getElementById('cfg-kv_unified').classList.contains('on');
  var oldServer=(currentConfig&&currentConfig.server)||{};
  var cfg={
    model:{repo_id:getVal('cfg-repo_id'),model_file:getVal('cfg-model_file'),
           mmproj_file:getVal('cfg-mmproj_file'),mmproj_use_xet:true,
           model_sha256:oldModel.model_sha256||undefined,
           mmproj_sha256:oldModel.mmproj_sha256||undefined,
           shard_files:oldModel.shard_files||undefined,shard_count:oldModel.shard_count||undefined,
           shard_file_sizes:oldModel.shard_file_sizes||undefined,
           shard_file_hashes:oldModel.shard_file_hashes||undefined,
           mmproj_map:oldModel.mmproj_map||{}},
    download:{hf_mirror:getVal('cfg-hf_mirror'),github_mirror:getVal('cfg-github_mirror'),
              timeout:300,retries:3,
              connections:Math.max(1,Math.min(16,getNum('cfg-dl_connections',8))),
              segment_mb:32,
              reuse_local:getVal('cfg-dl_reuse_local')!=='false',
              verify_sha256:true},
     server:{host:'0.0.0.0',port:serverPort,threads:getNum('cfg-threads',0),
             ctx_size:contextLength,
             enable_thinking:document.getElementById('cfg-thinking').classList.contains('on'),
             reasoning_budget:getNum('cfg-reasoning_budget',512),
             engine:getVal('cfg-engine')||'llama.cpp',
             qwen4_drafting:getVal('cfg-qwen4_drafting')||'auto',
             qwen4_effort:getVal('cfg-qwen4_effort')||'auto',
             qwen4_kv:getVal('cfg-qwen4_kv')||'auto',
             qwen4_ple:oldServer.qwen4_ple||'q4',
             qwen4_loop:getVal('cfg-qwen4_loop')||'off',
             qwen4_multi_gpu:getVal('cfg-qwen4_multi_gpu')||'auto',
             qwen4_conv_cache_mib:oldServer.qwen4_conv_cache_mib,
             qwen4_vram_reserve_mb:oldServer.qwen4_vram_reserve_mb},
     compat:oldCompat,
     gpu:{backend:document.getElementById('cfg-gpu_backend').value||'auto',
         gpu_layers:getNum('cfg-gpu_layers',-1),
         multi_gpu:getVal('cfg-multi_gpu')||'auto',
         main_gpu:getVal('cfg-main_gpu')||'auto',
         split_mode:getVal('cfg-split_mode')||'layer',
         tensor_split:tensorSplit,
         reserve_mb:gpuReserve,
         flash_attention:document.getElementById('cfg-flash_attn').classList.contains('on')},
    sampling:{temperature:getFloat('cfg-temperature',0.7),top_k:getNum('cfg-top_k',20),
              top_p:getFloat('cfg-top_p',0.8),presence_penalty:getFloat('cfg-presence_penalty',1.5),max_tokens:outputBudget},
    performance:oldPerf,
    build:{use_openblas:true,jobs:0},ui:{language:'zh',verbose:true}
  };
  var r=await api('/api/config','POST',cfg);
  if(!r||r.error||r.status==='error'){showToast((r&&(r.error||r.message))||'保存失败',6000);return}
  currentConfig=cfg;
  showToast(r.message||'已保存');
  await refreshDeviceRecommendations(true);
}

function resetConfig(){if(confirm('确定恢复默认配置？')){currentConfig=defaultCfg();loadConfig()}}

// ===== 部署 =====
async function startDeploy(){
  if(_selectedMain || _selectedMmproj){
    var pendingNames = [_selectedMain&&_selectedMain.filename, _selectedMmproj&&_selectedMmproj.filename].filter(Boolean);
    if(!confirm('检测到模型市场已勾选但尚未确认的文件：\n'+pendingNames.join('\n')+'\n\n是否先设为待部署模型并开始部署？'))return;
    if(!await applySelectedFilesForDeploy())return;
    closeFileModal();
  }
  var cfg=await api('/api/config');
  if(!cfg.model||!cfg.model.model_file){showToast('⚠️ 请先选择模型', 5000);return}
  if(!confirm('开始部署？'))return;
  document.getElementById('btnDeploy').disabled=true;
  var up=document.getElementById('btnUpgradeLlama');if(up)up.disabled=true;
  logLineCount=0;document.getElementById('deployLog').textContent='🚀 开始部署...\n';
  var r=await api('/api/deploy','POST');
  if(r&&r.status==='error'){
    showToast(r.message||'启动部署失败', 8000);
    document.getElementById('btnDeploy').disabled=false;
    if(up)up.disabled=false;
    return;
  }
  startLogPoll();
}

function engineLabel(e){
  if(!e)return '未安装';
  return (e.build?'b'+e.build:'未知版本')+(e.variant?' · '+esc(e.variant):'');
}
async function loadEngineInfo(){
  var box=document.getElementById('engineContent');if(!box)return;
  var r=await api('/api/llama/info');
  if(!r||r.status==='error'){box.textContent='无法读取引擎信息';return}
  var latest=r.latest||{};
  var latestHtml=latest.build
    ?('b'+latest.build+(r.update_available?' <span class="tag tag-green">可升级</span>':' <span class="tag tag-blue">已是最新</span>'))
    :'<span class="form-hint">'+esc(latest.error||'未检查')+'</span>';
  box.innerHTML=
    '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px">'+
    '<div class="form-group"><div class="form-label">当前版本</div><div style="font-weight:600">'+engineLabel(r.current)+'</div></div>'+
    '<div class="form-group"><div class="form-label">最新版本</div><div style="font-weight:600">'+latestHtml+'</div></div>'+
    '<div class="form-group"><div class="form-label">上一版本（可回退）</div><div style="font-weight:600">'+(r.previous?engineLabel(r.previous):'无')+'</div></div>'+
    '</div>';
  var rb=document.getElementById('btnRollbackLlama');
  if(rb)rb.disabled=!r.previous;
  var ub=document.getElementById('btnUpgradeLlama');
  if(ub){
    var upToDate=Boolean(r.current&&latest.build&&!r.update_available);
    ub.disabled=upToDate;
    ub.textContent=upToDate?'✅ 已是最新':'⬆️ 一键升级到最新';
  }
}

var agentPollTimer=null,agentDefaultCwd='',agentNames={},activeSessionAgent='',agentSessionsCache=[];
function selectedAgentShell(){
  var sel=document.getElementById('agentShell');
  return sel&&sel.value?sel.value:'auto';
}
function onAgentShellChange(){
  try{localStorage.setItem('agentShell',selectedAgentShell())}catch(e){}
}
function onAgentCwdChange(){
  var cwd=(document.getElementById('agentCwd').value||'').trim();
  try{localStorage.setItem('agentCwd',cwd)}catch(e){}
  loadAgents();
}
function resetAgentCwd(){
  var cwd=document.getElementById('agentCwd');
  if(cwd&&agentDefaultCwd){cwd.value=agentDefaultCwd;onAgentCwdChange();}
}
async function loadAgents(){
  var box=document.getElementById('agentButtons');if(!box)return;
  var cwdEl=document.getElementById('agentCwd');
  var qCwd=cwdEl&&cwdEl.value?'?cwd='+encodeURIComponent(cwdEl.value.trim()):'';
  var r=await api('/api/agents'+qCwd);if(!r||!r.agents){box.textContent='无法读取 agent 列表';return}
  agentDefaultCwd=r.default_cwd||'';
  if(cwdEl&&!cwdEl.value){var saved='';try{saved=localStorage.getItem('agentCwd')||''}catch(e){}
    var norm=function(p){return String(p||'').replace(/[\\/]+$/,'').toLowerCase()};
    if(norm(saved)===norm(r.home)||/^[a-z]:[\\/]?$/i.test(saved))saved='';
    if(r.legacy_cwd&&norm(saved)===norm(r.legacy_cwd)){saved='';try{localStorage.removeItem('agentCwd')}catch(e){}}
    cwdEl.value=saved||r.default_cwd||''}
  var sel=document.getElementById('agentShell');
  if(sel&&Array.isArray(r.shells)&&r.shells.length){
    var savedShell='';try{savedShell=localStorage.getItem('agentShell')||''}catch(e){}
    sel.innerHTML=r.shells.map(function(s){
      var label=s.label+(s.recommended?'（推荐）':'')+(s.available?'':'（未安装）');
      return '<option value="'+esc(s.id)+'"'+(s.available?'':' disabled')+'>'+esc(label)+'</option>';
    }).join('');
    var validSaved=r.shells.some(function(s){return s.id===savedShell&&s.available});
    sel.value=validSaved?savedShell:(r.default_shell||r.shells[0].id);
  }
  var winBadge=document.getElementById('agentWinCount');
  if(winBadge){
    var wc=Number(r.running_windows||0);
    winBadge.style.display=wc>0?'inline-block':'none';
    winBadge.textContent='运行中窗口: '+wc;
  }
  agentNames={};
  box.style.display='grid';box.style.gridTemplateColumns='repeat(auto-fit,minmax(270px,1fr))';
  box.innerHTML=r.agents.map(function(a){
    agentNames[a.id]=a.name;
    var header='<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:8px">'+
      '<strong>'+esc(a.name)+'</strong>'+
      (a.tag?'<span class="tag '+(a.tag==='备用'?'tag-yellow':'tag-blue')+'">'+esc(a.tag)+'</span>':'')+
      '</div>';
    if(!a.installed){
      return '<div style="background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:10px">'+header+
        '<button class="btn btn-ghost btn-sm" title="'+esc(a.install)+'" onclick="copyText('+esc(JSON.stringify(a.install))+')">📋 复制安装命令</button>'+
        '<div class="form-hint" style="margin-top:6px">'+esc(a.desc||'')+'</div></div>';
    }
    var cnt=Number(a.session_count||0);
    var latest=a.latest_session;
    var resumeLastBtn=latest
      ?'<button class="btn btn-ghost btn-sm" type="button" title="'+esc((latest.updated_text?latest.updated_text+' · ':'')+(latest.title||''))+'" onclick="launchLatestAgent('+esc(JSON.stringify(a.id))+','+esc(JSON.stringify(latest.cwd_exists?(latest.cwd||''):''))+')">⏯️ 继续上次</button>'
      :'';
    var historyBtn='<button class="btn btn-ghost btn-sm" type="button" onclick="openAgentSessions('+esc(JSON.stringify(a.id))+')">🕒 历史'+(cnt?' ('+cnt+')':'')+'</button>';
    var btns='<div style="display:flex;gap:6px;flex-wrap:wrap">'+
      '<button class="btn '+(a.tag==='备用'?'btn-ghost':'btn-primary')+' btn-sm" type="button" onclick="launchAgent('+esc(JSON.stringify(a.id))+')">▶️ 新对话</button>'+
      resumeLastBtn+historyBtn+'</div>';
    return '<div style="background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:10px">'+header+btns+
      '<div class="form-hint" style="margin-top:6px">'+esc(a.desc||'')+'</div></div>';
  }).join('');
  renderAgentState(r.state);
}
function renderAgentState(st){
  var el=document.getElementById('agentState');if(!el||!st)return;
  el.textContent=st.state==='idle'?'':(st.state==='starting'?'⏳ ':st.state==='opened'?'✅ ':'❌ ')+(st.message||'');
  if(st.state==='starting'){
    if(!agentPollTimer)agentPollTimer=setInterval(async function(){
      var r=await api('/api/agents');if(r&&r.state)renderAgentState(r.state);
      if(r&&typeof r.running_windows==='number'){
        var wb=document.getElementById('agentWinCount');
        if(wb){wb.style.display=r.running_windows>0?'inline-block':'none';wb.textContent='运行中窗口: '+r.running_windows;}
      }
    },2000);
  }else if(agentPollTimer){clearInterval(agentPollTimer);agentPollTimer=null;pollStatus();loadAgents();}
}
async function openAgentSessions(id){
  activeSessionAgent=id;
  var panel=document.getElementById('agentSessionPanel');
  var titleEl=document.getElementById('agentSessionTitle');
  var listEl=document.getElementById('agentSessionList');
  var filterEl=document.getElementById('agentSessionFilter');
  if(filterEl)filterEl.value='';
  if(titleEl)titleEl.textContent=(agentNames[id]||id)+' · 历史聊天记录';
  if(panel)panel.style.display='block';
  if(listEl)listEl.innerHTML='<span class="form-hint">正在读取历史会话...</span>';
  await refreshAgentSessions();
}
async function refreshAgentSessions(){
  if(!activeSessionAgent)return;
  var listEl=document.getElementById('agentSessionList');
  var cwd=(document.getElementById('agentCwd').value||'').trim();
  var r=await api('/api/agents/sessions?agent='+encodeURIComponent(activeSessionAgent)+'&cwd='+encodeURIComponent(cwd)+'&limit=40');
  if(!r||r.status==='error'){
    if(listEl)listEl.innerHTML='<span class="form-hint">读取失败：'+esc((r&&r.message)||'未知错误')+'</span>';
    return;
  }
  agentSessionsCache=r.sessions||[];
  renderAgentSessions();
}
function closeAgentSessions(){
  activeSessionAgent='';agentSessionsCache=[];
  var panel=document.getElementById('agentSessionPanel');
  if(panel)panel.style.display='none';
}
function renderAgentSessions(){
  var listEl=document.getElementById('agentSessionList');if(!listEl)return;
  var kw=((document.getElementById('agentSessionFilter')||{}).value||'').trim().toLowerCase();
  var items=agentSessionsCache.filter(function(s){
    if(!kw)return true;
    return (s.title||'').toLowerCase().indexOf(kw)>=0||(s.cwd||'').toLowerCase().indexOf(kw)>=0||(s.id||'').toLowerCase().indexOf(kw)>=0;
  });
  if(!items.length){
    listEl.innerHTML='<span class="form-hint">'+(agentSessionsCache.length?'没有匹配的聊天记录':'当前隔离目录下还没有可恢复的历史对话')+'</span>';
    return;
  }
  listEl.innerHTML=items.map(function(s,idx){
    var cwdTag=s.cwd
      ?(s.cwd_exists?'<span class="tag tag-blue" title="'+esc(s.cwd)+'">'+esc(s.cwd)+'</span>'
        :'<span class="tag tag-red" title="原目录已不存在，将使用上方工作目录">原目录已不存在: '+esc(s.cwd)+'</span>')
      :'';
    var timeTag=s.updated_text?'<span class="tag tag-green">'+esc(s.updated_text)+'</span>':'';
    var tokTag=s.tokens?'<span class="tag tag-yellow">'+esc(Math.round(s.tokens/1000)+'k tok')+'</span>':'';
    return '<div style="display:flex;justify-content:space-between;align-items:center;gap:10px;padding:8px 10px;background:var(--bg2);border:1px solid var(--border);border-radius:6px">'+
      '<div style="min-width:0;flex:1">'+
        '<div style="font-weight:600;font-size:13px;word-break:break-word">'+esc(s.title||'(无标题对话)')+'</div>'+
        '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:4px">'+timeTag+tokTag+cwdTag+'</div>'+
      '</div>'+
      '<button class="btn btn-primary btn-sm" type="button" onclick="launchSessionByIndex('+idx+')">▶️ 继续对话</button>'+
    '</div>';
  }).join('');
  listEl._filtered=items;
}
function launchSessionByIndex(idx){
  var listEl=document.getElementById('agentSessionList');
  var s=listEl&&listEl._filtered&&listEl._filtered[idx];
  if(!s)return;
  var fallbackCwd=(document.getElementById('agentCwd').value||'').trim();
  var targetCwd=(s.cwd&&s.cwd_exists)?s.cwd:fallbackCwd;
  launchAgent(s.agent,{cwd:targetCwd,sessionId:s.id,sessionFile:s.session_file||''});
}
function launchLatestAgent(id,latestCwd){
  var fallbackCwd=(document.getElementById('agentCwd').value||'').trim();
  launchAgent(id,{cwd:latestCwd||fallbackCwd,resumeLast:true});
}
async function closeAgents(stopServer){
  var stopSrv=(stopServer!==false);
  var msg=stopSrv?'关闭本工具打开的所有 agent 窗口，并停止模型服务释放显存？':'仅关闭本工具打开的 agent 窗口（模型服务保持运行）？';
  if(!confirm(msg))return;
  var r=await api('/api/agents/close','POST',{stop_server:stopSrv});
  showToast((r&&r.message)||'操作完成',5000);renderAgentState({state:'idle'});setTimeout(function(){pollStatus();loadAgents();},1000);
}
async function launchAgent(id,opts){
  opts=opts||{};
  var cwd=(opts.cwd!==undefined?String(opts.cwd):(document.getElementById('agentCwd').value||'')).trim();
  if(!opts.sessionId&&!opts.resumeLast){
    try{localStorage.setItem('agentCwd',cwd)}catch(e){}
  }
  var vis=document.getElementById('agentVision');
  var payload={
    agent:id,
    cwd:cwd,
    vision:!!(vis&&vis.checked),
    shell:selectedAgentShell(),
    session_id:opts.sessionId||'',
    session_file:opts.sessionFile||'',
    resume_last:!!opts.resumeLast
  };
  var r=await api('/api/agents/launch','POST',payload);
  if(!r||r.status==='error'){
    // 若会话原目录已失效导致恢复失败，尝试回退到当前输入框目录提示用户
    showToast((r&&r.message)||'启动失败',8000);return;
  }
  showToast(r.message,4000);
  renderAgentState({state:'starting',message:r.message});
}

async function rollbackLlama(){
  var st=await api('/api/status');
  if(st&&st.server_running){showToast('请先停止服务器，再回退 llama.cpp', 6000);return}
  if(!confirm('切换回上一版本的 llama.cpp？\n当前版本会保留，再点一次即可换回。'))return;
  document.getElementById('btnRollbackLlama').disabled=true;
  logLineCount=0;document.getElementById('deployLog').textContent='↩️ 开始回退 llama.cpp...\n';
  var r=await api('/api/llama/rollback','POST');
  if(r&&r.status==='error'){
    showToast(r.message||'启动回退失败', 8000);
    loadEngineInfo();
    return;
  }
  startLogPoll();
}

async function loadBench(){
  var box=document.getElementById('benchContent');if(!box)return;
  var r=await api('/api/bench/reports');
  if(!r||!r.reports){box.textContent='无法读取测试结果';return}
  if(!r.reports.length){box.innerHTML='<span class="form-hint">还没有测试结果</span>';return}
  var names=r.agent_names||{};
  box.innerHTML=r.reports.map(function(rep){
    var m=rep.meta||{},id=rep.id||'';
    var when=id.length>=15?id.slice(0,4)+'-'+id.slice(4,6)+'-'+id.slice(6,8)+' '+id.slice(9,11)+':'+id.slice(11,13):id;
    var info=m.model?esc(m.model)+' · '+esc(m.engine||'')+' · 上下文 '+esc(String(m.n_ctx||'')):'（这次运行未记录模型与引擎）';
    var agentsOrder=[],tasks=[];
    rep.results.forEach(function(x){if(agentsOrder.indexOf(x.agent)<0)agentsOrder.push(x.agent);
      if(!tasks.some(function(t){return t.task===x.task}))tasks.push({task:x.task,title:x.title})});
    var head='<tr><th style="text-align:left">agent</th>'+tasks.map(function(t){return '<th style="text-align:left">'+esc(t.title)+'</th>'}).join('')+'</tr>';
    var rows=agentsOrder.map(function(a){
      return '<tr><td>'+esc(names[a]||a)+'</td>'+tasks.map(function(t){
        var x=rep.results.filter(function(y){return y.agent===a&&y.task===t.task})[0];
        if(!x)return '<td class="form-hint">—</td>';
        var ok=x.passed===x.total;
        return '<td><span class="tag '+(ok?'tag-green':'tag-red')+'">'+x.passed+'/'+x.total+'</span> '+esc(String(x.minutes))+' 分钟'+(x.timed_out?' · 超时':'')+'</td>';
      }).join('')+'</tr>';
    }).join('');
    return '<div style="margin:12px 0"><div style="font-weight:600">'+esc(when)+'</div><div class="form-hint">'+info+'</div>'+
      '<div style="overflow-x:auto"><table style="border-collapse:collapse;width:100%;margin-top:6px">'+head+rows+'</table></div>'+
      '<div class="form-hint">'+esc(rep.report)+'</div></div>';
  }).join('');
}

async function loadStrataInfo(){
  var box=document.getElementById('strataContent');if(!box)return;
  var btn=document.getElementById('btnUpgradeStrata');
  var r=await api('/api/strata/info');
  if(!r||r.status==='error'){box.textContent='无法读取 Strata 信息';return}
  if(!r.installed){
    box.innerHTML='<span class="form-hint">未安装</span>';
    if(btn){btn.disabled=true;btn.textContent='⬆️ 一键升级 Strata';}
    return;
  }
  if(r.error){
    box.innerHTML='<span class="form-hint">'+esc(r.error)+'</span>';
    if(btn){btn.disabled=false;btn.textContent='⬆️ 尝试升级 Strata';}
    return;
  }
  var tag=r.update_available?' <span class="tag tag-green">可升级</span>':' <span class="tag tag-blue">已是最新</span>';
  var v=function(a,b){return esc(a||'未安装')+(b&&b!==a?' → '+esc(b):'')};
  box.innerHTML=
    '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px">'+
    '<div class="form-group"><div class="form-label">引擎</div><div style="font-weight:600">'+v(r.engine,r.engine_offered)+(r.engine_variant?' · '+esc(r.engine_variant):'')+'</div></div>'+
    '<div class="form-group"><div class="form-label">Qwen4 专用引擎</div><div style="font-weight:600">'+v(r.qwen4_engine,r.qwen4_offered)+'</div></div>'+
    '<div class="form-group"><div class="form-label">控制程序</div><div style="font-weight:600">'+v(r.control,r.control_offered)+'</div></div>'+
    '<div class="form-group"><div class="form-label">状态</div><div style="font-weight:600">'+tag+'</div></div>'+
    '</div>';
  if(btn){
    btn.disabled=!r.update_available;
    btn.textContent=r.update_available?'⬆️ 一键升级 Strata':'✅ 已是最新';
  }
}

async function upgradeStrata(){
  var st=await api('/api/status');
  if(st&&st.server_running&&st.server_engine==='strata'){showToast('请先停止服务器，再升级 Strata', 6000);return}
  if(!confirm('从 Strata 官方签名更新源升级引擎与控制程序？\n新引擎会先试启动，失败自动保留当前版本。'))return;
  document.getElementById('btnUpgradeStrata').disabled=true;
  logLineCount=0;document.getElementById('deployLog').textContent='⬆️ 开始升级 Strata...\n';
  var r=await api('/api/strata/update','POST');
  if(r&&r.status==='error'){
    showToast(r.message||'启动升级失败', 8000);
    document.getElementById('btnUpgradeStrata').disabled=false;
    return;
  }
  startLogPoll();
}

async function upgradeLlama(){
  var st=await api('/api/status');
  if(st&&st.server_running){showToast('请先停止服务器，再升级 llama.cpp', 6000);return}
  if(!confirm('升级 llama.cpp 到最新版本？\n会自动匹配本机显卡与驱动；新引擎识别不到 GPU 等失败情况会自动回滚，\n成功后当前版本保留为“上一版本”，可随时一键回退。'))return;
  document.getElementById('btnUpgradeLlama').disabled=true;
  logLineCount=0;document.getElementById('deployLog').textContent='⬆️ 开始升级 llama.cpp...\n';
  var r=await api('/api/llama/update','POST');
  if(r&&r.status==='error'){
    showToast(r.message||'启动升级失败', 8000);
    document.getElementById('btnUpgradeLlama').disabled=false;
    return;
  }
  startLogPoll();
}

function startLogPoll(){
  if(logPollTimer)clearInterval(logPollTimer);
  logPollTimer=setInterval(async function(){
    var data=await api('/api/deploy/log?since='+logLineCount);
    if(data.lines&&data.lines.length){
      var box=document.getElementById('deployLog');
      data.lines.forEach(function(line){
        var span=document.createElement('span');
        if(line.indexOf('✅')>=0)span.className='log-ok';
        else if(line.indexOf('❌')>=0)span.className='log-err';
        else if(line.indexOf('⚠')>=0)span.className='log-warn';
        else if(line.indexOf('📌')>=0||line.indexOf('🔍')>=0||line.indexOf('🚀')>=0)span.className='log-info';
        span.textContent=line+'\n';box.appendChild(span);
      });
      box.scrollTop=box.scrollHeight;logLineCount=data.total;
    }
    if(!data.running){clearInterval(logPollTimer);logPollTimer=null;
      document.getElementById('btnDeploy').disabled=false;
      var up=document.getElementById('btnUpgradeLlama');if(up)up.disabled=false;
      pollStatus();loadEngineInfo();loadStrataInfo();}
  },1000);
}

async function startServer(vision){
  var r=await api('/api/server/start','POST',{vision:vision});
  showToast((r&&r.message)?r.message:'操作完成');setTimeout(pollStatus,2000);
}
async function stopServer(){
  var r=await api('/api/server/stop','POST');
  showToast((r&&r.message)?r.message:'操作完成');setTimeout(pollStatus,1000);
}

async function publishLan(){
  var r=await api('/api/lan/publish','POST',{});
  showToast((r&&r.message)?r.message:'操作完成');
  setTimeout(pollStatus,1200);
}
async function startGateway(){
  var r=await api('/api/gateway/start','POST',{});
  showToast((r&&r.message)?r.message:'操作完成');
  setTimeout(pollStatus,1000);
}
async function stopGateway(){
  var r=await api('/api/gateway/stop','POST',{});
  showToast((r&&r.message)?r.message:'操作完成');
  setTimeout(pollStatus,1000);
}
async function openFirewall(){
  if(!confirm('将尝试放行 llama-deploy 的服务端口和兼容网关端口。Windows 可能需要管理员权限，是否继续？'))return;
  var r=await api('/api/lan/firewall','POST',{});
  showToast((r&&r.message)?r.message:'操作完成');
}

function renderLan(st){
  var box=document.getElementById('lanContent');if(!box)return;
  var ip=firstLanIp(st), apiPort=st.port||8080, gwPort=st.gateway_port||11434;
  var llamaUrl='http://'+ip+':'+apiPort;
  var openaiUrl='http://'+ip+':'+apiPort+'/v1';
  var compatBase='http://'+ip+':'+gwPort;
  var compatOpenAI=compatBase+'/v1';
  var managerUrl='http://'+ip+':'+location.port;
  var key=st.gateway_api_key||'local-no-key-needed';
  var alias=st.gateway_model_alias||'llama-deploy-local';
  var rows=[
    ['OpenAI 兼容','Chat Completions / Responses：Cherry Studio、Open WebUI、Continue、Codex 等',compatOpenAI],
    ['Anthropic 兼容','Claude Code 等使用 Anthropic 协议的软件',compatBase],
    ['Ollama 兼容','支持 Ollama 的软件，填 OLLAMA_HOST',compatBase],
    ['Gemini 兼容','Gemini CLI 等使用 Gemini 协议的软件',compatBase],
    ['直连模型服务','OpenAI 协议、不经网关，性能最高（不做协议转换）',openaiUrl]
  ];
  box.innerHTML=
    '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;font-size:13px">'+
    '<div><div style="color:var(--text3)">局域网 IP</div><strong>'+esc((st.lan_ips||[]).join(' / '))+'</strong></div>'+
    '<div><div style="color:var(--text3)">llama-server</div><span class="status-dot '+(st.server_running?'green':'red')+'"></span> '+(st.server_running?'运行中':'未运行')+' · <a href="'+llamaUrl+'" target="_blank">'+esc(llamaUrl)+'</a></div>'+
    '<div><div style="color:var(--text3)">兼容网关</div><span class="status-dot '+(st.gateway_running?'green':'red')+'"></span> '+(st.gateway_running?'运行中':'未运行')+' · <a href="'+compatBase+'" target="_blank">'+esc(compatBase)+'</a></div>'+
    '<div><div style="color:var(--text3)">管理界面</div><a href="'+managerUrl+'" target="_blank">'+esc(managerUrl)+'</a></div>'+
    '</div>'+
    '<div class="form-hint" style="margin-top:12px">本机使用请直接用上方「一键启动 Agent」。下面的地址供局域网内其他电脑或其他软件接入：'+
    '模型名填 <code>'+esc(alias)+'</code>，API Key 填 <code>'+esc(key)+'</code>（未启用鉴权时任意值均可）。</div>'+
    '<div style="overflow-x:auto;margin-top:8px"><table style="width:100%;border-collapse:collapse;font-size:13px">'+
    rows.map(function(r){
      return '<tr style="border-top:1px solid var(--border)"><td style="padding:6px 8px;white-space:nowrap"><strong>'+esc(r[0])+'</strong></td>'+
        '<td style="padding:6px 8px;color:var(--text3)">'+esc(r[1])+'</td>'+
        '<td style="padding:6px 8px"><code style="word-break:break-all">'+esc(r[2])+'</code></td>'+
        '<td style="padding:6px 8px"><button class="btn btn-ghost btn-sm" onclick="copyText('+esc(JSON.stringify(r[2]))+')">复制</button></td></tr>';
    }).join('')+
    '</table>'+
    '</div>';
}

async function pollStatus(){
  var st=await api('/api/status');if(!st||st.error)return;
  var llamaInfo=st.llama_version?('版本 '+st.llama_version+(st.llama_build?'<br><span style="font-size:12px;color:var(--text3)">'+st.llama_build+'</span>':'')):'未知';
  var modelDot=st.model_deployed?'green':(st.model_exists?'yellow':'red');
  var modelText='未部署';
  if(st.model_deployed)modelText=st.model_file+' ('+st.model_size_mb+'MB)';
  if(st.model_size_mismatch)modelText+=' · 大小与市场记录不同';
  if(st.strata_context)modelText+=' · 上下文 '+formatNum(st.strata_context)+' token';
  document.getElementById('statusContent').innerHTML=
    '<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;font-size:14px">'+
    '<div><span style="color:var(--text3)">服务器</span><br>'+
    '<span class="status-dot '+(st.server_running?'green':'red')+'"></span> '+
    '<strong>'+(st.server_running?'运行中':'未运行')+'</strong>'+
    (st.server_pid?' (PID:'+st.server_pid+')':'')+
    // Strata 用 127.0.0.1：llama.cpp 的网页是 PWA（llama-ui），它的 Service Worker 留在 localhost:端口 上，
    // 换成 Strata 后浏览器仍从缓存打开 llama.cpp 页面。两个引擎分开用不同的地址就互不干扰。
    (st.server_running?'<br><a href="http://'+(st.server_engine==='strata'?'127.0.0.1':'localhost')+':'+st.port+'" target="_blank">🌐 打开 '+(st.server_engine==='strata'?'Strata 网页':'Web UI')+' →</a>':'')+
    '</div><div><span style="color:var(--text3)">模型</span><br>'+
    '<span class="status-dot '+modelDot+'"></span> '+esc(modelText)+
    '</div><div><span style="color:var(--text3)">视觉模块</span><br>'+
    '<span class="status-dot '+((st.mmproj_deployed||st.strata_vision_active)?'green':(st.mmproj_file?'red':'yellow'))+'"></span> '+
    (st.strata_qwen4?(st.strata_vision_active?'Strata 图文模式':'由 Strata 视觉启动流程准备'):
      (st.mmproj_deployed?esc(st.mmproj_file):(st.mmproj_file?'未下载':'未配置')))+
    '</div><div><span style="color:var(--text3)">API 端口</span><br><strong>'+st.port+'</strong></div>'+
    '<div><span style="color:var(--text3)">兼容网关</span><br>'+
    '<span class="status-dot '+(st.gateway_running?'green':'red')+'"></span> '+
    '<strong>'+(st.gateway_running?'运行中':'未运行')+'</strong>'+
    (st.gateway_pid?' (PID:'+st.gateway_pid+')':'')+
    '</div><div><span style="color:var(--text3)">llama.cpp</span><br>'+llamaInfo+'</div></div>';
  renderLan(st);
}

// ===== 系统信息 =====
function updateSystemPage(){
  var i=sysInfo,rec=deviceRec||{};
  document.getElementById('systemInfo').innerHTML=
    '<div class="card"><div class="card-title">🖥️ 硬件</div>'+
    '<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px">'+
    '<div class="form-group"><div class="form-label">操作系统</div><div style="font-size:18px;font-weight:600">'+i.os+' '+i.arch+'</div></div>'+
    '<div class="form-group"><div class="form-label">CPU</div><div style="font-size:18px;font-weight:600">'+i.cpu_count+' 核'+(i.is_arm?' (ARM)':'')+'</div></div>'+
    '<div class="form-group"><div class="form-label">内存</div><div style="font-size:18px;font-weight:600">'+i.ram_gb+' GB</div>'+
    '<div class="form-hint">可用: '+(i.ram_avail_gb||'?')+' GB</div></div>'+
    '<div class="form-group"><div class="form-label">磁盘</div><div style="font-size:18px;font-weight:600">'+i.disk_free_gb+' GB 可用</div></div>'+
    '<div class="form-group" style="grid-column:1/-1"><div class="form-label">GPU 设备列表</div>'+gpuInventoryHtml(i)+'</div>'+
    '</div></div>'+
    '<div class="card"><div class="card-title">💡 AI 建议</div><div style="font-size:14px;line-height:2">'+
    (rec.gpu_max_model_gb
      ?'<div>🎮 估算权重预算: <span class="tag tag-blue">约 '+rec.gpu_max_model_gb+' GiB</span></div>'
      :'<div>📦 推荐量化: <span class="tag tag-green">'+esc(rec.recommended_quant||'Q4_K_M')+'</span></div>')+
    '<div>📐 参考 ctx: <span class="tag tag-yellow">'+(rec.recommended_ctx!=null?rec.recommended_ctx:2048)+'</span></div>'+
    gpuPlanHtml(rec)+
    '<hr style="border-color:var(--border);margin:8px 0">'+
    ((rec.tips||[]).map(function(t){return'<div>• '+esc(t)+'</div>'}).join(''))+
    '</div></div>';
}

// 页面切到后台时暂停轮询：此前 setInterval 从不清理，隐藏时仍在持续请求。
var statusTimer=null;
function startStatusPolling(){
  if(statusTimer) return;
  statusTimer=setInterval(pollStatus,10000);
}
function stopStatusPolling(){
  if(statusTimer){clearInterval(statusTimer);statusTimer=null}
}
document.addEventListener('visibilitychange',function(){
  if(document.hidden){stopStatusPolling()}else{pollStatus();startStatusPolling()}
});
window.addEventListener('beforeunload',function(){stopStatusPolling();stopLogPolling()});
init();startStatusPolling();
</script>
</body>
</html>"""


# ============================================================
#  主入口
# ============================================================

def main():
    global SERVER_HOST
    port = DEFAULT_PORT
    host = "127.0.0.1"
    for i, arg in enumerate(sys.argv[1:]):
        if arg in ("--port", "-p") and i + 2 <= len(sys.argv[1:]):
            port = int(sys.argv[i + 2])
        if arg == "--host" and i + 2 <= len(sys.argv[1:]):
            host = sys.argv[i + 2]
    SERVER_HOST = host

    if not CONFIG_FILE.exists():
        save_config(default_config())
        print(f"📝 已创建默认配置: {CONFIG_FILE}")

    server = http.server.ThreadingHTTPServer((host, port), APIHandler)

    # 逐行按显示宽度补齐，避免中文/emoji（终端里占两列）把边框顶歪。
    def _w(text: str) -> int:
        return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
                   for ch in text)

    lines = [
        f"🦙 llama-deploy 智能管理器 v{VERSION}",
        None,
        f"🌐 管理界面: http://localhost:{port}",
        f"📡 监听地址: http://{host}:{port}",
        None,
        "Ctrl+C 退出",
    ]
    inner = max(_w(x) for x in lines if x) + 4
    print()
    print("╔" + "═" * inner + "╗")
    for index, text in enumerate(lines):
        if text is None:
            print("║" + " " * inner + "║")
        else:
            print("║  " + text + " " * (inner - 2 - _w(text)) + "║")
        if index == 0:
            print("╠" + "═" * inner + "╣")
    print("╚" + "═" * inner + "╝")
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("⚠️  管理器正在监听非回环地址，局域网内其他设备可以访问；"
              "请确认所处网络可信")
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 再见！")
        server.server_close()


if __name__ == "__main__":
    main()
