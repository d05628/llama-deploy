"""一键用本地模型启动 agent 软件（Claude Code / Codex / Gemini CLI）。

隔离原则：只影响本工具打开的那个终端窗口。
- 环境变量只写进生成的启动器（.ps1 / .cmd / .sh），不改系统或用户级环境变量；
- 每个 agent 使用 llama-deploy/agents/<id>/ 下独立的配置目录
  （CLAUDE_CONFIG_DIR / CODEX_HOME / GEMINI_CLI_HOME），官方的 ~/.claude、
  ~/.codex、~/.gemini 一个字节都不碰，登录状态和会话历史互不混用；
- 平时直接运行 claude / codex / gemini，仍然走官方通道。
"""
from datetime import datetime
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

IS_WIN = platform.system() == "Windows"

AGENTS = {
    # 顺序与简介依据 agent_bench/ 实测（Qwen3.8-27B IQ4_XS，RTX 5060 Ti 16GB，2026-09-26）
    "codex": {"name": "Codex", "command": "codex", "tag": "推荐·最准",
              "desc": "OpenAI 出品。实测四题全过，理解最准（电影解读能从台词推断出人物）。"
                      "改代码、跑命令都在沙箱里，只能写工作目录。适合要求准确的任务",
              "install": "npm install -g @openai/codex"},
    "opencode": {"name": "OpenCode", "command": "opencode", "tag": "推荐·最快",
                 "desc": "开源、界面美观。实测四题全过且最快（修 bug 1.5 分钟），Blender 动画做得最好。"
                         "适合日常编程与自动化，效率优先",
                 "install": "npm install -g opencode-ai@latest"},
    # Qwen Code 是 Qwen 官方的 CLI agent，工具调用格式针对 Qwen 系列调过
    "qwen": {"name": "Qwen Code", "command": "qwen", "tag": "交互推荐",
             "desc": "Qwen 官方出品，工具调用针对 Qwen 模型调优，边聊边确认的体验最好；开「看图」后可操作桌面软件。"
                     "注意：别开全自动批准——实测它的命令白名单在自动模式下不生效",
             "install": "npm install -g @qwen-code/qwen-code@latest"},
    "claude": {"name": "Claude Code", "command": "claude",
               "desc": "Anthropic 出品，功能最全（子任务、计划模式、MCP）。实测四题全过，"
                       "但偶有过度推断（认错人）和构图欠佳",
               "install": "npm install -g @anthropic-ai/claude-code"},
    # Aider 以 git 为中心、提示词精简，适合上下文有限的本地模型
    "aider": {"name": "Aider", "command": "aider", "tag": "只改代码",
              "desc": "以 git 为中心：改文件自动确认、每次改动自动提交（/undo 撤销）。实测修 bug 最快（1 分钟）；"
                      "不执行命令、不看图，适合纯代码修改",
              "install": "python -m pip install aider-install && aider-install"},
    # 提示词针对 Gemini 模型调过；Qwen Code 是它针对 Qwen 调优的分支
    "gemini": {"name": "Gemini CLI", "command": "gemini", "tag": "备用",
               "desc": "Google 出品。实测 SVG 画得最好，但提示词针对 Gemini 调优、命令白名单在自动模式下不生效。"
                       "若弹出登录选项，选「Use Gemini API Key」即可，无需登录 Google",
               "install": "npm install -g @google/gemini-cli"},
}

SHELL_LABELS = {
    "pwsh": "PowerShell 7 (pwsh)",
    "powershell": "Windows PowerShell",
    "cmd": "CMD (传统终端)",
    "sh": "POSIX Shell",
}

# 启动器里的值会被 cmd 解析，这些字符无法安全地写进 set 语句
_UNSAFE_CHARS = set('"%\r\n')
_UNSAFE_CONTROL_CHARS = set("\r\n\x00")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# 窗口标题前缀：「关闭 agent」按它找到本工具打开的窗口
WINDOW_TITLE_PREFIX = "llama-deploy agent - "
# cmd 按系统代码页（中文系统为 GBK）解析 .cmd 文件；mbcs 编解码器只在 Windows 上存在
LAUNCHER_ENCODING = "mbcs" if os.name == "nt" else "utf-8"


def _ps_quote(value: str) -> str:
    """用单引号转义写入 PowerShell 脚本的字面量，避免任何变量插值。"""
    return "'" + str(value).replace("'", "''") + "'"


def shell_executable(shell: str):
    """返回指定终端可执行文件的路径；不可用返回 None。"""
    key = (shell or "").strip().lower()
    if key == "pwsh":
        found = shutil.which("pwsh")
        if found:
            return Path(found)
        for p in (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "PowerShell" / "7" / "pwsh.exe",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "PowerShell" / "7" / "pwsh.exe",
        ):
            if p.is_file():
                return p
        return None
    if key == "powershell":
        found = shutil.which("powershell")
        if found:
            return Path(found)
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        p = sys_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        return p if p.is_file() else None
    if key == "cmd":
        found = shutil.which("cmd")
        if found:
            return Path(found)
        comspec = Path(os.environ.get("ComSpec", r"C:\Windows\System32\cmd.exe"))
        return comspec if comspec.is_file() else None
    if key == "sh":
        found = shutil.which("sh")
        return Path(found) if found else None
    return None


def detect_shells() -> list:
    """列出当前系统可用的终端类型。"""
    if IS_WIN:
        exes = {sid: shell_executable(sid) for sid in ("pwsh", "powershell", "cmd")}
        rec = "pwsh" if exes["pwsh"] else ("powershell" if exes["powershell"] else "cmd")
        return [
            {
                "id": sid,
                "label": SHELL_LABELS[sid],
                "available": exes[sid] is not None,
                "path": str(exes[sid]) if exes[sid] else "",
                "recommended": sid == rec,
            }
            for sid in ("pwsh", "powershell", "cmd")
        ]
    sh_exe = shell_executable("sh")
    return [{
        "id": "sh",
        "label": SHELL_LABELS["sh"],
        "available": True,
        "path": str(sh_exe) if sh_exe else "/bin/sh",
        "recommended": True,
    }]


def preferred_shell() -> str:
    """返回当前机器默认推荐的终端类型。"""
    if not IS_WIN:
        return "sh"
    if shell_executable("pwsh"):
        return "pwsh"
    if shell_executable("powershell"):
        return "powershell"
    return "cmd"


def resolve_shell(shell=None, *, require_available: bool = False) -> str:
    """解析并校验终端类型。shell=None 保持与旧版一致（Windows 下默认 cmd）。"""
    if shell is None:
        resolved = "cmd" if IS_WIN else "sh"
    else:
        raw = str(shell).strip().lower()
        if raw in ("", "auto"):
            resolved = preferred_shell()
        elif IS_WIN and raw in ("pwsh", "powershell", "cmd"):
            resolved = raw
        elif not IS_WIN and raw == "sh":
            resolved = "sh"
        else:
            raise ValueError(f"当前系统不支持终端类型: {shell}")
    if require_available and shell_executable(resolved) is None:
        raise ValueError(f"终端不可用或未安装: {resolved}")
    return resolved


def launcher_filename(agent: str, shell=None, resume: bool = False) -> str:
    """返回对应终端与用途的启动器文件名（续聊独立成文件，不覆盖新对话快捷方式）。"""
    resolved = resolve_shell(shell)
    ext = ".ps1" if resolved in ("pwsh", "powershell") else (".cmd" if resolved == "cmd" else ".sh")
    suffix = "-resume" if resume else ""
    return f"launch-{agent}{suffix}{ext}"


def find_tool_dirs() -> list:
    """找到 agent 常用、但通常不在 PATH 里的工具目录（目前是 Blender），取最新版本。"""
    if not IS_WIN:
        return []
    found = []
    for drive in "CDEFGHIJ":
        for root in (f"{drive}:\\Program Files\\Blender Foundation", f"{drive}:\\Blender Foundation"):
            base = Path(root)
            if base.is_dir():
                found += [p.parent for p in base.glob("*/blender.exe")]
    if not found:
        return []

    def version(p: Path):
        nums = [int(x) for x in p.name.replace("Blender", "").strip().split(".") if x.isdigit()]
        return nums or [0]
    return [max(found, key=version)]


def command_path(agent: str):
    """找到 agent 可执行文件。PATH 里没有时再看常见安装位置：

    aider-install 装到 ~/.local/bin，虽然会改用户 PATH，但已在运行的管理器进程看不到新 PATH，
    实测装完后界面仍显示"未安装"。
    """
    command = AGENTS[agent]["command"]
    found = shutil.which(command)
    if found:
        return Path(found)
    for candidate in (Path.home() / ".local" / "bin" / (command + (".exe" if IS_WIN else "")),):
        if candidate.is_file():
            return candidate
    return None


def installed(agent: str) -> bool:
    return command_path(agent) is not None


def agent_home(base_dir: Path, agent: str) -> Path:
    return base_dir / "agents" / agent


def build_env(agent: str, home: Path, gateway: str, alias: str, api_key: str, n_ctx: int) -> dict:
    """返回注入到该 agent 进程的环境变量。值为空字符串表示"在该窗口里清除继承来的同名变量"。"""
    if agent == "claude":
        return {
            "CLAUDE_CONFIG_DIR": str(home),
            "ANTHROPIC_BASE_URL": gateway,
            "ANTHROPIC_AUTH_TOKEN": api_key,
            # 清掉可能继承自用户环境的官方 Key，否则它会覆盖网关、把请求发往官方
            "ANTHROPIC_API_KEY": "",
            "ANTHROPIC_MODEL": alias,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": alias,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": alias,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": alias,
            "ANTHROPIC_DEFAULT_FABLE_MODEL": alias,
            # 告诉 Claude Code 本地模型的真实窗口，自动压缩才会在撑爆前触发
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(n_ctx),
            # 长提示词在本地可能要处理几分钟
            "API_TIMEOUT_MS": "3000000",
            # Glob 背后是 ripgrep，默认 20 秒超时；实测在 20 万目录的数据盘上全盘遍历要 6-8 分钟，
            # 默认值下"在整个硬盘里找文件"必然失败（未公开的变量，已核对 Claude Code 2.1.183）
            "CLAUDE_CODE_GLOB_TIMEOUT_SECONDS": "600",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_TELEMETRY": "1",
        }
    if agent == "codex":
        return {"CODEX_HOME": str(home), "LLAMA_DEPLOY_API_KEY": api_key}
    if agent == "gemini":
        return {
            "GEMINI_CLI_HOME": str(home),
            "GOOGLE_GEMINI_BASE_URL": gateway,
            "GEMINI_API_KEY": api_key,
        }
    if agent == "qwen":
        # QWEN_HOME 直接替代 ~/.qwen（已核对 qwen-code 0.24 源码）
        return {"QWEN_HOME": str(home), "LLAMA_DEPLOY_API_KEY": api_key}
    if agent == "opencode":
        # OPENCODE_CONFIG 指向我们目录里的配置；XDG_* 把它的全局配置、会话库、缓存都
        # 重定向到本目录（它按 XDG 规范存放，默认在 ~/.local/share/opencode 等处）。
        # 这些变量只在这个只运行 opencode 的窗口里生效。
        return {
            "OPENCODE_CONFIG": str(home / "opencode.json"),
            "XDG_CONFIG_HOME": str(home / "xdg" / "config"),
            "XDG_DATA_HOME": str(home / "xdg" / "data"),
            "XDG_STATE_HOME": str(home / "xdg" / "state"),
            "XDG_CACHE_HOME": str(home / "xdg" / "cache"),
            "LLAMA_DEPLOY_API_KEY": api_key,
        }
    if agent == "aider":
        return {"OPENAI_API_BASE": f"{gateway}/v1", "OPENAI_API_KEY": api_key}
    raise ValueError(f"未知 agent: {agent}")


def command_args(agent: str, home: Path, alias: str) -> list:
    """agent 命令后面追加的参数。"""
    if agent == "aider":
        return ["--model", f"openai/{alias}",
                "--model-metadata-file", str(home / "model-metadata.json"),
                "--no-show-model-warnings",
                # 文件改动自动确认（每次改动都会 git 提交，可 /undo 撤销）；
                # 不自动执行 shell 命令：Aider 的 --yes-always 会连"运行命令"也一并同意，
                # 所以干脆不让它提议执行命令
                "--yes-always", "--no-suggest-shell-commands"]
    if agent == "codex":
        # 交互界面不认 config.toml 里的 model，会换成 gpt-5.6-sol 这类 GPT 专用模型；
        # 那一类用 JavaScript "code mode" 驱动工具，本地模型用不了，每轮只写一段文字就停。
        # 命令行指定后走通用的 exec_command / apply_patch 工具
        args = ["-m", alias]
        if IS_WIN:
            # Codex 0.157 起默认启动共享后台服务，在管理员窗口里拒绝运行：
            # "start the Windows daemon from a non-elevated terminal"
            args.append("--no-daemon")
        return args
    return []


def resume_args(
    agent: str,
    home: Path,
    alias: str,
    session_id: str = "",
    *,
    resume_last: bool = False,
    session_file: str = "",
) -> list:
    """构建恢复历史聊天记录的命令行参数。"""
    base = command_args(agent, home, alias)
    sid = (session_id or "").strip()
    sfile = (session_file or "").strip()
    if not (sid or sfile or resume_last):
        return base
    if agent == "codex":
        return ["resume", *base, "--last" if resume_last else sid]
    if agent in ("claude", "qwen"):
        return [*base, "--continue"] if resume_last else [*base, "--resume", sid]
    if agent == "opencode":
        return [*base, "--continue"] if resume_last else [*base, "--session", sid]
    if agent == "gemini":
        if resume_last:
            return [*base, "--resume", "latest"]
        if sfile:
            return [*base, "--session-file", sfile]
        return [*base, "--resume", sid]
    if agent == "aider":
        args = [*base, "--restore-chat-history"]
        if sfile:
            args += ["--chat-history-file", sfile]
        return args
    return base


def codex_config(gateway: str, alias: str, n_ctx: int) -> str:
    # Codex 0.15x 起只支持 Responses 协议（wire_api = "chat" 已移除），网关的 /v1/responses 对应它
    return (
        "# 由 llama-deploy 生成，每次一键启动时覆盖；只作用于 CODEX_HOME 指向本目录的会话\n"
        f'model = "{alias}"\n'
        'model_provider = "llama_deploy"\n'
        f"model_context_window = {n_ctx}\n"
        f"model_auto_compact_token_limit = {int(n_ctx * 0.8)}\n"
        "\n"
        "[model_providers.llama_deploy]\n"
        'name = "llama-deploy (local)"\n'
        f'base_url = "{gateway}/v1"\n'
        'wire_api = "responses"\n'
        'env_key = "LLAMA_DEPLOY_API_KEY"\n'
        "stream_idle_timeout_ms = 600000\n"
        "stream_max_retries = 3\n"
        + (
            # Windows 上不配沙箱时，workspace-write 会被强制降为只读（"read-only under a managed
            # profile"），Codex 改不了任何文件、命令也被拒绝。unelevated 沙箱无需管理员提权，实测可写工作目录。
            '\n[windows]\nsandbox = "unelevated"\n' if IS_WIN else ""
        )
    )


def prepare_home(agent: str, home: Path, gateway: str, alias: str, n_ctx: int, vision: bool = False):
    """写入该 agent 独立配置目录里需要的文件（只写我们自己的目录）。

    vision：模型服务开了看图时，要在各工具的模型配置里显式声明支持图片。
    Qwen Code / OpenCode 对未知模型名一律按纯文本处理，不声明就不会把图片发给模型，
    实测它们都回答"当前模型不支持图片"。
    """
    home.mkdir(parents=True, exist_ok=True)
    if agent == "codex":
        (home / "config.toml").write_text(codex_config(gateway, alias, n_ctx), encoding="utf-8")
    elif agent == "qwen":
        path = home / "settings.json"
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            settings = {}
        settings["modelProviders"] = {"openai": [{
            "id": alias,
            "name": "llama-deploy (local)",
            "baseUrl": f"{gateway}/v1",
            "envKey": "LLAMA_DEPLOY_API_KEY",
            "generationConfig": {"contextWindowSize": n_ctx, "modalities": {"image": bool(vision)}},
        }]}
        settings.setdefault("security", {}).setdefault("auth", {})["selectedType"] = "openai"
        settings.setdefault("model", {})["name"] = alias
        path.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    elif agent == "opencode":
        config = {
            "$schema": "https://opencode.ai/config.json",
            "provider": {"llama-deploy": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "llama-deploy (local)",
                "options": {"baseURL": f"{gateway}/v1", "apiKey": "{env:LLAMA_DEPLOY_API_KEY}"},
                "models": {alias: {"name": "本地模型", "attachment": bool(vision),
                                   "modalities": {"input": ["text", "image"] if vision else ["text"],
                                                  "output": ["text"]},
                                   "limit": {
                    "context": n_ctx, "output": max(4096, min(32768, n_ctx // 4))}}},
            }},
            "model": f"llama-deploy/{alias}",
            # 标题生成等后台任务也走本地模型，不去连云端
            "small_model": f"llama-deploy/{alias}",
            # 快照会对整个工作目录做 git 备份：实测工作目录是用户主目录时一直卡在快照、毫无反应
            "snapshot": False,
        }
        (home / "opencode.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    elif agent == "aider":
        metadata = {f"openai/{alias}": {
            "max_input_tokens": n_ctx, "max_tokens": max(4096, min(32768, n_ctx // 4)),
            "input_cost_per_token": 0, "output_cost_per_token": 0,
            "litellm_provider": "openai", "mode": "chat", "supports_vision": bool(vision),
        }}
        (home / "model-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    elif agent == "gemini":
        settings_dir = home / ".gemini"
        settings_dir.mkdir(exist_ok=True)
        path = settings_dir / "settings.json"
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            settings = {}
        # 预选 API Key 认证，否则首次启动会弹出 Google 登录
        settings.setdefault("security", {}).setdefault("auth", {})["selectedType"] = "gemini-api-key"
        path.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")


PROJECT_DIR = Path(__file__).resolve().parent


def default_workspace() -> Path:
    """agent 默认工作目录：项目内的 workspace/（已 git 忽略），渲染帧等产物不占系统盘。
    不用用户主目录：agent 会扫描/快照整个工作目录，主目录太大。"""
    return PROJECT_DIR / "workspace"


def git_isolation_env(cwd: Path) -> dict:
    """工作目录在本项目内时，挡住 git 向上找到 llama-deploy 自己的仓库：
    否则 OpenCode 会把整个项目当成工程做快照，agent 的 git add/commit 会提交到本仓库。"""
    try:
        Path(cwd).resolve().relative_to(PROJECT_DIR)
    except ValueError:
        return {}
    return {"GIT_CEILING_DIRECTORIES": str(PROJECT_DIR)}


def workspace_warning(path: Path) -> str:
    """工作目录过大（用户主目录、盘符根目录）时返回提示；正常返回空字符串。"""
    resolved = path.resolve()
    if resolved == Path.home().resolve():
        return "工作目录是整个用户目录：agent 会扫描其中所有文件，OpenCode 等会因此长时间无响应，建议换成具体的项目文件夹"
    if resolved.parent == resolved:
        return "工作目录是整个磁盘根目录：agent 会扫描整盘文件，建议换成具体的项目文件夹"
    return ""


def legacy_workspace() -> Path:
    """1.6.0 及更早的默认工作目录；网页会在浏览器里记住它，搬走后不能再报"不存在"。"""
    return Path.home() / "llama-agent-workspace"


def validate_cwd(cwd: str) -> Path:
    path = Path(os.path.expanduser(cwd)).resolve() if (cwd or "").strip() else None
    if path is None or (not path.exists() and path in (legacy_workspace().resolve(), default_workspace().resolve())):
        path = default_workspace()
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve()
    if not path.is_dir():
        raise ValueError(f"工作目录不存在: {path}")
    if _UNSAFE_CHARS & set(str(path)):
        raise ValueError("工作目录路径含有 \" 或 % 等无法安全传给终端的字符")
    return path


def _gateway_start_command(base_dir: Path) -> str:
    compat = base_dir / "compat.py"
    if not compat.exists() or _UNSAFE_CHARS & set(sys.executable + str(compat)):
        return ""
    return f'"{sys.executable}" "{compat}" start'


def write_launcher(
    base_dir: Path,
    agent: str,
    env: dict,
    cwd: Path,
    args: list = (),
    extra_path: list = (),
    *,
    shell=None,
    filename: str = "",
    upstream_url: str = "",
    gateway_url: str = "",
) -> Path:
    """生成可重复双击或由管理器拉起的启动器。环境变量只在这个窗口的进程里生效。"""
    resolved_shell = resolve_shell(shell)
    env = {**env, **git_isolation_env(cwd)}
    is_ps = resolved_shell in ("pwsh", "powershell")
    unsafe = _UNSAFE_CONTROL_CHARS if (is_ps or resolved_shell == "sh") else _UNSAFE_CHARS
    for key, value in list(env.items()) + [("args", str(a)) for a in args]:
        if not _ENV_KEY_RE.fullmatch(key) and key != "args":
            raise ValueError(f"环境变量名不合法: {key}")
        if unsafe & set(str(value)):
            raise ValueError(f"{key} 的值含有无法安全写入启动器的字符")
    for label, extra in (("upstream_url", upstream_url), ("gateway_url", gateway_url)):
        if _UNSAFE_CONTROL_CHARS & set(extra or ""):
            raise ValueError(f"{label} 含有控制字符")

    name = AGENTS[agent]["name"]
    command = AGENTS[agent]["command"]
    base_command = command
    out_dir = base_dir / "agents"
    out_dir.mkdir(parents=True, exist_ok=True)
    target_name = filename or launcher_filename(agent, resolved_shell)
    path = out_dir / target_name

    if is_ps:
        is_resume = "-resume" in target_name
        lines = [
            "# 由 llama-deploy 生成；环境变量与目录设置仅作用于当前终端窗口",
            "$ErrorActionPreference = 'Continue'",
            "try { $OutputEncoding = [System.Text.UTF8Encoding]::new($false) } catch {}",
            f"try {{ $Host.UI.RawUI.WindowTitle = {_ps_quote(WINDOW_TITLE_PREFIX + name)} }} catch {{}}",
        ]
        for k, v in env.items():
            if v == "":
                lines.append(f"Remove-Item -Path {_ps_quote('Env:' + k)} -ErrorAction SilentlyContinue")
            else:
                lines.append(f"$env:{k} = {_ps_quote(v)}")
        lines.append(f"$env:PWD = {_ps_quote(str(cwd))}")
        for tool_dir in extra_path:
            td = str(tool_dir).strip()
            if td and not (_UNSAFE_CONTROL_CHARS & set(td)):
                lines.append(
                    f"$__llamaAddPath = {_ps_quote(td)}; "
                    "if ($__llamaAddPath -and (($env:PATH -split ';') -notcontains $__llamaAddPath)) "
                    "{ $env:PATH = \"$env:PATH;$__llamaAddPath\" }"
                )
        lines.append(f"Set-Location -LiteralPath {_ps_quote(str(cwd))}")
        banner = (
            f"{name} 正在使用本地模型"
            + ("（恢复历史对话；仅此窗口生效；平时直接运行 " if is_resume else "（仅此窗口生效；平时直接运行 ")
            + f"{base_command} 仍走官方）"
        )
        lines.append(f"Write-Host {_ps_quote(banner)} -ForegroundColor Cyan")
        compat = base_dir / "compat.py"
        if compat.exists():
            lines.append(
                f"& {_ps_quote(sys.executable)} {_ps_quote(str(compat))} 'start' *> $null"
            )
            lines.append(
                "if ($LASTEXITCODE -ne 0) { "
                "Write-Host '[警告] 兼容网关启动失败，请在管理器里查看网关日志 (.compat-server.log)' -ForegroundColor Yellow "
                "}"
            )
        if upstream_url:
            props_url = upstream_url.rstrip("/") + "/props"
            lines.append(
                f"try {{ $null = Invoke-WebRequest -UseBasicParsing -Uri {_ps_quote(props_url)} "
                "-TimeoutSec 2 -ErrorAction Stop } catch { "
                "Write-Host '[警告] 本地模型服务未响应，请确认模型服务已在管理器启动，否则 agent 会一直等待重连' -ForegroundColor Yellow }"
            )
        ps_args = " ".join(_ps_quote(str(a)) for a in args)
        lines.append(f"& {_ps_quote(base_command)}" + (f" {ps_args}" if ps_args else ""))
        lines.append(
            f"if ($LASTEXITCODE -ne 0) {{ Write-Host ('[提示] ' + {_ps_quote(name)} + "
            f"' 已退出 (退出码: ' + $LASTEXITCODE + ')') -ForegroundColor Yellow }}"
        )
        with open(path, "w", encoding="utf-8-sig", errors="replace", newline="") as f:
            f.write("\r\n".join(lines) + "\r\n")
        return path

    if IS_WIN and resolved_shell == "cmd":
        # 不切换到 UTF-8 代码页（chcp 65001）：Windows 10 旧版控制台在该模式下，Qwen Code 这类
        # 全屏终端界面写屏会报 "write UNKNOWN" 直接闪退。启动器改用系统代码页（中文系统为 GBK）保存。
        lines = ["@echo off", f"title {WINDOW_TITLE_PREFIX}{name}"]
        lines += [f'set "{k}={v}"' for k, v in env.items()]
        # cmd 的 cd 不会更新 PWD；从 Git Bash 等环境继承来的旧 PWD 会让部分工具
        # （实测 OpenCode）把文件写到启动管理器的目录，而不是用户选的工作目录
        lines.append(f'set "PWD={cwd}"')
        for tool_dir in extra_path:
            if not (_UNSAFE_CHARS & set(str(tool_dir))):
                lines.append(f'set "PATH=%PATH%;{tool_dir}"')
        cmd_line = " ".join([command] + [f'"{a}"' if " " in str(a) else str(a) for a in args])
        lines += [f'cd /d "{cwd}"',
                  f"echo {name} 正在使用本地模型（仅此窗口生效；平时直接运行 {base_command} 仍走官方）"]
        # 重启电脑后直接双击启动器时网关不在运行，Codex 只会一直显示
        # "Reconnecting... waiting for network"；compat.py start 已在运行时直接返回
        gateway_start = _gateway_start_command(base_dir)
        if gateway_start:
            lines.append(f'{gateway_start} >nul 2>&1 || echo 兼容网关启动失败，请在管理器里查看网关日志')
        lines.append(cmd_line)
        # newline="" 原样写入：否则 Windows 文本模式会把 \n 再转一次，变成 \r\r\n
        with open(path, "w", encoding=LAUNCHER_ENCODING, errors="replace", newline="") as f:
            f.write("\r\n".join(lines) + "\r\n")
        return path

    import shlex
    lines = ["#!/bin/sh"]
    lines += [f"unset {k}" if v == "" else f"export {k}={shlex.quote(v)}" for k, v in env.items()]
    lines.append(f"cd {shlex.quote(str(cwd))}")
    if (base_dir / "compat.py").exists():
        lines.append(f"{shlex.quote(sys.executable)} {shlex.quote(str(base_dir / 'compat.py'))} start >/dev/null 2>&1"
                     " || echo 'compat gateway failed to start; check .compat-server.log'")
    lines.append("exec " + " ".join([command] + [shlex.quote(str(a)) for a in args]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def open_terminal(launcher: Path, shell: str = ""):
    """在新终端窗口里运行启动器。"""
    if IS_WIN:
        is_ps = launcher.suffix.lower() == ".ps1" or shell in ("pwsh", "powershell")
        new_console = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        if is_ps:
            target = shell if shell in ("pwsh", "powershell") else preferred_shell()
            exe = shell_executable(target) or shell_executable("powershell") or Path("powershell.exe")
            subprocess.Popen(
                [str(exe), "-NoLogo", "-NoExit", "-ExecutionPolicy", "Bypass", "-File", str(launcher)],
                creationflags=new_console,
            )
        else:
            subprocess.Popen(["cmd.exe", "/k", str(launcher)], creationflags=new_console)
        return
    if platform.system() == "Darwin":
        subprocess.Popen(["open", "-a", "Terminal", str(launcher)])
        return
    for term in ("x-terminal-emulator", "gnome-terminal", "konsole", "xterm"):
        if shutil.which(term):
            subprocess.Popen([term, "-e", str(launcher)])
            return
    raise RuntimeError(f"未找到图形终端，请手动运行: {launcher}")


def agent_window_pids(base_dir: Path) -> list:
    """本工具打开的 agent 窗口（cmd.exe / pwsh.exe / powershell.exe 运行 agents\\launch-*）的 PID。

    按命令行识别而不是窗口标题：Qwen Code 等启动后会改写窗口标题（实测变成 "npm view ..."）。
    """
    if not IS_WIN:
        return []
    marker = str(base_dir / "agents" / "launch-").lower()
    ps_exe = shell_executable("pwsh") or shell_executable("powershell") or Path("powershell")
    script = (
        "Get-CimInstance Win32_Process "
        "-Filter \"Name='cmd.exe' OR Name='pwsh.exe' OR Name='powershell.exe'\" | "
        "ForEach-Object { '{0}|{1}' -f $_.ProcessId, $_.CommandLine }"
    )
    try:
        out = subprocess.run(
            [str(ps_exe), "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except Exception:
        return []
    self_pid = os.getpid()
    pids = []
    for line in out.splitlines():
        pid, _, cmdline = line.partition("|")
        if pid.strip().isdigit() and int(pid) != self_pid and marker in cmdline.lower():
            pids.append(int(pid))
    return pids


def close_agent_windows(base_dir: Path) -> int:
    """关闭本工具打开的 agent 窗口，连同窗口里的 agent 进程树。返回关闭的窗口数。"""
    pids = agent_window_pids(base_dir)
    for pid in pids:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return len(pids)


# ── 历史聊天记录发现 ──────────────────────────────────────────────────────────

def _clean_path(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    if text.startswith("\\\\?\\"):
        return text[4:]
    return text


def _clean_title(text: str, max_len: int = 120) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 1].rstrip() + "…"


def _format_ts(ts: float) -> str:
    if not ts or ts <= 0:
        return ""
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except (OSError, OverflowError, ValueError):
        return ""


def _parse_ts(value) -> float:
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        num = float(value)
        return num / 1000.0 if num > 1e12 else num
    text = str(value).strip()
    if not text:
        return 0.0
    if text.isdigit():
        num = float(text)
        return num / 1000.0 if num > 1e12 else num
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return 0.0


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(parts)
    if isinstance(content, dict):
        if isinstance(content.get("parts"), list):
            return _extract_text(content["parts"])
        if isinstance(content.get("content"), (str, list)):
            return _extract_text(content["content"])
        if isinstance(content.get("text"), str):
            return content["text"]
    return ""


def _make_session(
    agent: str,
    session_id: str,
    title: str,
    cwd: str,
    updated_at: float,
    *,
    tokens: int = 0,
    session_file: str = "",
) -> dict:
    clean_cwd = _clean_path(cwd)
    cwd_exists = bool(clean_cwd and Path(clean_cwd).is_dir())
    return {
        "id": str(session_id),
        "agent": agent,
        "title": _clean_title(title) or "(无标题对话)",
        "cwd": clean_cwd,
        "cwd_exists": cwd_exists,
        "updated_at": float(updated_at or 0.0),
        "updated_text": _format_ts(float(updated_at or 0.0)),
        "tokens": int(tokens or 0),
        "session_file": session_file,
        "resumable": True,
    }


def _list_codex_sessions(home: Path, limit: int) -> list:
    def _state_num(p: Path) -> int:
        m = re.search(r"(\d+)", p.stem)
        return int(m.group(1)) if m else -1

    dbs = sorted(home.glob("state_*.sqlite"), key=_state_num, reverse=True)
    if (home / "state.sqlite").is_file():
        dbs.append(home / "state.sqlite")
    results = []
    seen = set()
    for db in dbs:
        try:
            con = sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True, timeout=1.0)
        except Exception:
            continue
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(threads)")}
            if not {"id", "cwd", "updated_at"}.issubset(cols):
                continue
            name_expr = "name" if "name" in cols else "''"
            title_expr = "title" if "title" in cols else "''"
            first_expr = "first_user_message" if "first_user_message" in cols else "''"
            tok_expr = "tokens_used" if "tokens_used" in cols else "0"
            arch_clause = "WHERE COALESCE(archived, 0) = 0" if "archived" in cols else ""
            sql = (
                f"SELECT id, cwd, {name_expr}, {title_expr}, {first_expr}, updated_at, {tok_expr} "
                f"FROM threads {arch_clause} ORDER BY updated_at DESC LIMIT ?"
            )
            for sid, cwd, name, title, first_msg, updated_at, tokens in con.execute(sql, (limit,)):
                if not sid or sid in seen:
                    continue
                seen.add(sid)
                label = name or title or first_msg or sid[:8]
                results.append(
                    _make_session("codex", sid, label, cwd or "", _parse_ts(updated_at), tokens=tokens or 0)
                )
        except Exception:
            pass
        finally:
            con.close()
        if results:
            break
    if results:
        return results

    idx = home / "session_index.jsonl"
    if idx.is_file():
        try:
            for line in idx.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                sid = d.get("id") or d.get("sessionId") or ""
                if sid and sid not in seen:
                    seen.add(sid)
                    results.append(_make_session(
                        "codex", sid, d.get("thread_name") or d.get("title") or sid[:8],
                        d.get("cwd") or "", _parse_ts(d.get("updated_at")),
                    ))
        except Exception:
            pass
    return results


def _list_claude_sessions(home: Path, limit: int) -> list:
    by_id = {}
    hist = home / "history.jsonl"
    if hist.is_file():
        try:
            for line in hist.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                sid = (d.get("sessionId") or "").strip()
                if not sid:
                    continue
                ts = _parse_ts(d.get("timestamp"))
                title = str(d.get("display") or "").strip()
                cwd = str(d.get("project") or "").strip()
                cur = by_id.get(sid)
                if cur is None:
                    by_id[sid] = {"title": title, "cwd": cwd, "updated_at": ts}
                else:
                    if not cur["title"] and title:
                        cur["title"] = title
                    if ts > cur["updated_at"]:
                        cur["updated_at"] = ts
                    if not cur["cwd"] and cwd:
                        cur["cwd"] = cwd
        except Exception:
            pass

    proj_root = home / "projects"
    if proj_root.is_dir():
        files = sorted(proj_root.glob("*/*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:100]
        for f in files:
            sid = f.stem
            if sid in by_id:
                continue
            try:
                mtime = f.stat().st_mtime
                title, cwd = "", ""
                for line in f.read_text(encoding="utf-8", errors="replace").splitlines()[:40]:
                    if not line.strip():
                        continue
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if not cwd and d.get("cwd"):
                        cwd = str(d["cwd"])
                    if not title and d.get("type") == "user":
                        title = _extract_text(d.get("message") or d.get("content"))
                    if title and cwd:
                        break
                by_id[sid] = {"title": title or sid[:8], "cwd": cwd, "updated_at": mtime}
            except Exception:
                continue

    return [
        _make_session("claude", sid, info["title"], info["cwd"], info["updated_at"])
        for sid, info in by_id.items()
    ]


def _list_qwen_sessions(home: Path, limit: int) -> list:
    proj_root = home / "projects"
    if not proj_root.is_dir():
        return []
    files = sorted(proj_root.glob("*/chats/*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:100]
    results = []
    for f in files:
        try:
            st = f.stat()
            if st.st_size == 0:
                continue
            sid = f.stem
            cwd = ""
            title = ""
            latest_ts = st.st_mtime
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("sessionId"):
                    sid = str(d["sessionId"])
                if not cwd and d.get("cwd"):
                    cwd = str(d["cwd"])
                ts = _parse_ts(d.get("timestamp"))
                if ts > latest_ts:
                    latest_ts = ts
                if not title and d.get("type") == "user":
                    text = _extract_text(d.get("message") or d.get("content"))
                    if text.strip():
                        title = text
            results.append(_make_session("qwen", sid, title or sid[:8], cwd, latest_ts))
        except Exception:
            continue
    return results


def _list_gemini_sessions(home: Path, limit: int) -> list:
    tmp_root = home / ".gemini" / "tmp"
    if not tmp_root.is_dir():
        return []
    files = sorted(tmp_root.glob("*/chats/session-*.json*"), key=lambda p: p.stat().st_mtime, reverse=True)[:100]
    results = []
    for f in files:
        try:
            st = f.stat()
            if st.st_size == 0:
                continue
            proj_file = f.parent.parent / ".project_root"
            cwd = proj_file.read_text(encoding="utf-8", errors="replace").strip() if proj_file.is_file() else ""
            sid = ""
            updated_at = st.st_mtime
            title = ""
            raw = f.read_text(encoding="utf-8", errors="replace")
            if f.suffix == ".json":
                doc = json.loads(raw)
                sid = str(doc.get("sessionId") or f.stem)
                updated_at = _parse_ts(doc.get("lastUpdated") or doc.get("startTime")) or updated_at
                for msg in doc.get("messages") or []:
                    if isinstance(msg, dict) and msg.get("type") == "user":
                        text = _extract_text(msg.get("content")).strip()
                        if text and not text.startswith("<session_context>"):
                            title = text
                            break
            else:
                for line in raw.splitlines():
                    if not line.strip():
                        continue
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if not sid and d.get("sessionId"):
                        sid = str(d["sessionId"])
                    for ts_key in ("lastUpdated", "startTime", "timestamp"):
                        ts = _parse_ts(d.get(ts_key))
                        if ts > updated_at:
                            updated_at = ts
                    if "$set" in d and isinstance(d["$set"], dict):
                        s = d["$set"]
                        ts = _parse_ts(s.get("lastUpdated"))
                        if ts > updated_at:
                            updated_at = ts
                        if not title and isinstance(s.get("messages"), list):
                            for msg in s["messages"]:
                                if isinstance(msg, dict) and msg.get("type") == "user":
                                    text = _extract_text(msg.get("content")).strip()
                                    if text and not text.startswith("<session_context>"):
                                        title = text
                                        break
                    elif not title and d.get("type") == "user":
                        text = _extract_text(d.get("content")).strip()
                        if text and not text.startswith("<session_context>"):
                            title = text
            if sid:
                results.append(
                    _make_session("gemini", sid, title or sid[:8], cwd, updated_at, session_file=str(f))
                )
        except Exception:
            continue
    return results


def _list_opencode_sessions(home: Path, limit: int) -> list:
    db = home / "xdg" / "data" / "opencode" / "opencode.db"
    if not db.is_file():
        return []
    results = []
    try:
        con = sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True, timeout=1.0)
    except Exception:
        return []
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(session)")}
        if not {"id", "directory", "title", "time_updated"}.issubset(cols):
            return []
        where = []
        if "time_archived" in cols:
            where.append("time_archived IS NULL")
        if "parent_id" in cols:
            where.append("parent_id IS NULL")
        where_sql = ("WHERE " + " AND ".join(where)) if where else ""
        tok_expr = (
            "COALESCE(tokens_input, 0) + COALESCE(tokens_output, 0)"
            if {"tokens_input", "tokens_output"}.issubset(cols)
            else "0"
        )
        sql = f"SELECT id, directory, title, time_updated, {tok_expr} FROM session {where_sql} ORDER BY time_updated DESC LIMIT ?"
        for sid, cwd, title, updated_at, tokens in con.execute(sql, (limit,)):
            if sid:
                results.append(_make_session(
                    "opencode", sid, title or sid[:8], cwd or "", _parse_ts(updated_at), tokens=tokens or 0,
                ))
    except Exception:
        pass
    finally:
        con.close()
    return results


def _list_aider_sessions(cwd=None) -> list:
    candidates = []
    if cwd:
        candidates.append(Path(cwd))
    candidates.append(default_workspace())
    seen_dirs = set()
    results = []
    for folder in candidates:
        try:
            resolved = folder.resolve()
        except Exception:
            continue
        key = str(resolved).lower() if IS_WIN else str(resolved)
        if key in seen_dirs or not resolved.is_dir():
            continue
        seen_dirs.add(key)
        hist = resolved / ".aider.chat.history.md"
        if not hist.is_file():
            continue
        try:
            st = hist.stat()
            if st.st_size <= 0:
                continue
            lines = hist.read_text(encoding="utf-8", errors="replace").splitlines()
            prompts = [ln[5:].strip() for ln in lines if ln.startswith("#### ") and ln[5:].strip()]
            title = prompts[-1] if prompts else "Aider 历史对话"
            results.append(_make_session(
                "aider", f"aider:{resolved.name}", title, str(resolved), st.st_mtime, session_file=str(hist),
            ))
        except Exception:
            continue
    return results


def list_sessions(base_dir: Path, agent: str, cwd=None, limit: int = 30) -> list:
    """扫描隔离目录内的 agent 历史聊天记录，按最近更新时间倒序返回。"""
    if agent not in AGENTS:
        raise ValueError(f"未知 agent: {agent}")
    cap = max(1, min(int(limit or 30), 200))
    home = agent_home(base_dir, agent)
    if agent == "codex":
        items = _list_codex_sessions(home, cap)
    elif agent == "claude":
        items = _list_claude_sessions(home, cap)
    elif agent == "qwen":
        items = _list_qwen_sessions(home, cap)
    elif agent == "gemini":
        items = _list_gemini_sessions(home, cap)
    elif agent == "opencode":
        items = _list_opencode_sessions(home, cap)
    elif agent == "aider":
        items = _list_aider_sessions(cwd)
    else:
        items = []

    dedup = {}
    for item in items:
        key = (item["id"], item["session_file"])
        prev = dedup.get(key)
        if prev is None or item["updated_at"] > prev["updated_at"]:
            dedup[key] = item
    ordered = sorted(dedup.values(), key=lambda x: x["updated_at"], reverse=True)
    return ordered[:cap]
