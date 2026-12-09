import http.server
import json
import sqlite3
import subprocess
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import agents
import manager

GATEWAY = "http://127.0.0.1:11434"


class AgentIsolationTests(unittest.TestCase):
    def test_every_agent_gets_its_own_home_and_never_the_official_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for agent in agents.AGENTS:
                home = agents.agent_home(base, agent)
                env = agents.build_env(agent, home, GATEWAY, "local", "k", 47104)
                agents.prepare_home(agent, home, GATEWAY, "local", 47104)
                # 所有写入都落在我们自己的 agents/<id>/ 下
                written = [p for p in base.rglob("*") if p.is_file()]
                self.assertTrue(all(str(p).startswith(str(base / "agents")) for p in written), agent)
                # 环境变量里提到的路径也都指向我们的目录
                for value in env.values():
                    if value.startswith(str(base)) or ":\\" in value or value.startswith("/"):
                        self.assertTrue(value.startswith(str(base)), (agent, value))

    def test_claude_clears_inherited_official_key_and_knows_the_real_window(self):
        env = agents.build_env("claude", Path("h"), GATEWAY, "local", "k", 47104)
        self.assertEqual(env["ANTHROPIC_API_KEY"], "")
        self.assertEqual(env["ANTHROPIC_BASE_URL"], GATEWAY)
        self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "47104")
        self.assertEqual(env["CLAUDE_CONFIG_DIR"], "h")

    def test_codex_uses_responses_protocol_and_local_window(self):
        # Codex 0.15x 已移除 wire_api = "chat"
        config = agents.codex_config(GATEWAY, "local", 47104)
        self.assertIn('wire_api = "responses"', config)
        self.assertIn("model_context_window = 47104", config)
        self.assertIn(f'base_url = "{GATEWAY}/v1"', config)

    def test_qwen_and_gemini_skip_the_login_dialog(self):
        with tempfile.TemporaryDirectory() as tmp:
            qwen, gemini = Path(tmp) / "qwen", Path(tmp) / "gemini"
            agents.prepare_home("qwen", qwen, GATEWAY, "local", 47104)
            agents.prepare_home("gemini", gemini, GATEWAY, "local", 47104)
            q = json.loads((qwen / "settings.json").read_text(encoding="utf-8"))
            g = json.loads((gemini / ".gemini" / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(q["security"]["auth"]["selectedType"], "openai")
        self.assertEqual(q["modelProviders"]["openai"][0]["generationConfig"]["contextWindowSize"], 47104)
        self.assertEqual(g["security"]["auth"]["selectedType"], "gemini-api-key")

    def test_launcher_sets_variables_only_inside_the_window(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agents, "IS_WIN", True):
            base = Path(tmp)
            env = agents.build_env("claude", base / "agents" / "claude", GATEWAY, "local", "k", 47104)
            text = agents.write_launcher(base, "claude", env, base).read_text(encoding=agents.LAUNCHER_ENCODING)
        self.assertIn('set "ANTHROPIC_API_KEY="', text)
        # 继承来的 PWD 会让 OpenCode 写错目录
        self.assertIn(f'set "PWD={base}"', text)
        self.assertIn('set "ANTHROPIC_BASE_URL=http://127.0.0.1:11434"', text)
        # 不切 UTF-8 代码页：旧版控制台下 Qwen Code 会报 "write UNKNOWN" 闪退
        self.assertNotIn("chcp 65001", text)
        # 窗口标题带前缀，「关闭 agent」靠它识别本工具打开的窗口
        self.assertIn("title " + agents.WINDOW_TITLE_PREFIX, text)
        # 不用 setx，不写注册表：只影响这个 cmd 进程
        self.assertNotIn("setx", text.lower())
        self.assertNotIn("reg add", text.lower())

    def test_launcher_starts_the_gateway_before_the_agent(self):
        # 重启电脑后直接双击启动器，网关不在运行，Codex 只会一直 "Reconnecting..."
        for is_win in (True, False):
            with self.subTest(is_win=is_win), tempfile.TemporaryDirectory() as tmp,                     mock.patch.object(agents, "IS_WIN", is_win):
                base = Path(tmp)
                (base / "compat.py").write_text("", encoding="utf-8")
                env = agents.build_env("codex", base / "agents" / "codex", GATEWAY, "local", "k", 47104)
                lines = agents.write_launcher(base, "codex", env, base, ["-m", "local"]).read_text(
                    encoding=agents.LAUNCHER_ENCODING if is_win else "utf-8").splitlines()
            start = next(i for i, line in enumerate(lines) if "compat.py" in line and " start " in line + " ")
            agent = next(i for i, line in enumerate(lines) if "codex -m local" in line)
            self.assertLess(start, agent)

    def test_default_workspace_is_not_the_home_folder(self):
        # 默认用整个用户目录时，OpenCode 一直卡在给整个目录做快照
        self.assertNotEqual(agents.default_workspace().resolve(), Path.home().resolve())
        self.assertTrue(agents.workspace_warning(Path.home()))
        self.assertTrue(agents.workspace_warning(Path(Path.home().anchor)))
        self.assertEqual(agents.workspace_warning(agents.default_workspace()), "")

    def test_remembered_legacy_workspace_falls_back_to_the_new_default(self):
        # 网页把旧默认目录记在浏览器里；目录搬走后点 agent 不能报"工作目录不存在"
        with tempfile.TemporaryDirectory() as tmp:
            new = Path(tmp) / "workspace"
            with mock.patch.object(agents, "default_workspace", return_value=new),                     mock.patch.object(agents, "legacy_workspace", return_value=Path(tmp) / "gone"):
                self.assertEqual(agents.validate_cwd(str(Path(tmp) / "gone")), new.resolve())
                self.assertTrue(new.is_dir())
                with self.assertRaises(ValueError):
                    agents.validate_cwd(str(Path(tmp) / "typo"))

    def test_default_workspace_is_inside_the_project_and_isolated_from_its_repo(self):
        workspace = agents.default_workspace()
        self.assertEqual(workspace.parent, agents.PROJECT_DIR)
        # agent 在 workspace 里执行 git 时不能找到 llama-deploy 自己的仓库
        self.assertEqual(agents.git_isolation_env(workspace / "demo"),
                         {"GIT_CEILING_DIRECTORIES": str(agents.PROJECT_DIR)})
        self.assertEqual(agents.git_isolation_env(Path.home()), {})
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agents, "IS_WIN", True):
            text = agents.write_launcher(Path(tmp), "codex", {}, workspace).read_text(
                encoding=agents.LAUNCHER_ENCODING)
        self.assertIn(f'set "GIT_CEILING_DIRECTORIES={agents.PROJECT_DIR}"', text)

    def test_vision_is_declared_to_tools_that_would_otherwise_assume_text_only(self):
        # Qwen Code / OpenCode 对未知模型名按纯文本处理，不声明就不发图（实测回答"不支持图片"）
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for vision in (True, False):
                agents.prepare_home("qwen", base / "qwen", GATEWAY, "local", 88064, vision=vision)
                agents.prepare_home("opencode", base / "oc", GATEWAY, "local", 88064, vision=vision)
                q = json.loads((base / "qwen" / "settings.json").read_text(encoding="utf-8"))
                o = json.loads((base / "oc" / "opencode.json").read_text(encoding="utf-8"))
                gen = q["modelProviders"]["openai"][0]["generationConfig"]
                model = o["provider"]["llama-deploy"]["models"]["local"]
                self.assertIs(gen["modalities"]["image"], vision)
                self.assertIs(model["attachment"], vision)
                self.assertEqual("image" in model["modalities"]["input"], vision)

    def test_codex_gets_a_windows_sandbox_so_it_can_write(self):
        # 不配时 workspace-write 被降为只读："read-only under a managed profile"
        with mock.patch.object(agents, "IS_WIN", True):
            self.assertIn('[windows]\nsandbox = "unelevated"', agents.codex_config(GATEWAY, "local", 88064))

    def test_codex_skips_the_daemon_that_refuses_elevated_windows(self):
        with mock.patch.object(agents, "IS_WIN", True):
            self.assertIn("--no-daemon", agents.command_args("codex", Path("h"), "local"))

    def test_codex_model_is_pinned_on_the_command_line(self):
        # 交互界面不认 config.toml 的 model，会换成 GPT 专用模型，本地模型每轮只写一段文字就停
        args = agents.command_args("codex", Path("h"), "local")
        self.assertEqual(args[args.index("-m") + 1], "local")

    def test_aider_confirms_edits_but_never_runs_commands_by_itself(self):
        args = agents.command_args("aider", Path("h"), "local")
        self.assertIn("--yes-always", args)
        self.assertIn("--no-suggest-shell-commands", args)

    def test_opencode_snapshots_are_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "opencode"
            agents.prepare_home("opencode", home, GATEWAY, "local", 88064)
            config = json.loads((home / "opencode.json").read_text(encoding="utf-8"))
        self.assertIs(config["snapshot"], False)

    def test_unsafe_working_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "a%PATH%b"
            bad.mkdir()
            with self.assertRaises(ValueError):
                agents.validate_cwd(str(bad))
            with self.assertRaises(ValueError):
                agents.validate_cwd(str(Path(tmp) / "missing"))
            self.assertEqual(agents.validate_cwd(tmp), Path(tmp).resolve())


class PowerShellLauncherTests(unittest.TestCase):
    def test_ps1_launcher_isolation_quoting_dedup_and_ast_syntax(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agents, "IS_WIN", True):
            base = Path(tmp)
            (base / "compat.py").write_text("", encoding="utf-8")
            work = base / "proj's dir"
            work.mkdir()
            env = agents.build_env("claude", base / "agents" / "claude", GATEWAY, "local", "k'ey", 65536)
            with mock.patch.object(agents, "PROJECT_DIR", base):
                launcher = agents.write_launcher(
                    base,
                    "claude",
                    env,
                    work,
                    args=["--resume", "abc-123"],
                    extra_path=[base / "bin1", base / "bin2"],
                    shell="pwsh",
                    upstream_url="http://127.0.0.1:8080",
                )
            self.assertEqual(launcher.name, "launch-claude.ps1")
            raw_bytes = launcher.read_bytes()
            self.assertTrue(raw_bytes.startswith(b"\xef\xbb\xbf"))
            text = raw_bytes.decode("utf-8-sig")
            self.assertIn("$Host.UI.RawUI.WindowTitle = 'llama-deploy agent - Claude Code'", text)
            self.assertIn("Remove-Item -Path 'Env:ANTHROPIC_API_KEY' -ErrorAction SilentlyContinue", text)
            self.assertIn("$env:ANTHROPIC_AUTH_TOKEN = 'k''ey'", text)
            self.assertIn(f"$env:GIT_CEILING_DIRECTORIES = '{base}'", text)
            self.assertIn(f"$env:PWD = {agents._ps_quote(str(work))}", text)
            self.assertIn("-notcontains $__llamaAddPath", text)
            self.assertIn("compat.py", text)
            self.assertIn("http://127.0.0.1:8080/props", text)
            self.assertLess(text.index("compat.py"), text.index("& 'claude' '--resume' 'abc-123'"))
            self.assertNotIn("chcp 65001", text)
            self.assertNotIn("setx", text.lower())
            self.assertNotIn("reg add", text.lower())
            self.assertNotIn("setenvironmentvariable", text.lower())

            pwsh = agents.shell_executable("pwsh")
            if pwsh:
                ps_check = (
                    "$e = $null; "
                    f"[void][System.Management.Automation.Language.Parser]::ParseFile('{launcher}', [ref]$null, [ref]$e); "
                    "if ($e.Count -gt 0) { $e | ForEach-Object { $_.Message }; exit 1 }"
                )
                r = subprocess.run([str(pwsh), "-NoProfile", "-Command", ps_check], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_resume_launcher_uses_separate_filename(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agents, "IS_WIN", True):
            base = Path(tmp)
            fresh = agents.write_launcher(base, "codex", {}, base, ["-m", "local"], shell="pwsh")
            resumed = agents.write_launcher(
                base,
                "codex",
                {},
                base,
                ["resume", "-m", "local", "sess-1"],
                shell="pwsh",
                filename=agents.launcher_filename("codex", "pwsh", resume=True),
            )
            self.assertEqual(fresh.name, "launch-codex.ps1")
            self.assertEqual(resumed.name, "launch-codex-resume.ps1")
            self.assertTrue(fresh.is_file() and resumed.is_file())
            self.assertIn("恢复历史对话", resumed.read_text(encoding="utf-8-sig"))
            self.assertNotIn("恢复历史对话", fresh.read_text(encoding="utf-8-sig"))


class ResumeArgsTests(unittest.TestCase):
    def test_resume_args_for_all_agents(self):
        home = Path("h")
        with mock.patch.object(agents, "IS_WIN", True):
            self.assertEqual(agents.resume_args("codex", home, "loc", "s1"), ["resume", "-m", "loc", "--no-daemon", "s1"])
            self.assertEqual(agents.resume_args("codex", home, "loc", resume_last=True),
                             ["resume", "-m", "loc", "--no-daemon", "--last"])
            self.assertEqual(agents.resume_args("claude", home, "loc", "s1"), ["--resume", "s1"])
            self.assertEqual(agents.resume_args("claude", home, "loc", resume_last=True), ["--continue"])
            self.assertEqual(agents.resume_args("qwen", home, "loc", "s1"), ["--resume", "s1"])
            self.assertEqual(agents.resume_args("qwen", home, "loc", resume_last=True), ["--continue"])
            self.assertEqual(agents.resume_args("opencode", home, "loc", "s1"), ["--session", "s1"])
            self.assertEqual(agents.resume_args("opencode", home, "loc", resume_last=True), ["--continue"])
            self.assertEqual(agents.resume_args("gemini", home, "loc", "s1", session_file="f.jsonl"),
                             ["--session-file", "f.jsonl"])
            self.assertEqual(agents.resume_args("gemini", home, "loc", "s1"), ["--resume", "s1"])
            self.assertEqual(agents.resume_args("gemini", home, "loc", resume_last=True), ["--resume", "latest"])
            aider_res = agents.resume_args("aider", home, "loc", "a", session_file="hist.md")
            self.assertIn("--restore-chat-history", aider_res)
            self.assertIn("--chat-history-file", aider_res)
            self.assertEqual(aider_res[aider_res.index("--chat-history-file") + 1], "hist.md")


class SessionDiscoveryTests(unittest.TestCase):
    def test_list_sessions_parses_all_six_agents_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work = base / "proj"
            work.mkdir()

            # 1. Codex SQLite (active + archived + verbatim prefix)
            codex_home = agents.agent_home(base, "codex")
            codex_home.mkdir(parents=True)
            con = sqlite3.connect(codex_home / "state_5.sqlite")
            con.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, cwd TEXT, name TEXT, title TEXT, first_user_message TEXT, updated_at INTEGER, archived INTEGER, tokens_used INTEGER)")
            con.execute("INSERT INTO threads VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        ("c1", "\\\\?\\" + str(work), "", "Codex 标题", "first msg", 1796817866, 0, 12000))
            con.execute("INSERT INTO threads VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        ("c2", str(work), "", "Archived", "old", 1796817999, 1, 100))
            con.commit()
            con.close()
            codex_sessions = agents.list_sessions(base, "codex")
            self.assertEqual(len(codex_sessions), 1)
            self.assertEqual(codex_sessions[0]["id"], "c1")
            self.assertEqual(codex_sessions[0]["cwd"], str(work))
            self.assertEqual(codex_sessions[0]["title"], "Codex 标题")
            self.assertTrue(codex_sessions[0]["cwd_exists"])

            # 2. Claude history.jsonl
            claude_home = agents.agent_home(base, "claude")
            claude_home.mkdir(parents=True)
            (claude_home / "history.jsonl").write_text(
                json.dumps({"display": "第一轮提问", "timestamp": 1790333647000, "project": str(work), "sessionId": "cl-1"}) + "\n"
                + json.dumps({"display": "追问", "timestamp": 1790333999000, "project": str(work), "sessionId": "cl-1"}) + "\n",
                encoding="utf-8",
            )
            claude_sessions = agents.list_sessions(base, "claude")
            self.assertEqual(len(claude_sessions), 1)
            self.assertEqual(claude_sessions[0]["id"], "cl-1")
            self.assertEqual(claude_sessions[0]["title"], "第一轮提问")

            # 3. Qwen chats/*.jsonl
            q_chats = agents.agent_home(base, "qwen") / "projects" / "proj" / "chats"
            q_chats.mkdir(parents=True)
            (q_chats / "q1.jsonl").write_text(
                json.dumps({
                    "sessionId": "q1", "cwd": str(work), "timestamp": "2026-10-24T03:08:00Z",
                    "type": "user", "message": {"role": "user", "parts": [{"text": "Qwen 任务"}]},
                }) + "\n",
                encoding="utf-8",
            )
            qwen_sessions = agents.list_sessions(base, "qwen")
            self.assertEqual(len(qwen_sessions), 1)
            self.assertEqual(qwen_sessions[0]["title"], "Qwen 任务")

            # 4. Gemini session-*.jsonl + .project_root + skip <session_context>
            g_proj = agents.agent_home(base, "gemini") / ".gemini" / "tmp" / "proj"
            (g_proj / "chats").mkdir(parents=True)
            (g_proj / ".project_root").write_text(str(work), encoding="utf-8")
            g_file = g_proj / "chats" / "session-2026-10-26T10-58-0be511cb.jsonl"
            g_file.write_text(
                "\n".join([
                    json.dumps({"sessionId": "g-1", "startTime": "2026-10-26T10:58:00Z", "lastUpdated": "2026-10-26T11:00:00Z"}),
                    json.dumps({"$set": {"messages": [{"type": "user", "content": [{"text": "<session_context>\nboilerplate"}]}]}}),
                    json.dumps({"type": "user", "timestamp": "2026-10-26T11:01:00Z", "content": [{"text": "Gemini 真实问题"}]}),
                ]) + "\n",
                encoding="utf-8",
            )
            gemini_sessions = agents.list_sessions(base, "gemini")
            self.assertEqual(len(gemini_sessions), 1)
            self.assertEqual(gemini_sessions[0]["title"], "Gemini 真实问题")
            self.assertEqual(gemini_sessions[0]["cwd"], str(work))
            self.assertEqual(gemini_sessions[0]["session_file"], str(g_file))

            # 5. OpenCode opencode.db (excludes parent_id and time_archived)
            oc_db = agents.agent_home(base, "opencode") / "xdg" / "data" / "opencode" / "opencode.db"
            oc_db.parent.mkdir(parents=True)
            con = sqlite3.connect(oc_db)
            con.execute("CREATE TABLE session (id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, title TEXT, time_updated INTEGER, time_archived INTEGER, tokens_input INTEGER, tokens_output INTEGER)")
            con.execute("INSERT INTO session VALUES ('oc-1', NULL, ?, 'OpenCode 主会话', 1796000000000, NULL, 500, 300)", (str(work),))
            con.execute("INSERT INTO session VALUES ('oc-sub', 'oc-1', ?, '子任务', 1796000009000, NULL, 10, 10)", (str(work),))
            con.execute("INSERT INTO session VALUES ('oc-arch', NULL, ?, '已归档', 1796000010000, 1796000011000, 10, 10)", (str(work),))
            con.commit()
            con.close()
            oc_sessions = agents.list_sessions(base, "opencode")
            self.assertEqual([s["id"] for s in oc_sessions], ["oc-1"])
            self.assertEqual(oc_sessions[0]["tokens"], 800)

            # 6. Aider .aider.chat.history.md
            (work / ".aider.chat.history.md").write_text("# aider chat started\n#### 修复登录 bug\n已修复。\n", encoding="utf-8")
            aider_sessions = agents.list_sessions(base, "aider", cwd=work)
            self.assertEqual(len(aider_sessions), 1)
            self.assertEqual(aider_sessions[0]["title"], "修复登录 bug")


class AgentWindowTrackingTests(unittest.TestCase):
    def test_tracks_cmd_pwsh_and_powershell_launcher_windows(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agents, "IS_WIN", True):
            base = Path(tmp)
            marker_cmd = base / "agents" / "launch-codex.cmd"
            marker_ps1 = base / "agents" / "launch-claude-resume.ps1"
            fake_out = "\n".join([
                f"1001|cmd.exe /k \"{marker_cmd}\"",
                f"1002|\"C:\\Program Files\\PowerShell\\7\\pwsh.exe\" -NoExit -File \"{marker_ps1}\"",
                f"1003|powershell.exe -File \"{base / 'agents' / 'launch-qwen.ps1'}\"",
                "1004|pwsh.exe -Command Get-Date",
            ])
            fake_res = mock.Mock(stdout=fake_out)
            with mock.patch("subprocess.run", return_value=fake_res):
                self.assertEqual(agents.agent_window_pids(base), [1001, 1002, 1003])


class ManagerAgentApiTests(unittest.TestCase):
    @staticmethod
    def _json(url, data=None):
        body = None if data is None else json.dumps(data).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json", "X-Manager-Token": manager.SESSION_TOKEN,
        })
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.load(resp)

    def test_agents_list_sessions_and_close_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work = base / "ws"
            work.mkdir()
            codex_home = agents.agent_home(base, "codex")
            codex_home.mkdir(parents=True)
            con = sqlite3.connect(codex_home / "state_5.sqlite")
            con.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, cwd TEXT, name TEXT, title TEXT, first_user_message TEXT, updated_at INTEGER, archived INTEGER, tokens_used INTEGER)")
            con.execute("INSERT INTO threads VALUES ('sid-99', ?, '', 'API 测试会话', 'hi', 1796817866, 0, 500)", (str(work),))
            con.commit()
            con.close()

            with mock.patch.object(manager, "BASE_DIR", base), \
                 mock.patch.object(agents, "agent_window_pids", return_value=[111, 222]), \
                 mock.patch.object(agents, "close_agent_windows", return_value=2), \
                 mock.patch.object(manager.deploy_mgr, "stop_server", return_value={"status": "ok", "message": "已停止"}) as stop_srv, \
                 mock.patch.object(manager.deploy_mgr, "launch_agent", return_value={"status": "ok", "message": "ok"}) as launch_mock, \
                 http.server.ThreadingHTTPServer(("127.0.0.1", 0), manager.APIHandler) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                url = f"http://127.0.0.1:{server.server_port}"
                try:
                    info = self._json(url + "/api/agents")
                    self.assertIn("shells", info)
                    self.assertIn("default_shell", info)
                    self.assertEqual(info["running_windows"], 2)
                    codex_item = next(a for a in info["agents"] if a["id"] == "codex")
                    self.assertEqual(codex_item["session_count"], 1)
                    self.assertEqual(codex_item["latest_session"]["title"], "API 测试会话")

                    sess = self._json(url + "/api/agents/sessions?agent=codex")
                    self.assertEqual(sess["status"], "ok")
                    self.assertEqual(sess["sessions"][0]["id"], "sid-99")

                    self._json(url + "/api/agents/launch", {
                        "agent": "codex", "cwd": str(work), "vision": True,
                        "shell": "pwsh", "session_id": "sid-99", "resume_last": False,
                    })
                    self.assertEqual(launch_mock.call_args.args[:7], ("codex", str(work), True, "pwsh", "sid-99", "", False))

                    keep_srv = self._json(url + "/api/agents/close", {"stop_server": False})
                    self.assertIn("模型服务保持运行", keep_srv["message"])
                    stop_srv.assert_not_called()

                    stop_all = self._json(url + "/api/agents/close", {"stop_server": True})
                    self.assertIn("已停止", stop_all["message"])
                    stop_srv.assert_called_once()
                finally:
                    server.shutdown()
                    thread.join(timeout=2)

    def test_launch_worker_tolerates_transient_strata_handoff_before_props_ready(self):
        import io
        mgr = manager.DeployManager()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work = base / "ws"
            work.mkdir()
            (base / "compat.py").write_text("", encoding="utf-8")
            fake_props = mock.MagicMock()
            fake_props.__enter__.return_value = io.BytesIO(b'{"n_ctx": 262144}')
            fake_props.__exit__.return_value = False
            statuses = iter([
                {"server_running": False},
                {"server_running": False},
                {"server_running": True},
            ])
            with mock.patch.object(manager, "BASE_DIR", base), \
                 mock.patch.object(manager, "CONFIG_FILE", base / "missing.jsonc"), \
                 mock.patch.object(manager, "read_server_mode", return_value={"engine": "strata", "agent": True, "vision": False}), \
                 mock.patch.object(mgr, "get_server_status", side_effect=lambda: next(statuses, {"server_running": True})), \
                 mock.patch.object(mgr, "start_server", return_value={"status": "ok"}), \
                 mock.patch.object(mgr, "_ensure_gateway_ready", return_value={"gateway_port": 11434, "gateway_model_alias": "local", "gateway_api_key": "k"}), \
                 mock.patch.object(manager.urllib.request, "urlopen", side_effect=[OSError("loading"), fake_props]), \
                 mock.patch.object(manager.time, "sleep"), \
                 mock.patch.object(agents, "open_terminal") as open_term:
                mgr._launch_agent_worker("codex", work, vision=False, resolved_shell="pwsh")
            self.assertEqual(mgr.agent_state["state"], "opened")
            open_term.assert_called_once()


if __name__ == "__main__":
    unittest.main()
