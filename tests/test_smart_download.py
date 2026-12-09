"""Tests for smart_download (blob reuse/hardlinks, multi-segment Range + resume + failover, and DownloadAdvisor)."""
import hashlib
import http.server
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import deploy
import manager
import smart_download


def _start_range_server(payload: bytes, *, support_range: bool = True, fail_first_n: int = 0, html_error: bool = False):
    sha = hashlib.sha256(payload).hexdigest()
    state = {"calls": 0, "range_gets": 0, "bytes_sent": 0}
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_HEAD(self):
            if html_error:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Linked-Etag", f'"{sha}"')
            if support_range:
                self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            with lock:
                state["calls"] += 1
                call_num = state["calls"]
            if html_error:
                body = b"<html>mirror landing page</html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if call_num <= fail_first_n:
                self.send_response(503)
                self.end_headers()
                return

            rng = self.headers.get("Range")
            if support_range and rng:
                m = re.match(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else (len(payload) - 1)
                    end = min(end, len(payload) - 1)
                    if start >= len(payload) or end < start:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(payload)}")
                        self.end_headers()
                        return
                    slice_bytes = payload[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                    self.send_header("Content-Length", str(len(slice_bytes)))
                    self.send_header("X-Linked-Etag", f'"{sha}"')
                    self.end_headers()
                    self.wfile.write(slice_bytes)
                    with lock:
                        state["range_gets"] += 1
                        state["bytes_sent"] += len(slice_bytes)
                    return

            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Linked-Etag", f'"{sha}"')
            self.end_headers()
            self.wfile.write(payload)
            with lock:
                state["bytes_sent"] += len(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_port}/blob.gguf", sha, state


class LocalBlobIndexTests(unittest.TestCase):
    def test_finds_same_hash_under_different_filename_and_hardlinks(self):
        with tempfile.TemporaryDirectory() as td:
            models = Path(td)
            src = models / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            payload = (b"PLE_SHARD_CONTENT_" * 2000)
            src.write_bytes(payload)
            expected_sha = hashlib.sha256(payload).hexdigest()

            idx = smart_download.LocalBlobIndex(models)
            dst = models / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
            matched, reason = idx.find_reusable(dst.name, len(payload), expected_sha, exclude=dst)
            self.assertEqual(matched, src)
            self.assertEqual(reason, "sha256")

            method = idx.link_or_copy(matched, dst, sha256=expected_sha)
            self.assertIn(method, ("hardlink", "copy"))
            self.assertEqual(dst.read_bytes(), payload)
            if method == "hardlink":
                self.assertEqual(src.stat().st_ino, dst.stat().st_ino)
                self.assertGreaterEqual(dst.stat().st_nlink, 2)

            # Cached index should still work on fresh LocalBlobIndex instance
            idx2 = smart_download.LocalBlobIndex(models)
            self.assertEqual(idx2.sha256_of(dst), expected_sha)


class MultiSegmentDownloaderTests(unittest.TestCase):
    def test_concurrent_multirange_download_and_sha256_verify(self):
        payload = os.urandom(3 * 1024 * 1024 + 12345)
        srv, th, url, sha, state = _start_range_server(payload, support_range=True)
        try:
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "model.gguf"
                idx = smart_download.LocalBlobIndex(Path(td))
                dl = smart_download.MultiSegmentDownloader(
                    connections=4,
                    segment_mb=1,
                    min_multithread_bytes=512 * 1024,
                    blob_index=idx,
                    logger=lambda *_: None,
                )
                # Ensure multiple segments by lowering segment_bytes for unit test
                dl.segment_bytes = 512 * 1024
                res = dl.download([url], dest, expected_size=len(payload), expected_sha256=sha)
                self.assertTrue(res["ok"])
                self.assertTrue(res["multirange"])
                self.assertEqual(dest.read_bytes(), payload)
                self.assertGreaterEqual(state["range_gets"], 4)
                self.assertFalse(dest.with_name(dest.name + ".segs.json").exists())
        finally:
            srv.shutdown()
            th.join(timeout=2)

    def test_resumes_from_existing_segs_json_without_redownloading_completed_segments(self):
        payload = os.urandom(2 * 1024 * 1024)
        srv, th, url, sha, state = _start_range_server(payload, support_range=True)
        try:
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "model.gguf"
                part = dest.with_name(dest.name + ".part")
                segs_file = dest.with_name(dest.name + ".segs.json")
                half = len(payload) // 2
                with open(part, "wb") as fh:
                    fh.truncate(len(payload))
                    fh.seek(0)
                    fh.write(payload[:half])
                segs_file.write_text(
                    json.dumps({
                        "size": len(payload),
                        "sha256": sha,
                        "segments": [[0, half, half], [half, len(payload), 0]],
                    }),
                    encoding="utf-8",
                )
                dl = smart_download.MultiSegmentDownloader(
                    connections=2,
                    min_multithread_bytes=512 * 1024,
                    logger=lambda *_: None,
                )
                dl.segment_bytes = half
                res = dl.download([url], dest, expected_size=len(payload), expected_sha256=sha)
                self.assertTrue(res["ok"])
                self.assertEqual(dest.read_bytes(), payload)
                # Only the second half + 1 probe byte should have been transferred
                self.assertLessEqual(state["bytes_sent"], half + 16)
        finally:
            srv.shutdown()
            th.join(timeout=2)

    def test_mirror_failover_switches_from_broken_primary_to_healthy_fallback(self):
        payload = os.urandom(1536 * 1024)
        bad_srv, bad_th, bad_url, _, _ = _start_range_server(payload, html_error=True)
        good_srv, good_th, good_url, sha, _ = _start_range_server(payload, support_range=True)
        try:
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "model.gguf"
                dl = smart_download.MultiSegmentDownloader(
                    connections=3,
                    min_multithread_bytes=256 * 1024,
                    logger=lambda *_: None,
                )
                dl.segment_bytes = 512 * 1024
                res = dl.download([bad_url, good_url], dest, expected_size=len(payload), expected_sha256=sha)
                self.assertTrue(res["ok"])
                self.assertEqual(dest.read_bytes(), payload)
        finally:
            bad_srv.shutdown()
            good_srv.shutdown()
            bad_th.join(timeout=2)
            good_th.join(timeout=2)

    def test_preflight_etag_reuse_skips_network_transfer(self):
        payload = b"REUSE_ME_" * 3000
        srv, th, url, sha, state = _start_range_server(payload, support_range=True)
        try:
            with tempfile.TemporaryDirectory() as td:
                models = Path(td)
                existing = models / "existing-ple.gguf"
                existing.write_bytes(payload)
                idx = smart_download.LocalBlobIndex(models)
                dest = models / "new-ple.gguf"
                dl = smart_download.MultiSegmentDownloader(blob_index=idx, logger=lambda *_: None)
                # Notice expected_size=0 and expected_sha256="": must discover via HEAD/Range probe!
                res = dl.download([url], dest)
                self.assertTrue(res["ok"])
                self.assertTrue(res["reused"])
                self.assertEqual(dest.read_bytes(), payload)
                self.assertLessEqual(state["bytes_sent"], 1)  # at most 1-byte Range probe or 0
        finally:
            srv.shutdown()
            th.join(timeout=2)


class DownloadAdvisorAndIntegrationTests(unittest.TestCase):
    def test_advisor_computes_shard_reuse_resumable_and_companion_suggestions(self):
        with tempfile.TemporaryDirectory() as td:
            models = Path(td)
            shard2_bytes = b"PLE_SHARED_" * 2000
            shard2_sha = hashlib.sha256(shard2_bytes).hexdigest()
            (models / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf").write_bytes(shard2_bytes)

            # Create a resumable .part + .segs.json for UD-Q4_K_M shard 1
            s1_size = 50000
            (models / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.part").write_bytes(b"\0" * s1_size)
            (models / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.segs.json").write_text(
                json.dumps({"size": s1_size, "segments": [[0, s1_size, 12345]]}),
                encoding="utf-8",
            )

            files = [
                {
                    "filename": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-*.gguf (2/2 分片)",
                    "size": s1_size + len(shard2_bytes),
                    "size_gb": round((s1_size + len(shard2_bytes)) / 1024**3, 2),
                    "quant": "Q4_K_M",
                    "is_mmproj": False,
                    "is_shard": True,
                    "shard_count": 2,
                    "shard_files": [
                        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                    ],
                    "shard_file_sizes": {
                        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": s1_size,
                        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf": len(shard2_bytes),
                    },
                    "shard_file_hashes": {
                        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf": shard2_sha,
                    },
                },
                {
                    "filename": "mmproj-BF16.gguf",
                    "size": 25000,
                    "size_gb": 0.01,
                    "quant": "BF16",
                    "is_mmproj": True,
                    "is_shard": False,
                },
            ]
            idx = smart_download.LocalBlobIndex(models)
            annotated, suggestions = smart_download.DownloadAdvisor.annotate_repo_files(
                "unsloth/Qwen4-35B-A3B-GGUF",
                files,
                idx,
                hw={"gpu_vram_mb": 16311, "ram_gb": 64.0},
            )
            q4 = annotated[0]
            self.assertEqual(q4["reusable_bytes"], len(shard2_bytes))
            self.assertEqual(q4["resumable_bytes"], 12345)
            self.assertEqual(q4["net_download_bytes"], s1_size - 12345)
            self.assertFalse(q4["already_complete"])
            kinds = {s["kind"] for s in suggestions}
            self.assertIn("recommended_model", kinds)
            self.assertIn("companion_mmproj", kinds)
            self.assertIn("related_engine", kinds)

    def test_deploy_downloader_integrates_multi_segment(self):
        payload = b"DEPLOY_TEST_" * 4000
        srv, th, url, sha, _ = _start_range_server(payload, support_range=True)
        try:
            with tempfile.TemporaryDirectory() as td:
                dl = deploy.Downloader({"download": {"connections": 4, "retries": 2}}, lambda *_: None)
                dest = Path(td) / "out.bin"
                self.assertTrue(dl.download_file(url, dest, expected_size=len(payload), expected_sha256=sha))
                self.assertEqual(dest.read_bytes(), payload)
        finally:
            srv.shutdown()
            th.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
