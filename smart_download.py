"""Smart download engine for llama-deploy.

Provides:
1. LocalBlobIndex: size + cached SHA-256 deduplication and zero-copy NTFS/POSIX hardlinking.
2. MultiSegmentDownloader: HTTP Range multi-connection concurrent downloading, persistent
   `.segs.json` resume, tail work-stealing, mirror failover, and SHA-256 verification.
3. DownloadAdvisor: companion/related-model suggestions and hardware/reuse annotations.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
BAD_PART_RE = re.compile(r"\.bad-\d+$")
DEFAULT_USER_AGENT = "llama-deploy/2.0"


class InvalidDownloadResponse(RuntimeError):
    """Raised when a remote endpoint returns HTML or an invalid payload instead of a binary."""


def _is_sha256(value: str) -> bool:
    return bool(value and HEX64_RE.match(value.strip().lower()))


def _extract_sha256_from_headers(headers) -> str:
    if not headers:
        return ""
    for key in ("X-Linked-Etag", "X-Linked-ETag", "ETag", "etag"):
        val = (headers.get(key) or "").strip().strip('"').strip("'")
        if val.startswith("W/"):
            val = val[2:].strip().strip('"')
        if _is_sha256(val):
            return val.lower()
    return ""


def _content_range_info(content_range: str) -> tuple[int | None, int | None, int]:
    m = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", content_range or "", re.I)
    if not m:
        return None, None, 0
    total = 0 if m.group(3) == "*" else int(m.group(3))
    return int(m.group(1)), int(m.group(2)), total


def _atomic_write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class LocalBlobIndex:
    """Indexes local model blobs for zero-copy reuse via hardlinks."""

    IGNORED_SUFFIXES = (".part", ".segs.json", ".tmp", ".done")
    IGNORED_NAMES = {".blob-index.json", ".ds_store", "thumbs.db"}

    def __init__(self, models_dir: Path, cache_file: Path | None = None):
        self.models_dir = Path(models_dir)
        self.cache_file = Path(cache_file) if cache_file else (self.models_dir / ".blob-index.json")
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = self._load_cache()

    def _load_cache(self) -> dict[str, dict]:
        try:
            if self.cache_file.is_file():
                data = json.loads(self.cache_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {}

    def _save_cache(self) -> None:
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(self.cache_file, self._cache)
        except Exception:
            pass

    @classmethod
    def _is_candidate_file(cls, path: Path) -> bool:
        name_low = path.name.lower()
        if name_low in cls.IGNORED_NAMES:
            return False
        if any(name_low.endswith(s) for s in cls.IGNORED_SUFFIXES):
            return False
        if BAD_PART_RE.search(name_low):
            return False
        return path.is_file()

    def scan_files(self) -> list[Path]:
        if not self.models_dir.exists():
            return []
        found: list[Path] = []
        for root, _, filenames in os.walk(self.models_dir):
            root_path = Path(root)
            for fn in filenames:
                p = root_path / fn
                try:
                    if self._is_candidate_file(p) and p.stat().st_size > 10000:
                        found.append(p)
                except OSError:
                    continue
        return found

    def _rel_key(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.models_dir.resolve()))
        except Exception:
            return str(path)

    def sha256_of(self, path: Path) -> str:
        path = Path(path)
        st = path.stat()
        key = self._rel_key(path)
        with self._lock:
            entry = self._cache.get(key)
            if (
                isinstance(entry, dict)
                and entry.get("size") == st.st_size
                and entry.get("mtime_ns") == st.st_mtime_ns
                and _is_sha256(entry.get("sha256", ""))
            ):
                return entry["sha256"]

        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                buf = fh.read(4 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        digest = h.hexdigest().lower()

        with self._lock:
            self._cache[key] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": digest,
            }
            self._save_cache()
        return digest

    def register(self, path: Path, sha256: str = "") -> None:
        path = Path(path)
        if not path.is_file():
            return
        st = path.stat()
        key = self._rel_key(path)
        if not _is_sha256(sha256):
            return
        with self._lock:
            self._cache[key] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": sha256.lower(),
            }
            self._save_cache()

    def find_by_sha256(
        self, expected_size: int, expected_sha256: str, exclude: Path | None = None
    ) -> Path | None:
        if expected_size <= 0 or not _is_sha256(expected_sha256):
            return None
        target = expected_sha256.strip().lower()
        excl_resolved = exclude.resolve() if exclude and exclude.exists() else None

        candidates = []
        for p in self.scan_files():
            try:
                if excl_resolved is not None and p.resolve() == excl_resolved:
                    continue
                if p.stat().st_size == expected_size:
                    candidates.append(p)
            except OSError:
                continue

        # Prefer root models/ directory and cached hash hits first
        candidates.sort(key=lambda p: (0 if p.parent == self.models_dir else 1, str(p)))
        for cand in candidates:
            try:
                if self.sha256_of(cand) == target:
                    return cand
            except OSError:
                continue
        return None

    def find_reusable(
        self,
        filename: str = "",
        expected_size: int = 0,
        expected_sha256: str = "",
        exclude: Path | None = None,
    ) -> tuple[Path | None, str]:
        if expected_size and _is_sha256(expected_sha256):
            by_hash = self.find_by_sha256(expected_size, expected_sha256, exclude=exclude)
            if by_hash is not None:
                return by_hash, "sha256"

        if filename:
            pure = Path(filename).name
            candidates = [
                self.models_dir / filename,
                self.models_dir / pure,
            ]
            for p in self.scan_files():
                if p.name == pure and p not in candidates:
                    candidates.append(p)
            excl_resolved = exclude.resolve() if exclude and exclude.exists() else None
            for cand in candidates:
                if not cand.exists() or not self._is_candidate_file(cand):
                    continue
                try:
                    if excl_resolved is not None and cand.resolve() == excl_resolved:
                        continue
                    sz = cand.stat().st_size
                except OSError:
                    continue
                if expected_size > 0:
                    if sz == expected_size:
                        return cand, "filename"
                elif sz > 10000:
                    return cand, "filename"
        return None, ""

    def link_or_copy(self, src: Path, dest: Path, sha256: str = "") -> str:
        src = Path(src)
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() == dest.resolve():
            return "same"
        if dest.exists() or dest.is_symlink():
            dest.unlink(missing_ok=True)
        method = "hardlink"
        try:
            os.link(src, dest)
        except OSError:
            shutil.copy2(src, dest)
            method = "copy"

        part = dest.with_name(dest.name + ".part")
        segs = dest.with_name(dest.name + ".segs.json")
        part.unlink(missing_ok=True)
        segs.unlink(missing_ok=True)
        if _is_sha256(sha256):
            self.register(dest, sha256)
        return method

    @staticmethod
    def resumable_bytes_for(dest: Path) -> int:
        dest = Path(dest)
        part = dest.with_name(dest.name + ".part")
        state = dest.with_name(dest.name + ".segs.json")
        if not part.is_file():
            return 0
        try:
            part_size = part.stat().st_size
        except OSError:
            return 0
        if state.is_file():
            try:
                raw = json.loads(state.read_text(encoding="utf-8"))
                segs = raw.get("segments", raw) if isinstance(raw, dict) else raw
                if isinstance(segs, list) and segs:
                    done = sum(int(s[2]) for s in segs if len(s) >= 3)
                    return min(done, part_size)
            except Exception:
                pass
        return part_size


class MultiSegmentDownloader:
    """Concurrent multi-segment HTTP Range downloader with resume and failover."""

    MIN_MULTITHREAD_BYTES = 16 * 1024 * 1024
    STEAL_MIN_REMAINING = 16 * 1024 * 1024
    CHUNK_SIZE = 256 * 1024

    def __init__(
        self,
        connections: int = 8,
        segment_mb: int = 32,
        timeout: int = 120,
        retries: int = 6,
        verify_sha256: bool = True,
        reuse_local: bool = True,
        min_multithread_bytes: int = MIN_MULTITHREAD_BYTES,
        blob_index: LocalBlobIndex | None = None,
        logger: Callable[[str], None] = print,
    ):
        self.connections = max(1, min(int(connections or 8), 16))
        self.segment_bytes = max(4, int(segment_mb or 32)) * 1024 * 1024
        self.timeout = max(10, int(timeout or 120))
        self.retries = max(1, int(retries or 6))
        self.verify_sha256 = bool(verify_sha256)
        self.reuse_local = bool(reuse_local)
        self.min_multithread_bytes = int(min_multithread_bytes)
        self.blob_index = blob_index
        self.log = logger

    def probe_url(self, url: str) -> dict:
        headers = {"User-Agent": DEFAULT_USER_AGENT}
        # 1. Try HEAD first
        try:
            req = urllib.request.Request(url, headers=headers, method="HEAD")
            with urllib.request.urlopen(req, timeout=min(self.timeout, 30)) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype or "application/xhtml+xml" in ctype:
                    raise InvalidDownloadResponse(
                        f"服务器返回了 HTML 页面而不是目标文件（{ctype.split(';', 1)[0]}）"
                    )
                total = int(resp.headers.get("Content-Length") or 0)
                ar = (resp.headers.get("Accept-Ranges") or "").lower()
                accept_ranges = "bytes" in ar
                sha = _extract_sha256_from_headers(resp.headers)
                final_url = resp.geturl() or url
                if total > 0 and accept_ranges:
                    return {
                        "total_size": total,
                        "accept_ranges": True,
                        "etag_sha256": sha,
                        "content_type": ctype,
                        "final_url": final_url,
                    }
        except InvalidDownloadResponse:
            raise
        except Exception:
            pass

        # 2. Fallback to Range: bytes=0-0 GET (reliable across mirrors that disable HEAD or omit headers)
        req = urllib.request.Request(url, headers={**headers, "Range": "bytes=0-0"}, method="GET")
        with urllib.request.urlopen(req, timeout=min(self.timeout, 30)) as resp:
            status = getattr(resp, "status", resp.getcode())
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype or "application/xhtml+xml" in ctype:
                raise InvalidDownloadResponse(
                    f"服务器返回了 HTML 页面而不是目标文件（{ctype.split(';', 1)[0]}）"
                )
            sha = _extract_sha256_from_headers(resp.headers)
            final_url = resp.geturl() or url
            if status == 206:
                _, _, cr_total = _content_range_info(resp.headers.get("Content-Range", ""))
                return {
                    "total_size": cr_total,
                    "accept_ranges": True,
                    "etag_sha256": sha,
                    "content_type": ctype,
                    "final_url": final_url,
                }
            total = int(resp.headers.get("Content-Length") or 0)
            ar = (resp.headers.get("Accept-Ranges") or "").lower()
            return {
                "total_size": total,
                "accept_ranges": "bytes" in ar,
                "etag_sha256": sha,
                "content_type": ctype,
                "final_url": final_url,
            }

    def _try_local_reuse(
        self, dest: Path, expected_size: int, expected_sha256: str
    ) -> dict | None:
        if not (self.reuse_local and self.blob_index and expected_size > 0 and _is_sha256(expected_sha256)):
            return None
        match = self.blob_index.find_by_sha256(expected_size, expected_sha256, exclude=dest)
        if match is None:
            return None
        method = self.blob_index.link_or_copy(match, dest, sha256=expected_sha256)
        self.log(
            f"   ♻️  命中本地同指纹文件 ({method}): {match.name} → {dest.name} "
            f"(零流量省下 {expected_size / (1024**3):.2f} GiB)"
        )
        return {
            "ok": True,
            "reused": True,
            "method": method,
            "source": str(match),
            "saved_bytes": expected_size,
            "sha256": expected_sha256.lower(),
        }

    def _load_or_init_segments(
        self, part: Path, state: Path, total_size: int, sha256: str
    ) -> list[list[int]]:
        if part.is_file() and part.stat().st_size == total_size and state.is_file():
            try:
                raw = json.loads(state.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("size") == total_size:
                    segs = raw.get("segments", [])
                elif isinstance(raw, list) and raw:
                    # Legacy segdl.py list format: [[start, end, done], ...]
                    segs = raw
                else:
                    segs = []
                if (
                    segs
                    and segs[0][0] == 0
                    and segs[-1][1] == total_size
                    and all(len(s) == 3 and 0 <= s[2] <= (s[1] - s[0]) for s in segs)
                ):
                    return [[int(s[0]), int(s[1]), int(s[2])] for s in segs]
            except Exception:
                pass

        with open(part, "wb") as fh:
            fh.truncate(total_size)

        # Ensure enough segments so workers stay busy (never fewer than connections if large enough)
        seg_size = self.segment_bytes
        if total_size // seg_size < self.connections and total_size >= self.connections * 4 * 1024 * 1024:
            seg_size = max(4 * 1024 * 1024, (total_size + self.connections - 1) // self.connections)
        segs = [[s, min(s + seg_size, total_size), 0] for s in range(0, total_size, seg_size)]
        _atomic_write_json(state, {"size": total_size, "sha256": sha256, "segments": segs})
        return segs

    @staticmethod
    def _format_progress(done: int, total: int, rate_bps: float, active_workers: int) -> str:
        pct = min(done / total * 100.0, 100.0) if total > 0 else 0.0
        bar_len = 36
        filled = int(bar_len * pct / 100.0)
        bar = "█" * filled + "░" * (bar_len - filled)
        rate_mb = rate_bps / (1024 * 1024)
        eta_s = int((total - done) / rate_bps) if rate_bps > 1024 else 0
        eta_str = f"{eta_s // 60}m{eta_s % 60:02d}s" if eta_s >= 60 else f"{eta_s}s"
        if total >= 1024**3:
            sz = f"{done / (1024**3):.2f}/{total / (1024**3):.2f} GiB"
        else:
            sz = f"{done / (1024**2):.0f}/{total / (1024**2):.0f} MB"
        return f"   [{bar}] {pct:5.1f}% ({sz}) {rate_mb:5.1f} MB/s · {active_workers}并发 · ETA {eta_str}"

    def _download_multirange(
        self,
        urls: list[str],
        dest: Path,
        total_size: int,
        sha256: str,
        progress_cb=None,
    ) -> bool:
        part = dest.with_name(dest.name + ".part")
        state = dest.with_name(dest.name + ".segs.json")
        segs = self._load_or_init_segments(part, state, total_size, sha256)

        already = sum(s[2] for s in segs)
        if already > 0 and already < total_size:
            self.log(f"   ⏯️  多段断点续传: 已有 {already / (1024**3):.2f}/{total_size / (1024**3):.2f} GiB")

        lock = threading.Lock()
        active_indices: set[int] = set()
        fatal_error: list[str] = []
        url_state = {"idx": 0, "failures": [0] * len(urls)}
        workers_n = min(self.connections, max(1, sum(1 for s in segs if s[0] + s[2] < s[1])))
        self.log(f"   🚀 启用 {workers_n} 线程并发分段下载 ({len(segs)} 段)")

        def persist_state() -> None:
            _atomic_write_json(state, {"size": total_size, "sha256": sha256, "segments": segs})

        def claim_segment() -> int | None:
            with lock:
                for idx, seg in enumerate(segs):
                    if idx not in active_indices and seg[0] + seg[2] < seg[1]:
                        active_indices.add(idx)
                        return idx
                # Tail work-stealing: split largest active segment with >= STEAL_MIN_REMAINING left
                best_idx = -1
                best_rem = 0
                for idx in active_indices:
                    seg = segs[idx]
                    rem = seg[1] - (seg[0] + seg[2])
                    if rem >= self.STEAL_MIN_REMAINING and rem > best_rem:
                        best_rem = rem
                        best_idx = idx
                if best_idx >= 0:
                    victim = segs[best_idx]
                    cur_pos = victim[0] + victim[2]
                    mid = cur_pos + (victim[1] - cur_pos) // 2
                    old_end = victim[1]
                    victim[1] = mid
                    new_idx = len(segs)
                    segs.append([mid, old_end, 0])
                    active_indices.add(new_idx)
                    return new_idx
                return None

        def current_url() -> tuple[int, str]:
            with lock:
                idx = url_state["idx"] % len(urls)
                return idx, urls[idx]

        def report_url_fail(u_idx: int, permanent: bool = False) -> bool:
            with lock:
                if permanent:
                    url_state["failures"][u_idx] = max(url_state["failures"][u_idx], self.retries + 5)
                else:
                    url_state["failures"][u_idx] += 1
                # Rotate to next candidate URL that hasn't exhausted retries
                for step in range(1, len(urls) + 1):
                    cand = (u_idx + step) % len(urls)
                    if url_state["failures"][cand] < self.retries + 5:
                        if cand != u_idx:
                            url_state["idx"] = cand
                            self.log(f"   🔄 源 {u_idx + 1} 异常，自动切换备用源 {cand + 1}")
                        return True
                return False

        def worker():
            try:
                fh = open(part, "r+b")
            except Exception as exc:
                with lock:
                    fatal_error.append(str(exc))
                return
            try:
                while True:
                    with lock:
                        if fatal_error:
                            return
                    seg_idx = claim_segment()
                    if seg_idx is None:
                        return
                    try:
                        retries_left = self.retries
                        while True:
                            with lock:
                                seg = segs[seg_idx]
                                pos = seg[0] + seg[2]
                                end = seg[1]
                            if pos >= end:
                                break
                            u_idx, url = current_url()
                            try:
                                req = urllib.request.Request(
                                    url,
                                    headers={
                                        "User-Agent": DEFAULT_USER_AGENT,
                                        "Range": f"bytes={pos}-{end - 1}",
                                    },
                                )
                                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                                    status = getattr(resp, "status", resp.getcode())
                                    ctype = (resp.headers.get("Content-Type") or "").lower()
                                    if "text/html" in ctype or "application/xhtml+xml" in ctype:
                                        raise InvalidDownloadResponse(f"HTML response from {url}")
                                    if status != 206:
                                        raise RuntimeError(f"Expected HTTP 206, got {status}")
                                    while True:
                                        with lock:
                                            seg = segs[seg_idx]
                                            cur = seg[0] + seg[2]
                                            cur_end = seg[1]
                                        rem = cur_end - cur
                                        if rem <= 0:
                                            break
                                        chunk = resp.read(min(self.CHUNK_SIZE, rem))
                                        if not chunk:
                                            break
                                        fh.seek(cur)
                                        fh.write(chunk)
                                        with lock:
                                            # Guard against concurrent tail split between read() and lock
                                            allowed = max(0, segs[seg_idx][1] - (segs[seg_idx][0] + segs[seg_idx][2]))
                                            segs[seg_idx][2] += min(len(chunk), allowed)
                                    retries_left = self.retries
                            except InvalidDownloadResponse as exc:
                                if not report_url_fail(u_idx, permanent=True):
                                    with lock:
                                        fatal_error.append(str(exc))
                                    return
                            except urllib.error.HTTPError as exc:
                                perm = exc.code in (401, 403, 404)
                                if not perm and retries_left > 0:
                                    retries_left -= 1
                                if not report_url_fail(u_idx, permanent=perm) and retries_left <= 0:
                                    with lock:
                                        fatal_error.append(f"HTTP {exc.code}: {exc.reason}")
                                    return
                                time.sleep(min(8, 2 ** max(0, self.retries - retries_left)))
                            except Exception as exc:
                                if retries_left <= 0:
                                    if not report_url_fail(u_idx, permanent=True):
                                        with lock:
                                            fatal_error.append(str(exc))
                                        return
                                    retries_left = self.retries
                                else:
                                    retries_left -= 1
                                    if retries_left <= self.retries // 2:
                                        report_url_fail(u_idx, permanent=False)
                                    time.sleep(min(8, 2 ** max(0, self.retries - retries_left)))
                    finally:
                        with lock:
                            active_indices.discard(seg_idx)
                            fh.flush()
                            persist_state()
            finally:
                fh.close()

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers_n)]
        for t in threads:
            t.start()

        last_done = sum(s[2] for s in segs)
        last_time = time.monotonic()
        last_pct = -5.0
        while any(t.is_alive() for t in threads):
            time.sleep(1.0)
            now = time.monotonic()
            with lock:
                done = sum(s[2] for s in segs)
                act = len(active_indices)
            dt = max(now - last_time, 1e-3)
            pct = (done / total_size * 100.0) if total_size > 0 else 0.0
            if pct - last_pct >= 2.0 or dt >= 5.0:
                rate = max(0.0, (done - last_done) / dt)
                self.log(self._format_progress(done, total_size, rate, act))
                if progress_cb:
                    progress_cb(done, total_size, rate)
                last_done = done
                last_time = now
                last_pct = pct
                with lock:
                    persist_state()

        for t in threads:
            t.join()

        with lock:
            if fatal_error:
                persist_state()
                self.log(f"   ❌ 分段下载中止，已保存断点: {fatal_error[0]}")
                return False
            final_done = sum(s[2] for s in segs)
        if final_done != total_size:
            persist_state()
            self.log(f"   ⚠️  下载未完成 ({final_done}/{total_size} bytes)，已保留断点")
            return False

        self.log(self._format_progress(total_size, total_size, 0.0, 0))
        return True

    def _download_single_stream(
        self, urls: list[str], dest: Path, expected_size: int = 0, progress_cb=None
    ) -> bool:
        part = dest.with_name(dest.name + ".part")
        max_attempts = max(self.retries, 10 if expected_size >= 1024**3 else self.retries)
        for url in urls:
            for attempt in range(1, max_attempts + 1):
                try:
                    resume_from = part.stat().st_size if part.exists() else 0
                    headers = {"User-Agent": DEFAULT_USER_AGENT}
                    if resume_from > 0:
                        headers["Range"] = f"bytes={resume_from}-"
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        status = getattr(resp, "status", resp.getcode())
                        ctype = (resp.headers.get("Content-Type") or "").lower()
                        if "text/html" in ctype or "application/xhtml+xml" in ctype:
                            raise InvalidDownloadResponse(
                                f"服务器返回了 HTML 页面而不是目标文件（{ctype.split(';', 1)[0]}）"
                            )
                        clen = int(resp.headers.get("Content-Length") or 0)
                        mode = "wb"
                        done = 0
                        total = expected_size or clen
                        if resume_from > 0 and status == 206:
                            cr_start, _, cr_total = _content_range_info(resp.headers.get("Content-Range", ""))
                            if cr_start is not None and cr_start != resume_from:
                                part.unlink(missing_ok=True)
                                raise RuntimeError("断点续传位置不匹配")
                            mode = "ab"
                            done = resume_from
                            total = expected_size or cr_total or (resume_from + clen)
                        elif resume_from > 0:
                            part.unlink(missing_ok=True)

                        last_pct = -5.0
                        with open(part, mode) as fh:
                            while True:
                                chunk = resp.read(self.CHUNK_SIZE)
                                if not chunk:
                                    break
                                fh.write(chunk)
                                done += len(chunk)
                                if total > 0:
                                    pct = done / total * 100.0
                                    if pct - last_pct >= 5.0 or done == total:
                                        self.log(f"   [单流] {pct:5.1f}% ({done // (1024*1024)}/{total // (1024*1024)} MB)")
                                        last_pct = pct
                                if progress_cb:
                                    progress_cb(done, total, 0.0)
                    needed = expected_size or total
                    if part.exists() and ((needed and part.stat().st_size == needed) or (not needed and part.stat().st_size > 1000)):
                        return True
                except InvalidDownloadResponse as exc:
                    part.unlink(missing_ok=True)
                    raise exc
                except urllib.error.HTTPError as exc:
                    if exc.code == 416 and expected_size and part.exists() and part.stat().st_size == expected_size:
                        return True
                    if exc.code in (401, 403, 404):
                        break
                    time.sleep(min(6, attempt))
                except Exception:
                    time.sleep(min(6, attempt))
        return False

    def download(
        self,
        urls: list[str],
        dest: Path,
        expected_size: int = 0,
        expected_sha256: str = "",
        progress_cb=None,
    ) -> dict:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        urls = list(dict.fromkeys([u for u in urls if u]))
        if not urls:
            return {"ok": False, "error": "empty url list"}

        # 1. Early local dedup if size + hash are already known
        reused = self._try_local_reuse(dest, expected_size, expected_sha256)
        if reused:
            return reused

        # 2. Pre-flight probe for Range support, exact size, and ETag SHA-256
        probed_size = expected_size
        probed_sha = expected_sha256.lower() if _is_sha256(expected_sha256) else ""
        accept_ranges = False
        ordered_urls = list(urls)
        probed_ok = False
        last_invalid = None
        for idx, url in enumerate(urls):
            try:
                info = self.probe_url(url)
                probed_ok = True
                probed_size = probed_size or info.get("total_size", 0)
                if not probed_sha and _is_sha256(info.get("etag_sha256", "")):
                    probed_sha = info["etag_sha256"]
                accept_ranges = bool(info.get("accept_ranges"))
                # Drop leading failing/HTML mirrors and prioritize responsive one
                ordered_urls = [u for u in urls[idx:] if u]
                break
            except InvalidDownloadResponse as exc:
                last_invalid = exc
                continue
            except Exception:
                continue
        if not probed_ok and last_invalid is not None and len(urls) == 1:
            raise last_invalid
        if not probed_ok and last_invalid is not None:
            # All URLs failed probe and at least one returned HTML; only abort if none remain
            valid_candidates = []
            for url in urls:
                try:
                    self.probe_url(url)
                    valid_candidates.append(url)
                except Exception:
                    pass
            if not valid_candidates:
                raise last_invalid

        # 3. Re-check local reuse now that pre-flight probe may have revealed exact size + ETag SHA-256
        reused = self._try_local_reuse(dest, probed_size, probed_sha)
        if reused:
            return reused

        part = dest.with_name(dest.name + ".part")
        state = dest.with_name(dest.name + ".segs.json")

        # 4. Run multi-segment concurrent or single-stream resumable download
        use_multi = (
            probed_size >= self.min_multithread_bytes
            and accept_ranges
            and self.connections > 1
        )
        ok = (
            self._download_multirange(ordered_urls, dest, probed_size, probed_sha, progress_cb=progress_cb)
            if use_multi
            else self._download_single_stream(ordered_urls, dest, probed_size, progress_cb=progress_cb)
        )
        if not ok:
            return {"ok": False, "error": "download incomplete"}

        # 5. Integrity verification & atomic commit
        if self.verify_sha256 and _is_sha256(probed_sha) and part.is_file():
            self.log(f"   🔐 校验 SHA-256: {dest.name}...")
            h = hashlib.sha256()
            with open(part, "rb") as fh:
                while True:
                    buf = fh.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    h.update(buf)
            actual = h.hexdigest().lower()
            if actual != probed_sha:
                bad = dest.with_name(dest.name + f".bad-{int(time.time())}")
                os.replace(part, bad)
                state.unlink(missing_ok=True)
                self.log(f"   ❌ SHA-256 校验失败，已隔离为 {bad.name}")
                return {"ok": False, "error": f"sha256 mismatch: {actual} != {probed_sha}"}

        os.replace(part, dest)
        state.unlink(missing_ok=True)
        if self.blob_index:
            self.blob_index.register(dest, probed_sha)
        return {
            "ok": True,
            "reused": False,
            "multirange": use_multi,
            "size": dest.stat().st_size,
            "sha256": probed_sha,
        }


class DownloadAdvisor:
    """Computes local reuse, resumable progress, hardware fit, and companion suggestions."""

    QUANT_PRIORITY = (
        "UD-Q4_K_XL",
        "UD-IQ4_XS",
        "IQ4_XS",
        "UD-Q4_K_M",
        "Q4_K_M",
        "UD-Q4_K_S",
        "Q4_K_S",
        "UD-Q5_K_M",
        "Q5_K_M",
        "Q6_K",
        "Q8_0",
        "IQ3_S",
        "UD-IQ3_XXS",
        "Q3_K_M",
    )

    @classmethod
    def _quant_rank(cls, quant: str) -> int:
        q = (quant or "").upper()
        if q in cls.QUANT_PRIORITY:
            return cls.QUANT_PRIORITY.index(q)
        return 99

    @classmethod
    def annotate_repo_files(
        cls,
        repo_id: str,
        files: list[dict],
        blob_index: LocalBlobIndex,
        hw: dict | None = None,
        source: str = "huggingface",
    ) -> tuple[list[dict], list[dict]]:
        hw = hw or {}
        vram_mb = int(hw.get("gpu_vram_mb") or 0)
        ram_gb = float(hw.get("ram_gb") or 0.0)
        vram_gb = vram_mb / 1024.0 if vram_mb else 0.0
        usable_vram_gb = max(0.0, vram_gb - 1.5) if vram_gb else 0.0

        annotated: list[dict] = []
        main_candidates: list[dict] = []
        mmproj_candidates: list[dict] = []

        for raw in files:
            if not isinstance(raw, dict) or raw.get("error"):
                annotated.append(raw)
                continue
            item = dict(raw)
            total_size = int(item.get("size") or 0)
            reusable_bytes = 0
            resumable_bytes = 0
            reusable_files: list[str] = []

            if item.get("is_shard") and item.get("shard_files"):
                sizes = item.get("shard_file_sizes") or {}
                hashes = item.get("shard_file_hashes") or {}
                for sh_name in item["shard_files"]:
                    pure = Path(sh_name).name
                    sh_size = int(sizes.get(sh_name, sizes.get(pure, 0)) or 0)
                    sh_hash = hashes.get(sh_name, hashes.get(pure, ""))
                    matched, reason = blob_index.find_reusable(pure, sh_size, sh_hash)
                    if matched is not None:
                        matched_sz = sh_size or matched.stat().st_size
                        reusable_bytes += matched_sz
                        reusable_files.append(f"{pure} ← {matched.name} ({reason})")
                    else:
                        res_dest = (blob_index.models_dir / "vision" / pure) if item.get("is_mmproj") else (blob_index.models_dir / pure)
                        resumable_bytes += blob_index.resumable_bytes_for(res_dest)
            else:
                fname = item.get("filename", "")
                pure = Path(fname).name
                fhash = item.get("sha256", "")
                matched, reason = blob_index.find_reusable(pure, total_size, fhash)
                if matched is not None:
                    matched_sz = total_size or matched.stat().st_size
                    reusable_bytes = matched_sz
                    reusable_files.append(f"{pure} ← {matched.name} ({reason})")
                else:
                    res_dest = (blob_index.models_dir / "vision" / pure) if item.get("is_mmproj") else (blob_index.models_dir / pure)
                    resumable_bytes = blob_index.resumable_bytes_for(res_dest)

            if total_size > 0:
                reusable_bytes = min(reusable_bytes, total_size)
                net_bytes = max(0, total_size - reusable_bytes - resumable_bytes)
                already_complete = reusable_bytes >= total_size
            else:
                net_bytes = 0
                already_complete = bool(reusable_files)

            item["reusable_bytes"] = reusable_bytes
            item["reusable_gb"] = round(reusable_bytes / (1024**3), 2)
            item["reusable_files"] = reusable_files
            item["resumable_bytes"] = resumable_bytes
            item["resumable_gb"] = round(resumable_bytes / (1024**3), 2)
            item["net_download_bytes"] = net_bytes
            item["net_download_gb"] = round(net_bytes / (1024**3), 2)
            item["already_complete"] = already_complete
            item["recommended"] = False
            item["recommend_reason"] = ""
            annotated.append(item)

            if item.get("is_mmproj"):
                mmproj_candidates.append(item)
            else:
                main_candidates.append(item)

        suggestions: list[dict] = []
        is_qwen4 = "qwen4-35b-a3b" in f"{repo_id}".lower()

        # Recommend best main model quantization for this hardware
        best_main = None
        if main_candidates:
            if is_qwen4:
                # For Qwen4-35B-A3B: prefer UD-Q4_K_XL if >=24GB VRAM or >=32GB RAM; UD-IQ4_XS otherwise
                pref = "UD-Q4_K_XL" if (ram_gb >= 40 and vram_gb >= 15) else "UD-IQ4_XS"
                for c in main_candidates:
                    if (c.get("quant") or "").upper() == pref or pref.lower() in (c.get("filename") or "").lower():
                        best_main = c
                        break
                if best_main is None:
                    for c in main_candidates:
                        if "iq4_xs" in (c.get("filename") or "").lower():
                            best_main = c
                            break
            if best_main is None:
                fitting = [
                    c for c in main_candidates
                    if (not usable_vram_gb or not c.get("size_gb") or c["size_gb"] <= usable_vram_gb * 1.1)
                ] or main_candidates
                fitting.sort(key=lambda c: (cls._quant_rank(c.get("quant", "")), -(c.get("size") or 0)))
                best_main = fitting[0]

        if best_main is not None:
            best_main["recommended"] = True
            net_gb = best_main.get("net_download_gb", best_main.get("size_gb", 0))
            if is_qwen4:
                best_main["recommend_reason"] = (
                    f"适配 {ram_gb:.0f} GB 内存 / {vram_gb:.1f} GB 主卡，走 Strata 引擎高命中加速"
                    if ram_gb or vram_gb else "Qwen4 Strata 优选档"
                )
            elif best_main.get("already_complete"):
                best_main["recommend_reason"] = "本地已完整就绪，零下载直接启用"
            else:
                best_main["recommend_reason"] = f"均衡质量与本机显存适配（实需下载 {net_gb:.2f} GB）"
            suggestions.append({
                "kind": "recommended_model",
                "title": f"推荐主模型：{best_main['filename']}",
                "detail": best_main["recommend_reason"] + (
                    f"；可复用本地 {best_main['reusable_gb']:.2f} GB" if best_main.get("reusable_gb") else ""
                ),
                "filename": best_main["filename"],
            })

        # Companion mmproj suggestion
        if mmproj_candidates:
            mm_sorted = sorted(
                mmproj_candidates,
                key=lambda m: (0 if m.get("already_complete") else 1, 0 if "bf16" in m["filename"].lower() else 1, -(m.get("size") or 0)),
            )
            best_mm = mm_sorted[0]
            if best_mm.get("already_complete"):
                detail = f"本地已存在同指纹/同名视觉模块，关联即可启用（省 {best_mm.get('size_gb', 0):.2f} GB 下载）"
            else:
                detail = f"如需识图建议一并勾选下载（{best_mm.get('size_gb', 0):.2f} GB）"
            suggestions.append({
                "kind": "companion_mmproj",
                "title": f"建议配套视觉模块：{best_mm['filename']}",
                "detail": detail,
                "filename": best_mm["filename"],
            })

        # Related engine / optional adapter hints for Qwen4-35B-A3B
        if is_qwen4:
            if source != "strata":
                suggestions.append({
                    "kind": "related_engine",
                    "title": "关联引擎提示：此仓库推荐选用 Strata 引擎档位（UD-IQ4_XS / UD-Q4_K_XL）",
                    "detail": "共享 10.73 GiB PLE 分片（可零流量硬链接复用），且开启 MTP+Suffix 投机与 256K KV 流式加速。",
                })
            loop_file = blob_index.models_dir / "Qwen4-35B-A3B-Loop.safetensors"
            if loop_file.is_file():
                suggestions.append({
                    "kind": "companion_ready",
                    "title": "已检测到可选深度思考权重：Qwen4-35B-A3B-Loop.safetensors",
                    "detail": "可在配置中切换「Qwen4 Loop 模式」体验 2 步循环推理精炼。",
                })

        return annotated, suggestions
