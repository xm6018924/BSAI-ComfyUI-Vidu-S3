#!/usr/bin/env python3
"""BSAI 多线程分段下载器（hf-mirror 单连接被限速 ~1.1MB/s，分段可跑到 20MB/s+）

用法: python bsai_fast_dl.py <目标根目录> <repo> <prefix1> [prefix2 ...]
  例: python bsai_fast_dl.py ~/Vidu-S3/models GensPI/Vidu-S3 avatar-mini/backbone/quantized refiner/avatar/quantized
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
PARTS = int(os.environ.get("BSAI_DL_PARTS", "12"))
FILES_INFLIGHT = int(os.environ.get("BSAI_DL_FILES", "2"))
PRINT_LOCK = threading.Lock()


def log(msg: str) -> None:
    with PRINT_LOCK:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _open(url: str, headers: dict | None = None, tries: int = 10):
    """带 429/5xx 退避的 open。"""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                wait = min(15 * (attempt + 1), 120)
                log(f"  HTTP {exc.code}，{wait}s 后重试（{attempt+1}/{tries}） {url.rsplit('/',1)[-1]}")
                time.sleep(wait)
                continue
            raise
        except Exception:
            if attempt < tries - 1:
                time.sleep(min(10 * (attempt + 1), 60))
                continue
            raise
    raise RuntimeError(url)


def list_repo(repo: str) -> list[dict]:
    url = f"{ENDPOINT}/api/models/{repo}?blobs=true"
    with _open(url) as r:
        data = json.load(r)
    out = []
    for s in data.get("siblings", []):
        size = s.get("size") or (s.get("lfs") or {}).get("size") or 0
        out.append({"path": s["rfilename"], "size": int(size)})
    return out


def head_size(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range") or ""
        if "/" in cr:
            return int(cr.rsplit("/", 1)[1])
        return int(r.headers.get("Content-Length") or 0)


def fetch_part(url: str, path: Path, start: int, end: int, progress: dict) -> None:
    """下载 [start, end] 到 path（含端点），失败自动续传重试。"""
    span = end - start + 1
    last = 0
    for attempt in range(12):
        have = path.stat().st_size if path.exists() else 0
        if have > span:  # 上一次用了不同分段数，分片超出边界 -> 截断
            with path.open("r+b") as fh:
                fh.truncate(span)
            have = span
        if have >= span:
            return
        last = have
        try:
            with _open(url, {"Range": f"bytes={start + have}-{end}"}) as r, path.open("ab") as fh:
                while True:
                    buf = r.read(1024 * 512)
                    if not buf:
                        break
                    fh.write(buf)
                    progress[path.name] = progress.get(path.name, 0) + len(buf)
            if path.stat().st_size >= span:
                return
        except Exception as exc:
            log(f"  分片重试 {path.name} ({have}/{span}): {type(exc).__name__} {exc}")
            time.sleep(min(3 * (attempt + 1), 30))
    raise RuntimeError(f"{path.name} 未完成 {last}/{span}")


def download_file(repo: str, item: dict, root: Path) -> None:
    rel = item["path"]
    dest = root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{ENDPOINT}/{repo}/resolve/main/{rel}"
    size = item["size"] or head_size(url)
    if dest.exists() and dest.stat().st_size == size:
        log(f"跳过（已完整） {rel} {size/1024**2:.0f}MB")
        return
    if dest.exists():
        log(f"大小不符，删除后重下 {rel}（{dest.stat().st_size} != {size}）")
        dest.unlink()
    if size < 32 * 1024 * 1024:  # 小文件直接单流
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as fh:
            fh.write(r.read())
        log(f"完成 {rel} {size/1024**2:.1f}MB")
        return

    tmp = dest.with_suffix(dest.suffix + ".bsaidl")
    tmp.mkdir(exist_ok=True)
    span = size // PARTS + 1
    bounds = [(i * span, min((i + 1) * span - 1, size - 1)) for i in range(PARTS)]
    progress: dict[str, int] = {}
    t0 = time.time()
    with cf.ThreadPoolExecutor(PARTS) as ex:
        futs = [ex.submit(fetch_part, url, tmp / f"p{i:02d}", s, e, progress) for i, (s, e) in enumerate(bounds)]
        while not all(f.done() for f in futs):
            time.sleep(15)
            done = sum(p.stat().st_size for p in tmp.glob("p*") if p.exists())
            rate = done / max(time.time() - t0, 1) / 1024**2
            log(f"  {rel}  {done/1024**3:.2f}/{size/1024**3:.2f}GB  {100*done/max(size,1):.0f}%  {rate:.1f}MB/s")
        for f in futs:
            f.result()
    with dest.open("wb") as out:
        for i in range(PARTS):
            part = tmp / f"p{i:02d}"
            with part.open("rb") as fh:
                while True:
                    buf = fh.read(1024 * 1024 * 8)
                    if not buf:
                        break
                    out.write(buf)
            part.unlink()
    tmp.rmdir()
    got = dest.stat().st_size
    speed = got / max(time.time() - t0, 1) / 1024**2
    log(f"完成 {rel} {got/1024**3:.2f}GB  平均 {speed:.1f}MB/s" + ("" if got == size else f"  !! 期望 {size}"))
    if got != size:
        raise RuntimeError(f"{rel} 大小不符 {got} != {size}")


def main() -> int:
    root = Path(sys.argv[1]).expanduser()
    repo = sys.argv[2]
    prefixes = sys.argv[3:]
    items = [i for i in list_repo(repo) if any(i["path"].startswith(p) for p in prefixes)]
    items.sort(key=lambda i: -i["size"])
    total = sum(i["size"] for i in items) / 1024**3
    log(f"待下载 {len(items)} 个文件，共 {total:.2f}GB（{FILES_INFLIGHT} 文件并发 × {PARTS} 段）")
    failed = []
    with cf.ThreadPoolExecutor(FILES_INFLIGHT) as ex:
        futs = {ex.submit(download_file, repo, it, root): it for it in items}
        for fut in cf.as_completed(futs):
            it = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                log(f"!! 失败 {it['path']}: {exc}")
                failed.append(it["path"])
    if failed:
        log("失败清单: " + ", ".join(failed))
        return 1
    log("全部完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())