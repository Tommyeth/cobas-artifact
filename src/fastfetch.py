"""Fast parallel fetch of ASI trace partitions: parse the zip central directory once,
then download each stored parquet member with parallel HTTP Range requests."""
from __future__ import annotations

import concurrent.futures as cf
import io
import ssl
import struct
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://tre-clusterdata.oss-cn-hangzhou.aliyuncs.com/cluster-trace-gpu-v2026/data/"
try:
    import certifi
    CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:  # noqa: BLE001
    CTX = ssl.create_default_context()


def http_range(url: str, start: int, end: int) -> bytes:
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=300, context=CTX) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
            raise IOError("short read")
        except Exception:  # noqa: BLE001
            if attempt == 7:
                raise
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError("unreachable")


class _CDReader(io.RawIOBase):
    """Minimal seekable reader used only to let zipfile parse the central directory."""

    def __init__(self, url):
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60, context=CTX) as r:
            self.size = int(r.headers["Content-Length"])
        self.url, self.pos, self.cache = url, 0, {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        blk = 1 << 20
        out = bytearray()
        p = self.pos
        while len(out) < n:
            i, off = divmod(p, blk)
            if i not in self.cache:
                self.cache[i] = http_range(self.url, i * blk, min((i + 1) * blk, self.size) - 1)
            piece = self.cache[i][off: off + n - len(out)]
            out += piece
            p += len(piece)
        b[:n] = out
        self.pos += n
        return n


def list_members(table: str, days: tuple[int, int], even_hours: bool = True):
    url = BASE + table + ".zip"
    zf = zipfile.ZipFile(io.BufferedReader(_CDReader(url), buffer_size=1 << 20))
    out = []
    for info in zf.infolist():
        if not info.filename.endswith(".parquet"):
            continue
        parts = dict(p.split("=") for p in info.filename.split("/") if "=" in p)
        day, hour = int(parts["day"]), int(parts["hour"])
        if days[0] <= day <= days[1] and (not even_hours or hour % 2 == 0):
            assert info.compress_type == zipfile.ZIP_STORED
            out.append((day, hour, info.header_offset, info.file_size))
    return url, sorted(out)


def fetch_member(url: str, header_offset: int, size: int, dest: Path, n_conn: int = 8) -> int:
    hdr = http_range(url, header_offset, header_offset + 29)
    name_len, extra_len = struct.unpack("<HH", hdr[26:30])
    start = header_offset + 30 + name_len + extra_len
    chunk = max(1 << 22, -(-size // n_conn))
    ranges = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
    with cf.ThreadPoolExecutor(n_conn) as ex:
        parts = list(ex.map(lambda r: http_range(url, start + r[0], start + r[1]), ranges))
    data = b"".join(parts)
    assert len(data) == size and data[:4] == b"PAR1" and data[-4:] == b"PAR1", "bad parquet bytes"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.rename(dest)
    return size


def fetch_window(root: Path, days: tuple[int, int], member_workers: int = 3, n_conn: int = 8):
    for table, sub in [("asi_opensource_server_hourly", "server"), ("asi_opensource_pod_hourly", "pod")]:
        url, members = list_members(table, days)
        t0, total = time.time(), 0
        todo = [(d, h, off, sz) for d, h, off, sz in members
                if not (root / sub / f"day={d}" / f"hour={h:02d}.parquet").exists()]
        print(f"[fetch] {sub} days {days}: {len(members)} partitions, {len(todo)} to fetch", flush=True)
        with cf.ThreadPoolExecutor(member_workers) as ex:
            futs = {ex.submit(fetch_member, url, off, sz, root / sub / f"day={d}" / f"hour={h:02d}.parquet", n_conn): (d, h)
                    for d, h, off, sz in todo}
            for i, f in enumerate(cf.as_completed(futs), 1):
                total += f.result()
                if i % 12 == 0 or i == len(todo):
                    dt = time.time() - t0
                    print(f"[fetch] {sub} {i}/{len(todo)} {total/1e9:.2f} GB {total/1e6/max(dt,1e-9):.1f} MB/s", flush=True)
