"""Host adapter for a supervised Nano session. No automatic launch or provider access."""

import hashlib
import json
import os
import shutil
import stat
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

MIB = 1 << 20
GIB = 1 << 30
CHUNK = 32 * MIB
OVERHEAD = 64 << 10
RESERVE = 75 * 60
RATE = 40 * MIB
NANO_CAP = 64 * GIB
OTHER_CAP = 8 * GIB
MIN_FREE = 90 * GIB
WINDOWS = ("untimed-checks", "review", "catch-up")
PLAN_SHA256 = "3f48f9eb3b696672da50b737485b655044a55705ba6571dc268469e5df7d0d0d"


def policy():
    # The original Mini controller still enforces its own 8 GiB cap. Reserve
    # all of that here even if Mini uses less. Neither pool can borrow.
    return dict(
        transfer_cap_bytes=NANO_CAP + OTHER_CAP,
        nano_cap_bytes=NANO_CAP,
        other_cap_bytes=OTHER_CAP,
        evidence_cap_bytes=8 * GIB,
        min_free_before_bytes=MIN_FREE,
        chunk_bytes=CHUNK,
        request_allowance_bytes=OVERHEAD,
        rate_limit_bytes_s=RATE,
        shutdown_reserve_s=RESERVE,
        windows=list(WINDOWS),
    )


def check_plan(raw, config):
    if hashlib.sha256(raw).hexdigest() != PLAN_SHA256:
        raise ValueError("Unrecognised Nano plan")
    plan = json.loads(raw)
    if hashlib.sha256(config).hexdigest() != plan["config_sha256"] or any(
        plan[k] != v for k, v in policy().items()
    ):
        raise ValueError("Changed Nano config or limits")
    return plan


def _append(path, **record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(utc=time.time(), **record)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _size(path):
    if path.is_symlink():
        raise ValueError("Unexpected link")
    if not path.exists():
        return 0
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected a private regular file")
    return info.st_size


def _release_pages(stream, length):
    # Best effort. Do not let a sequential 59 GiB copy displace Mini's hot
    # files. Advise only completed ranges on our own file, never global caches.
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(stream.fileno(), stream.tell() - length, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass  # Some filesystems do not implement cache hints.


@contextmanager
def _exclusive(path):
    # OS locks also release on a supervisor crash.
    if path.is_symlink():
        raise ValueError("Unexpected lock link")
    with path.open("ab") as handle:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class _HTTPS(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ValueError("Insecure download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _request(url, start, count, size, rate, check):
    end = start + count - 1
    headers = {"Accept-Encoding": "identity"}
    partial = count != size
    if partial:
        headers["Range"] = f"bytes={start}-{end}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.build_opener(_HTTPS).open(req, timeout=10) as response:
        h = response.headers
        if (
            response.status != (206 if partial else 200)
            or (partial and h.get("Content-Range") != f"bytes {start}-{end}/{size}")
            or h.get("Content-Length") not in (None, str(count))
            or h.get("Content-Encoding", "identity") != "identity"
        ):
            raise ValueError("Unexpected range response")
        data = bytearray()
        started = time.monotonic()
        while len(data) < count:
            check()
            block = response.read(min(MIB, count - len(data)))
            if not block:
                raise ValueError("Short range")
            data.extend(block)
            time.sleep(max(0, started + len(data) / rate - time.monotonic()))
        if h.get("Content-Length") is None and response.read(1):
            raise ValueError("Oversized range")
        return data


class Transfer:
    """Create once under the parent lock. Only an explicit window starts a worker.

    The supervisor supplies an admitted run, a dedicated persistent store, the
    session end, an earlier staging cutoff and a thread-safe health/authority
    callback. The worker has no provider, container or GPU operations.
    """

    def __init__(self, run, store, *, end, cutoff, protect, rate=RATE, kit=None):
        kit = Path(__file__).parent if kit is None else Path(kit)
        self.config = (kit / "config.json").read_bytes()
        self.plan = check_plan((kit / "nano-plan.json").read_bytes(), self.config)
        if (
            type(end) is not int
            or type(cutoff) is not int
            or cutoff > end - RESERVE
            or type(rate) is not int
            or not MIB <= rate <= RATE
        ):
            raise ValueError("Invalid Nano cutoff or rate")
        if Path(store).is_symlink():
            raise ValueError("Unexpected storage link")
        self.run, self.store = Path(run).resolve(strict=True), Path(store).resolve()
        if self.store.is_relative_to(self.run) or self.run.is_relative_to(self.store):
            raise ValueError("Keep model files outside evidence")
        self.rate, self.cutoff, self.protect = rate, cutoff, protect
        self.model = self.store / "model"
        self.ledger = self.run / "nano-transfers.jsonl"
        self.log = self.run / "nano-windows.jsonl"
        self.used = self.received = 0
        self.ready = self.active = False
        self.failure = None
        self._steps = self._stage()
        self._guard = threading.Lock()

    def _check(self):
        if time.time() >= self.cutoff or (self.run / "halt").exists():
            raise TimeoutError("Nano staging stopped")

    def _admit(self):
        self._check()
        if self.protect() is not True:
            raise PermissionError("Nano staging not admitted")
        self._check()

    def _space(self):
        if shutil.disk_usage(self.store).free < MIN_FREE - self.received:
            raise ValueError("Insufficient free space for remaining checkpoint and reserves")

    def _reserve(self, name, start, count):
        charge = count + OVERHEAD
        if self.used + charge > NANO_CAP:
            raise ValueError("Nano transfer allowance exhausted")
        _append(self.ledger, file=name, offset=start, count=count, bytes=charge)
        self.used += charge

    def _stage(self):
        if self.model.is_symlink() or (self.run / "nano-ready.jsonl").exists():
            raise ValueError("Unexpected model link or stale receipt")
        self.model.mkdir(mode=0o700, exist_ok=True)
        # One ledger per admitted session. An interrupted worker cannot reset it.
        self.ledger.touch(mode=0o600, exist_ok=False)
        files = self.plan["files"]
        if {p.name for p in self.model.iterdir()} - set(files) - {"config.json"}:
            raise ValueError("Unexpected model files")
        base = f"https://huggingface.co/{self.plan['model']}/resolve/{self.plan['revision']}/"
        todo = []
        for name, meta in files.items():
            dest, part = self.model / name, self.store / (name + ".part")
            final_size, offset = _size(dest), _size(part)
            if dest.exists() and (final_size != meta["size"] or part.exists()):
                raise ValueError("Invalid or duplicate completed file")
            if offset > meta["size"]:
                raise ValueError("Oversized partial file")
            self.received += final_size + offset
            todo.append((name, meta, dest, part, offset))
        self._space()
        for name, meta, dest, part, offset in todo:
            size = meta["size"]
            journal = self.store / (name + ".progress")
            if dest.exists():
                yield from self._verify(dest, meta)
                continue
            # Authenticate persisted partials before requesting a suffix. Keep
            # the running hash between windows so a short pause costs no rescan.
            prefix = hashlib.sha256()
            if offset:
                if not _size(journal):
                    raise ValueError("Missing resume receipt")
                last = json.loads(journal.read_text(encoding="utf-8").splitlines()[-1])
                with part.open("rb") as stream:
                    while block := stream.read(CHUNK):
                        prefix.update(block)
                        _release_pages(stream, len(block))
                        yield
                if last["size"] != offset or last["sha256"] != prefix.hexdigest():
                    raise ValueError("Damaged Nano partial")
            elif journal.exists() or journal.is_symlink():
                raise ValueError("Orphaned progress receipt")
            while offset < size:
                self._admit()
                self._space()
                count = min(CHUNK, size - offset)
                self._reserve(name, offset, count)
                body = _request(base + name, offset, count, size, self.rate, self._check)
                self._check()
                if len(body) != count or _size(part) != offset:
                    raise ValueError("Changed Nano range")
                with part.open("ab" if offset else "xb") as stream:
                    stream.write(body)
                    stream.flush()
                    os.fsync(stream.fileno())
                    _release_pages(stream, count)
                prefix.update(body)
                del body
                offset += count
                self.received += count
                _append(journal, size=offset, sha256=prefix.hexdigest())
                yield
            yield from self._verify(part, meta)
            if dest.exists():
                raise ValueError("Refusing to overwrite model file")
            part.rename(dest)
        cfg = self.model / "config.json"
        if cfg.exists() or cfg.is_symlink():
            if _size(cfg) != len(self.config) or cfg.read_bytes() != self.config:
                raise ValueError("Changed plugin config")
        else:
            with cfg.open("xb") as stream:
                stream.write(self.config)
                stream.flush()
                os.fsync(stream.fileno())
        self._admit()
        self._space()
        if self.received != self.plan["payload_bytes"]:
            raise ValueError("Incomplete Nano checkpoint")
        _append(
            self.run / "nano-ready.jsonl",
            plan=PLAN_SHA256,
            payload_bytes=self.received,
            charged_bytes=self.used,
            revision=self.plan["revision"],
        )
        self.ready = True

    @staticmethod
    def _verify(path, meta):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(CHUNK):
                h.update(block)
                _release_pages(stream, len(block))
                yield
        if _size(path) != meta["size"] or h.hexdigest() != meta["sha256"]:
            raise ValueError("Nano file digest mismatch")

    def _work(self, stop):
        try:
            if hasattr(os, "setpriority"):
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
            last = time.monotonic()
            while not stop.is_set():
                self._check()
                if time.monotonic() - last >= 5:
                    self._admit()
                    last = time.monotonic()
                if next(self._steps, False) is False:
                    break
        except Exception as exc:
            # Never copy a signed redirect URL or provider error into evidence.
            self.failure = type(exc).__name__

    @contextmanager
    def window(self, phase):
        """Join and flush on exit, even if the untimed Mini check raises."""
        if phase not in WINDOWS or self.failure or self.ready or not self._guard.acquire(False):
            raise ValueError("Invalid Nano transfer window")
        try:
            self._admit()
            self.store.mkdir(mode=0o700, exist_ok=True)
            with _exclusive(self.store / "nano.lock"):
                stop = threading.Event()
                worker = threading.Thread(target=self._work, args=(stop,), name="nano-host")
                _append(self.log, phase=phase, event="start", received=self.received)
                worker.start()
                self.active = True
                try:
                    yield worker
                finally:
                    stop.set()
                    worker.join()
                    self.active = False
                    _append(
                        self.log,
                        phase=phase,
                        event="idle",
                        received=self.received,
                        charged=self.used,
                        ready=self.ready,
                        failure=self.failure,
                    )
        finally:
            self._guard.release()
