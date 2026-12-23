#!/usr/bin/env python3
"""Shorten observed Linux NFS lock stalls in T3. Optional, one helper per allocation."""
import errno
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import time

ROOT = Path.home() / ".t3"
STATE = ROOT / "userdata"
SHM = STATE / "statev2.sqlite-shm"


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def blocked(proc, target):
    """Match an x86-64 fcntl wait on this specific file, without reading its contents."""
    for task in (proc / "task").iterdir():
        try:
            if (task / "wchan").read_text().strip() != "nfs_iocounter_wait":
                continue
            call = (task / "syscall").read_text().split()
            if len(call) > 1 and call[0] == "72":
                fd = proc / "fd" / str(int(call[1], 16))
                if os.readlink(fd) == target:
                    return True
        except (FileNotFoundError, ProcessLookupError):
            continue
    return False


def watch(proc, shm, job):
    # A different process must own this descriptor. Closing it inside T3
    # could release T3's own POSIX locks. Never change SQLite data or locking.
    target = str(shm.resolve(strict=True))
    fd = os.open(shm, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise RuntimeError("Unexpected SQLite shared-memory file")
        log(f"Watching T3 pid {proc.name}, job {job}")
        count = 0
        while proc.exists():
            if blocked(proc, target):
                if not os.path.samestat(info, shm.stat()):
                    return
                os.fdatasync(fd)
                count += 1
                if count == 1 or count % 20 == 0:
                    log(f"Requested writeback during {count} NFS waits")
            time.sleep(0.2)
    finally:
        os.close(fd)


def servers(job, target):
    # The runtime record is published after startup migrations. Match the
    # already-open descriptor instead, so a blocked migration can recover too.
    found = subprocess.run(["pgrep", "-u", str(os.getuid()), "-x", "t3"],
                           stdout=subprocess.PIPE, text=True)
    if found.returncode not in (0, 1):
        found.check_returncode()
    for pid in found.stdout.split():
        proc = Path("/proc") / pid
        try:
            if not re.search(rf"/job_{job}(?:/|$)", (proc / "cgroup").read_text(), re.M):
                continue
            for fd in (proc / "fd").iterdir():
                try:
                    if os.readlink(fd) == target:
                        yield proc
                        break
                except FileNotFoundError:
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue


def serve():
    if os.uname().machine != "x86_64" or not re.fullmatch(r"glacier-[0-9]+", socket.gethostname().split(".")[0]):
        sys.exit("Only supported on x86-64 Glacier compute nodes")
    match = re.search(r"/job_([0-9]+)(?:/|$)", Path("/proc/self/cgroup").read_text(), re.M)
    if not match:
        sys.exit("No Slurm job found")
    job = match[1]
    fs = subprocess.check_output(["findmnt", "-T", str(ROOT.resolve()), "-n", "-o", "FSTYPE"], text=True)
    if fs.strip() not in ("nfs", "nfs4"):
        sys.exit("Skipping non-NFS storage")
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as lock:
        try:
            lock.bind(f"\0moriah-t3-nfs-{os.getuid()}-{job}")
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return
            raise
        log(f"Waiting for T3 in job {job}")
        target = str(SHM.resolve())
        while True:
            for proc in servers(job, target):
                try:
                    watch(proc, SHM, job)
                except (FileNotFoundError, ProcessLookupError):
                    pass
            time.sleep(2)


if __name__ == "__main__":
    serve()
