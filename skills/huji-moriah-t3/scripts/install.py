#!/usr/bin/env python3
"""Install the local launcher and scoped OpenSSH aliases. No login or Slurm job."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("username", help="HUJI CS username")
parser.add_argument("--direct", action="store_true", help="skip Bava on campus or VPN")
args = parser.parse_args()
if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.username):
    parser.error("Give just the HUJI CS username")
for cmd in ("ssh", "ssh-keygen", "python3"):
    if not shutil.which(cmd):
        parser.error(f"Missing {cmd}")

os.umask(0o077)
home = Path.home()
ssh = home / ".ssh"
config = ssh / "config"
target = home / "bin" / "moriah-t3"
source = Path(__file__).with_name("moriah-t3")
node = ssh / "moriah-t3-node"
if target.is_symlink() or (target.exists() and target.read_bytes() != source.read_bytes()):
    parser.error(f"Inspect the existing launcher at {target} before updating")
if config.is_symlink():
    parser.error("SSH config is a symlink. Inspect its target and merge the aliases manually.")
jump = "" if args.direct else "    ProxyJump moriah-bava\n"
hosts = "moriah moriah-t3" if args.direct else "moriah moriah-t3 moriah-bava"
proxy = "" if args.direct else """Host moriah-bava
    HostName bava.cs.huji.ac.il

"""
block = f"""# HUJI Moriah for T3 Code
{proxy}Host moriah
    HostName moriah-gw.cs.huji.ac.il
{jump}
Host moriah-t3
    Include ~/.ssh/moriah-t3-node
    HostName moriah-t3.invalid
{jump}
Host {hosts}
    User {args.username}
    ControlMaster auto
    ControlPath ~/.ssh/moriah-%C
    ControlPersist 10m
    ServerAliveInterval 60
    ServerAliveCountMax 3
"""
old = config.read_text() if config.exists() else ""
if block not in old:
    if node.exists() or node.is_symlink() or re.search(
        r"(?im)^\s*host\s+.*\bmoriah\b", old
    ):
        parser.error("Moriah SSH settings already exist. Inspect them before merging.")
    ssh.mkdir(mode=0o700, exist_ok=True)

compute = "moriah-t3.invalid"
if node.is_symlink():
    parser.error(f"Inspect the symlink at {node} before continuing")
if node.exists():
    match = re.fullmatch(r"HostName (glacier-[0-9]+[.]cs[.]huji[.]ac[.]il)", node.read_text().strip())
    if not match:
        parser.error(f"Inspect unexpected node settings at {node}")
    compute = match[1]
candidate = old if block in old else old + "\n" + block
# An earlier Host * can silently override later entries. Test what ssh will use.
with tempfile.NamedTemporaryFile(mode="w", dir=ssh) as preview:
    preview.write(candidate.replace("~/.ssh/", str(ssh) + "/"))
    preview.flush()
    for alias in hosts.split():
        check = sp.check_output(["ssh", "-G", "-T", "-F", preview.name, alias],
                                stdin=sp.DEVNULL, text=True)
        values = dict(line.split(" ", 1) for line in check.splitlines() if " " in line)
        expected = {"moriah": "moriah-gw.cs.huji.ac.il", "moriah-bava": "bava.cs.huji.ac.il",
                    "moriah-t3": compute}[alias]
        expected_jump = None if args.direct or alias == "moriah-bava" else "moriah-bava"
        if (values.get("user") != args.username or values.get("hostname") != expected
                or values.get("proxyjump") != expected_jump
                or values.get("controlmaster") != "auto"
                or not values.get("controlpath", "").startswith(str(ssh / "moriah-"))
                or values.get("controlpersist") != "600"):
            parser.error(f"Conflicting SSH settings for {alias}. Merge manually.")
if block not in old:
    with config.open("a") as f:
        f.write("\n" + block)
target.parent.mkdir(exist_ok=True)
if not target.exists():
    with target.open("xb") as f:
        f.write(source.read_bytes())
target.chmod(0o700)
print(f"Ready: {target}. Check access with ssh moriah before your first allocation.")
