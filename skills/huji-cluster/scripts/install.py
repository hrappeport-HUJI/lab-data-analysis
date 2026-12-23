#!/usr/bin/env python3
"""Install selected HUJI SSH aliases and launcher locally. No login or job."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("username", help="HUJI CS username")
parser.add_argument("--access", choices=("moriah", "phoenix", "both"), required=True)
parser.add_argument("--clients", nargs="+", choices=("codex", "claude", "t3"),
                    required=True, help="one or more clients, including a provider when using T3")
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
scripts = Path(__file__).parent
choices = ["phoenix", "moriah"] if args.access == "both" else [args.access]
clients = sorted(set(args.clients))
t3 = "t3" in clients
if clients == ["t3"]:
    parser.error("Include the provider for T3, e.g. --clients t3 codex or --clients t3 claude")
alias = "huji-node"
if t3:
    alias = "huji-t3" if args.access == "both" else args.access + "-t3"
node = ssh / (alias + "-node")
jump = None if args.direct else "huji-bava"
hosts = {}
if jump:
    hosts[jump] = "bava.cs.huji.ac.il"
if "moriah" in choices:
    hosts["moriah"] = "moriah-gw.cs.huji.ac.il"
if "phoenix" in choices:
    hosts["phoenix-t3-gw" if t3 else "huji-phoenix"] = "phoenix-gw"
hosts[alias] = alias + ".invalid"

settings = dict(access=args.access, clients=clients, alias=alias)
files = {home / "bin/huji": (scripts / "huji").read_bytes(),
         ssh / "huji-cluster.json": (json.dumps(settings) + "\n").encode()}
if t3:
    files[home / "bin/huji-t3"] = (scripts / "huji-t3").read_bytes()
    if "moriah" in choices:
        files[home / "bin/moriah-t3"] = (scripts / "moriah-t3").read_bytes()
for path, data in files.items():
    if path.is_symlink() or (path.exists() and path.read_bytes() != data):
        parser.error(f"Inspect existing {path} before updating. No files changed.")
if config.is_symlink() or node.is_symlink():
    parser.error("Inspect SSH symlinks and merge manually.")

block = "# HUJI cluster launcher\n"
for name, host in hosts.items():
    block += f"Host {name}\n"
    if name == alias:
        block += f"    Include ~/.ssh/{node.name}\n"
    block += f"    HostName {host}\n"
    if jump and name != jump:
        block += f"    ProxyJump {jump}\n"
block += f"""Host {' '.join(hosts)}
    User {args.username}
    ControlMaster auto
    ControlPath ~/.ssh/huji-%C
    ControlPersist 10m
    ServerAliveInterval 60
    ServerAliveCountMax 3
"""
old = config.read_text() if config.exists() else ""
if block not in old:
    aliases = {word.lower() for line in re.findall(r"(?im)^\s*host\s+(.+)$", old)
               for word in line.split()}
    if node.exists() or aliases.intersection(hosts) or "# HUJI cluster launcher" in old or "# HUJI clusters for T3 Code" in old:
        parser.error("Existing HUJI SSH configuration. Inspect and merge manually.")
if node.exists():
    match = re.fullmatch(r"# HUJI (phoenix|moriah) [0-9]+\nHostName ([a-z0-9.-]+)\n", node.read_text())
    if not match or match[1] not in choices or not (
            match[2] == hosts[alias] or re.fullmatch(r"[a-z][a-z0-9-]*-[0-9]+\.cs\.huji\.ac\.il", match[2])):
        parser.error(f"Inspect unexpected settings in {node}")
    hosts[alias] = match[2]

ssh.mkdir(mode=0o700, exist_ok=True)
candidate = old if block in old else old + "\n" + block
# Catch broad Host * settings that would silently override a later entry.
with tempfile.NamedTemporaryFile(mode="w", dir=ssh) as preview:
    preview.write(candidate.replace("~/.ssh/", str(ssh) + "/"))
    preview.flush()
    for name, expected in hosts.items():
        check = sp.check_output(["ssh", "-G", "-T", "-F", preview.name, name],
                                stdin=sp.DEVNULL, text=True)
        values = dict(line.split(" ", 1) for line in check.splitlines() if " " in line)
        if (values.get("user") != args.username or values.get("hostname") != expected
                or values.get("proxyjump") != (None if name == jump else jump)
                or values.get("controlmaster") != "auto"
                or not values.get("controlpath", "").startswith(str(ssh / "huji-"))
                or values.get("controlpersist") != "600"):
            parser.error(f"Conflicting SSH settings for {name}. Merge manually.")
(home / "bin").mkdir(exist_ok=True)
for path, data in files.items():
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    path.chmod(0o700 if path.parent == home / "bin" else 0o600)
if block not in old:
    with config.open("a") as f:
        f.write("\n" + block)
print(f"Compute SSH alias: {alias}")
print("Open a setup shell with ~/bin/huji " + choices[0])
print("On the allocated node, prepare storage for: " + " ".join(clients))
if t3:
    print("Manual T3 actions:")
    print(json.dumps([dict(id=f"start-{cluster}", name=f"Start {cluster.title()}",
                           command=f'"$HOME/bin/huji" {cluster}', icon="play",
                           runOnWorktreeCreate=False, runOnSettle=False, stopOnSettle=False)
                      for cluster in choices], indent=2))
