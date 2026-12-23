---
name: huji-moriah-t3
description: Set up, reconnect or troubleshoot T3 Code on HUJI’s Moriah Slurm cluster from macOS or Linux. Covers the Start Moriah action, SSH and OTP, private storage, Codex, slow startup, SQLite stalls and sharing a T3 project across environments without merging unrelated projects.
---

# HUJI Moriah in T3 Code

**Already set up?** After an allocation expires, use the same SSH environment again.

1. Open a thread on **your computer**. In a shared project, check the thread's environment first. A cluster-only project goes offline with its node.
2. Choose **Start Moriah** in the thread details panel or command palette. Complete the SSH prompts in the integrated terminal. Wait for the Glacier shell prompt and keep that terminal open. You can hide the panel.
3. Reconnect **HUJI Moriah** in T3. Resume a cluster thread or choose **HUJI Moriah** as the environment for a new thread. Your local thread stays local.

**First time?** Give your agent this folder and ask it to “Set up T3 for Moriah and add Start Moriah to my local project.” For manual installation, run the commands below from the extracted skill folder on your own computer, except where marked. Replace words in angle brackets with your values.

## 1. Check access and choose a local project

Use T3 Code desktop, Python 3.9+ and OpenSSH on macOS or Linux. You need an active [HURCS account and OTP](https://ai.huji.ac.il/en/skills/moriah-cluster/), a funded lab and a personal lab directory. If an agent is helping, find the local project by workspace path, check existing aliases and installed helpers, then ask only for missing details. Never collect passwords, OTPs, login URLs or pairing codes in chat. Let the user type directly in SSH or the provider sign-in flow.

Run locally with the user's HUJI **CS** username. The default installer adds three SSH aliases and a launcher. It does not log in or submit a job.

```sh
python3 scripts/install.py <cs-username>
ssh moriah
```

The default goes through Bava. Use `--direct` for an installation used only on campus or the HUJI VPN. Verify unfamiliar host fingerprints with HUJI. The session uses OpenSSH ControlMaster, so local processes running as this user can reuse it until ten minutes after the last client disconnects. No permanent key is needed. If settings already exist, inspect `ssh -G moriah`, `ssh -G moriah-t3` and `~/bin/moriah-t3 --help` before merging. Keep unrelated settings and keys intact. The compute alias points at an invalid host until the first allocation.

**On the gateway**, check the default billing account, current jobs and the user's personal lab path.

```sh
. /etc/profile.d/huji-lmod.sh
sacctmgr -nP show user "$USER" format=User,DefaultAccount
squeue --me -o '%i %j %P %T %L %N'
sinfo -p glacier -o '%P %c %m %l'
```

Confirm the lab directory, usually `/sci/labs/<PI>/<cs-username>`. Some accounts use a different path. Resolve unexpected billing accounts before proceeding. Exit the gateway shell. Keep installations, T3 and data processing on allocated compute nodes.

## 2. Add Start Moriah and reserve a node

In **Settings → Projects**, select the project and the checkout on your own computer. Under **Actions**, add a manual Play action called **Start Moriah**. Use this command.

```sh
"$HOME/bin/moriah-t3"
```

Agents with T3 project tools can use `t3_project_list`, then `t3_project_read` and `t3_project_update`. Append the following entry to the existing scripts array only if missing. Preserve other actions and settings, resolve conflicting IDs and read back to verify. Do not enable automatic triggers or run this through an SSH reconnect hook. Repeated background retries could reserve billed nodes.

```json
{"id": "start-moriah", "name": "Start Moriah", "command": "\"$HOME/bin/moriah-t3\"", "icon": "play", "runOnWorktreeCreate": false, "runOnSettle": false, "stopOnSettle": false}
```

**Before starting**, explain that a new job uses the default Slurm account for up to one hour, 2 CPUs, 8 GB RAM, no GPU. At the [published Glacier example rate](https://wiki.rcs.huji.ac.il/hurcs/accounts/billing) that is about $0.016 for the hour. Check current pricing and limits before quoting. An agent should obtain approval for a billed allocation or let the user launch the action. Testing installation with `--help` is free.

Click **Start Moriah** or run `~/bin/moriah-t3`. It reuses a single running Glacier job named `moriah-t3` or `t3-setup` or requests one with `salloc -p glacier -c 2 --mem=8G -t 01:00:00 -J moriah-t3`. For another existing single-node Glacier job, use `~/bin/moriah-t3 JOB_ID` instead. A pending job needs time in the queue. Avoid starting a second request.

The launcher retrieves the node's public host key through Slurm, checks it against known hosts, updates the alias and opens SSH. Address key mismatches with HUJI before continuing. At the node prompt, check `hostname -f` and `grep slurm /proc/self/cgroup` against the job and node. Leave that session open. Exiting it releases a job it created. An attached job stays under its original owner's control.

## 3. Prepare storage and the provider once

From **another local terminal**, while the node session is active, run the following. Choose your own persistent directory inside lab storage. If your lab folder is group-writable, create a private subfolder with mode 700 first. Use a path without spaces or shell metacharacters.

```sh
ssh moriah-t3 'bash -s -- /sci/labs/<PI>/<cs-username>' < scripts/prepare.sh
ssh moriah-t3 'sh -lc "command -v codex && codex login status"'
```

The script creates private `.t3` and `.codex` directories in lab storage and links them from home. It stops on conflicting files. Inspect any previous setup and plan a backup before migrating it. If home refuses writes, check quota and cache sizes on the node. A full home can block login even with lab storage available. Ask before deleting anything. Keep persistent data off node-local temporary storage. Use only one active T3 server per data directory. Network filesystems can delay SQLite writes.

For Codex, use the node's existing CLI if available. If missing, install the [official CLI](https://developers.openai.com/codex/cli/) in private lab storage on the node and verify it appears on the noninteractive login PATH. To sign in from the local computer, run this in another local terminal and open the displayed link privately.

```sh
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:1455:127.0.0.1:1455 moriah-t3 codex login
ssh -O cancel -L 127.0.0.1:1455:127.0.0.1:1455 moriah-t3
ssh moriah-t3 'codex login status'
```

Cancel only the forward just created, after sign-in completes. If the port is occupied, use `codex login --device-auth` on the node where supported. Other providers have their own login flows. Keep credentials on the intended account.

## 4. Connect and check the first turn

In [T3 desktop](https://t3.codes/docs/remote-access) choose **Settings → Environments → Add environment → SSH**, enter only `moriah-t3`, and connect. Rename it **HUJI Moriah**. Add your personal project folder on lab storage. Use the same alias after every allocation, even when the node changes. A separate agent-to-agent link is optional.

**Want one sidebar entry for both machines?** Follow [Share a project across environments](references/shared-projects.md) before changing Git settings. T3 can group checkouts with the same Git remote. Grouping does not transfer files, install actions on the other host or move running threads. Check nested T3 projects first, even if Git ignores their contents.

Start one short thread with the user's consent. Ask it to report `hostname`, the Slurm cgroup from `/proc/self/cgroup` and `pwd`. Confirm an answer arrives in T3 and matches the node and project. An HTTP health check and provider login alone cannot verify a turn. If the user only requested setup, report exactly which checks passed and leave the first prompt to them.

## If something stalls

- **Start Moriah is missing.** Check the environment and path of the current thread. Open a local thread in the project where the action was installed. If necessary, run `~/bin/moriah-t3` on your own computer. Keep the action local so it works while the cluster is offline.
- **Another project appeared under this one.** In **Settings → Projects → [grouped project] → Checkouts**, expand the environment if needed. Set **Keep separate** only on the unrelated folder's path. Leave the intended pair grouped. [Verify the result](references/shared-projects.md#verify-the-sidebar).
- **Home is full.** On the node check `quota -s`, `du -sh ~/.cache/pip` and `python3 -m pip cache info`. Confirm the cache path belongs to the user. With explicit permission, run `python3 -m pip cache purge`, recheck space and retry the write. This removes cached downloads and wheels. Leave installed packages, other caches and T3 state alone.
- **SSH fails.** Check `ssh -O check moriah`, `ssh -O check moriah-t3` and the allocation in `squeue --me`. Reconnect the launcher before retrying T3. Check VPN versus Bava, OTP and password prompts. A stale node name alone does not grant access.
- **Runtime download timed out.** Let the desktop attempt stop. On Linux x64 Glacier with a stable desktop release, run `bash scripts/retry-runtime.sh <desktop-version>` locally, e.g. `0.1.17`. It downloads the matching official release on your computer, checks its published SHA-256 before and after transfer, tests the executable and leaves existing installations alone. Retry the same SSH entry. If T3 changes the release layout, follow its current installer.
- **Starting Codex takes minutes.** Check provider login, then compare event times in `~/.t3/userdata/logs/provider/` with COMMIT durations in `~/.t3/userdata/logs/server.trace.ndjson` on the node. Read timing and status only. Logs may contain private content. Distinguish a delayed UI from a failed turn before sending again. Never copy an open SQLite database or discard its WAL. If delays recur, discuss a durable storage plan before relocating state.
- **Session ended.** Click the local action again. To end early, exit the shell that owns the allocation and verify with `squeue --me`. If needed, cancel only your own confirmed job using `scancel JOB_ID`. Close idle shared connections with `ssh -O exit moriah-t3`, then `ssh -O exit moriah` and `ssh -O exit moriah-bava` when no other client needs them.

See [HUJI's remote IDE workflow](https://wiki.rcs.huji.ac.il/en/hurcs/guides/vscode-remote) and [T3 project actions](https://t3.codes/docs/t3-json) for setup details.

## Optional workaround for repeated 30-second database stalls

On x86-64 Glacier, we observed T3 waiting for Linux NFS writeback while locking `statev2.sqlite-shm`. Several waits can add up to minutes on **Starting Codex**. Check the T3 trace for repeated multi-second COMMIT or BEGIN events. Use a second terminal with `ssh moriah-t3` to observe the node while the affected thread is waiting. A new agent on the same server may be waiting on the same database. During a stall, run the following **on the node**.

```sh
pid=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.t3/userdata/server-runtime.json")))["pid"])')
ps -T -p "$pid" -o tid,stat,comm,wchan:28
```

If a worker repeatedly shows `nfs_iocounter_wait`, the optional helper may help. It asks Linux to flush pending writes only when it sees T3 blocked in that wait while locking the exact shared-memory file. It uses a separate process with a read-only descriptor. It does not modify SQLite settings or move data. It requires visibility into the user's own Linux process status. Install once from the **local** skill directory after preparing private storage. This command refuses to replace an existing helper.

```sh
ssh moriah-t3 'umask 077; test -L ~/.t3 && test -d ~/.t3/userdata && set -C && cat > ~/.t3/moriah-nfs-wait.py' < scripts/nfs_wait.py
```

The next interactive **Start Moriah** session starts it automatically. To start it now, run the following inside the existing node shell.

```sh
nohup nice -n 10 python3 -I ~/.t3/moriah-nfs-wait.py >> ~/.t3/moriah-nfs-wait.log 2>&1 </dev/null &
tail ~/.t3/moriah-nfs-wait.log
```

The helper waits for T3 and exits with the Slurm job. A second launch in the same job exits immediately. Verify that the log shows the expected server PID and job. Compare subsequent turn times and trace durations. To disable it for future allocations, remove only the helper you installed after confirming the user wants it removed. This is a latency workaround. [SQLite warns against WAL on network filesystems](https://www.sqlite.org/wal.html). Keep one server on one node, preserve backups, and never assume a live database is safe to copy.
