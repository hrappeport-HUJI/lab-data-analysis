---
name: huji-cluster
description: Set up or troubleshoot HUJI Phoenix and Moriah compute sessions from macOS or Linux for Codex, Claude Code (CC), T3 Code, or a combination. Covers SSH, Slurm interactive allocations, terminal launchers, desktop connections and persistent agent storage.
---

# HUJI Cluster

**First setup.** Ask these two questions together, skipping anything the user already specified.

1. Which HUJI clusters can you use — Moriah only, Phoenix only, or both?
2. Which tools do you use — Codex, Claude Code, T3 Code, or a combination? For Codex and Claude Code, include terminal or desktop. For T3, include the provider you use inside it.

Use only the selected clusters and clients. Most people have one cluster. A CS login or visible folder alone does not establish dual access. Never ask for passwords, one-time codes, pairing tokens or private sign-in links in chat. Let the user enter them directly in their own terminal or browser.

**Already set up?** Run the matching command locally, for example `huji phoenix codex` or `huji moriah claude`. For desktop use `huji phoenix` or `huji moriah`, leave that shell open and reconnect the saved SSH alias. A T3 user can click the local Start button instead. If `huji` is outside PATH, use `"$HOME/bin/huji"`. See [switching and cleanup](#switching-and-cleanup).

## Install the skill on the local computer

If the agent is already running this skill, skip this step. Otherwise put the complete `huji-cluster` folder, including scripts and references, in the appropriate personal skills directory. For both clients, link both locations to one copy. Keep existing folders intact.

- [Codex](https://developers.openai.com/codex/skills) — `~/.agents/skills/huji-cluster/SKILL.md`. Invoke with `$huji-cluster`.
- [Claude Code](https://code.claude.com/docs/en/skills) — `~/.claude/skills/huji-cluster/SKILL.md`. Invoke with `/huji-cluster`.
- T3 — use the local provider's skill location or give the local agent this folder.

The setup steps below run **locally from the skill directory** unless labeled otherwise. The helpers need Python 3.9+, Bash and OpenSSH on the local computer and Python 3 on the Linux compute node.

## 1. Install the launcher

Replace `USERNAME` with the HUJI CS login. Choose one access value (`moriah`, `phoenix`, `both`) and list all selected clients. Run one command, adapting these examples.

```sh
python3 scripts/install.py USERNAME --access phoenix --clients codex
python3 scripts/install.py USERNAME --access moriah --clients claude
python3 scripts/install.py USERNAME --access both --clients codex claude
python3 scripts/install.py USERNAME --access both --clients t3 codex
```

Always supply `--clients`. Use `--clients t3 claude` for T3 with Claude Code, or `--clients codex t3 claude` to include native Codex as well. The installer writes scoped SSH settings, a private local configuration and `~/bin/huji`. It does not log in or submit jobs. Only T3 users get T3 action entries. Use `~/bin/huji --help` for a free check. Add `~/bin` to the local PATH if desired.

The installer prints the **compute alias**. Native users get `huji-node`. T3 users get `moriah-t3`, `phoenix-t3` or `huji-t3` for both. Use that same alias with every selected app. It is intentionally inactive until a node is assigned.

By default SSH goes through Bava. Use `--direct` only when campus or VPN DNS and network access support the gateway and compute names directly. Verify unfamiliar host fingerprints with HUJI. OpenSSH ControlMaster lets local processes running as this user reuse a connection until ten minutes after the last client disconnects.

**Existing setup.** Inspect the installed helper's `--help`, `ssh -G ALIAS`, project actions and storage links first. Working older T3 launchers can still open a shell for the provider CLIs. They may use `moriah-t3` even for both clusters. The installer stops on conflicts. For upgrades compare a staged installation in a temporary home, back up existing helpers, preserve customized accounts, aliases and unrelated settings, and merge deliberately. Never overwrite a live setup just to rename it.

## 2. Check access and reserve a shell

Check each selected gateway separately. Use it for scheduling and light checks only.

| Cluster | Local login | Usual personal storage | Launcher request |
|---|---|---|---|
| Moriah | `ssh moriah` | `/sci/labs/PI/USERNAME` | Glacier, 1 billed hour |
| Phoenix | `ssh huji-phoenix` (with T3, `ssh phoenix-t3-gw`) | `/cs/labs/PI/USERNAME` | Interactive, 2 hours of shared lab capacity |

**On the gateway**, check the default account, active jobs and personal storage. For Moriah initialize `. /etc/profile.d/huji-lmod.sh` if needed. For Phoenix use `bash -l` if Slurm is missing.

```sh
sacctmgr -nP show user "$USER" format=User,DefaultAccount
squeue --me -o '%i %j %P %T %L %N'
echo "$HOME"
```

- Moriah — check `sinfo -p glacier`, [HURCS access](https://ai.huji.ac.il/en/skills/moriah-cluster/) and [current charges](https://wiki.rcs.huji.ac.il/hurcs/accounts/billing).
- Phoenix — check `sinfo -p interactive`, `slimits`, [CS access](https://wiki.cs.huji.ac.il/en/wiki/Connecting_Remotely), [Slurm](https://wiki.cs.huji.ac.il/en/wiki/Slurm) and [lab limits](https://wiki.cs.huji.ac.il/en/wiki/Phoenix_cluster_policy).

Confirm the default account and lab path, then exit the gateway. Each new session requests **2 CPUs, 8 GB RAM, no GPU**. Before submitting, show the account, cluster, resources, duration and expected charges. Obtain explicit approval for a new allocation or let the user launch it. Never allocate from a startup or reconnect hook.

**Locally**, run `~/bin/huji phoenix` or `~/bin/huji moriah`. With both, start on Phoenix. Without arguments the launcher picks the only cluster or Phoenix for both. It reuses a single running launcher job and stops on conflicts or pending jobs. To attach to an existing suitable single-node job, use e.g. `~/bin/huji phoenix --job JOB_ID`. Wait through queueing without requesting duplicates.

The launcher checks the node key through Slurm, updates the compute alias and opens SSH. Stop on key mismatch. At the **compute prompt**, match `hostname -s` and `grep slurm /proc/self/cgroup` to the job and node. Keep this shell open through setup.

## 3. Prepare only the selected storage

Use an existing writable, persistent lab directory owned by the user. If the personal folder is group-writable, first create a private subdirectory with mode 700. Keep project files separate from private agent state. For both clusters choose paths accessible from both compute nodes. Check for existing home links, nonstandard `CODEX_HOME` or `CLAUDE_CONFIG_DIR` before proceeding. Reuse an intentional custom setup only after verifying the actual client paths and adapting the binding checks.

From a **second local terminal** set `node` to the printed compute alias. Replace the lab path and client names with the user's values. This example is for native Claude Code only.

```sh
node=huji-node
lab=/ABSOLUTE/PRIVATE/LAB/PATH
ssh "$node" "bash -s -- $lab claude" < scripts/prepare.sh
```

Use an absolute lab path without spaces or shell metacharacters. Pass the same client names as `--clients` after the lab path, e.g. `$lab t3 codex`. The script links only the selected `~/.claude`, `~/.codex` and/or `~/.t3` to private directories in lab storage. Stop on conflicts and inspect existing data before planning any migration. Never copy a live database, replace credentials or delete existing files as part of setup.

## 4. Configure and verify the selected tools

Read only the relevant instructions. For T3, set up its selected provider first.

- [Codex terminal and desktop](references/codex.md)
- [Claude Code terminal and Claude Desktop](references/claude.md)
- [T3 Code actions and remote environment](references/t3.md)

Choose an existing remote project folder the user can write to. After client setup, while the first compute terminal is still open, run this **locally** with the actual remote path.

```sh
~/bin/huji --bind "/absolute/remote/project"
```

This saves paths and inode numbers for the workspace and selected client directories in `~/.ssh/huji-workspace.json`. T3 users must have connected T3 once so its environment ID exists. Native users need no T3 server, runtime, data directory or environment ID. Binding is required for direct CLI launches and for switching clusters. A single-cluster shell or desktop connection can work without it.

With permission ask the selected agent to report `hostname`, `pwd` and `grep slurm /proc/self/cgroup`. Confirm the reply reaches the requested interface and matches the job and project. Report which clients and clusters were tested. A server health check alone cannot verify an agent turn.

## Optional desktop shortcuts

For users who want a double-click launcher, offer one local shortcut per selected cluster. On macOS save this example as a new executable `Start Phoenix.command` file. For Moriah change the name and argument to `moriah` and label the shortcut as billed. On Linux use a terminal launcher with the absolute path to the installed `huji` command and the cluster argument. Leave startup and automatic reconnect triggers off.

```sh
#!/bin/sh
exec "$HOME/bin/huji" phoenix
```

## Switching and cleanup

- **Terminal.** After binding, `huji phoenix codex` or `huji moriah claude` opens the chosen terminal agent in the saved project. Use only configured combinations. For another client during the same allocation, open a second terminal with `ssh COMPUTE_ALIAS`, change to the project and run the agent there.
- **Desktop.** Run the shell launcher and keep it open. A local terminal shortcut can run the same command. Reconnect the same SSH alias, even when Slurm assigns a new host. Each app manages its own chat history. Jobs and agent processes on the node can end when the allocation expires.
- **Finish.** Save work, disconnect desktop clients, then exit the launcher shell or direct CLI. It releases a reservation it created. An attached allocation remains under its original owner's control. Confirm release with `squeue --me`. Cancel only an identified job with explicit permission.
- **Both clusters.** Before switching, check `squeue -M phoenix,moriah --me`. A new session on the other cluster requires its own approval. The launcher checks both queues and verifies shared storage on the actual node before repointing the alias. If a check fails, inspect mounts, permissions, the selected client directories and the original binding. Never remove the checks to force a switch. A local lock and named-job checks cannot detect every manual server. Keep one T3 server per data directory. Independent batch jobs may run on both clusters.
- **Trouble connecting.** Check prompts, the allocated host and `ssh -O check "$node"` before reconnecting. Close idle shared connections with `ssh -O exit ALIAS` only when unused. If home is full, inspect `quota -s`, `du -sh ~/.cache/pip` and `python3 -m pip cache info`. Confirm ownership and ask before clearing caches.
