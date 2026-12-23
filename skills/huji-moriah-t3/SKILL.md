---
name: huji-moriah-t3
description: Set up, reconnect or troubleshoot T3 Code on HUJI’s Moriah or Phoenix Slurm cluster from macOS or Linux. Use for local Start Phoenix and Start Moriah buttons, SSH, Codex, shared cluster sessions or T3 project grouping.
---

# HUJI clusters in T3 Code

**First setup.** Ask one question unless the user already answered it.

> Which HUJI clusters do you have access to — Moriah only, Phoenix only, or both?

Offer those three choices. Most people have one. Configure only the selected cluster, including its login, storage and button. Never infer dual access from a CS username or a visible folder. If unsure, help the user check their lab's enrollment before installing. For both, follow the extra [shared environment steps](#both-clusters-only) below.

**Already set up?** Open a local thread, choose the installed **Start Phoenix** or **Start Moriah** action, complete SSH prompts and leave the compute terminal open. Reconnect the same environment in T3. Select it for a new thread or resume an existing remote thread. A local thread stays local. To switch hosts, disconnect T3, exit the owning shell and confirm the allocation ended first.

## 1. Install on the user's computer

Use T3 desktop, Python 3.9+, OpenSSH, the user's HUJI CS login and their lab's Slurm account. Ask only for missing information. Let the user enter passwords, OTPs and provider sign-in details directly in the terminal or browser. No stored credentials or lab-specific helper CLI are required.

Run **one** row from the skill directory, replacing `USERNAME` with the CS login. The installer prints the SSH alias and the exact T3 action entries. It makes no connection or reservation.

| Access | Local command | Gateway to check | Compute alias for T3 |
|---|---|---|---|
| Moriah only | `python3 scripts/install.py USERNAME --access moriah` | `ssh moriah` | `moriah-t3` |
| Phoenix only | `python3 scripts/install.py USERNAME --access phoenix` | `ssh phoenix-t3-gw` | `phoenix-t3` |
| Both | `python3 scripts/install.py USERNAME --access both` | Check both separately | `huji-t3` |

By default SSH goes through Bava. Use `--direct` only for campus or VPN setups where the gateway and node names resolve directly. Verify unfamiliar fingerprints with HUJI. OpenSSH ControlMaster lets local processes running as this user reuse each connection for ten minutes after the last client disconnects.

**Existing installation.** Check the current actions, `ssh -G ALIAS` and the installed launcher's `--help` before changing anything. The installer stops on conflicts. Keep a working single-cluster setup if it already meets the request. For an upgrade, compare files in an isolated home first, back up the existing helpers and merge scoped SSH entries deliberately. Preserve working aliases, T3 identity, settings and unrelated keys. Do not create a second T3 server to work around a conflict. Older dual setups may still use `moriah-t3` for both hosts.

## 2. Verify selected access

Use the gateway command in the table. Keep the gateway for scheduling and light checks. Install software and run T3 on an allocated compute node.

On **each selected gateway** check the default account, current jobs and storage. For Moriah initialize the shell with `. /etc/profile.d/huji-lmod.sh` if needed. For Phoenix use a login shell (`bash -l`) if Slurm is missing.

```sh
sacctmgr -nP show user "$USER" format=User,DefaultAccount
squeue --me -o '%i %j %P %T %L %N'
echo "$HOME"
```

- **Moriah** — check `sinfo -p glacier` and the personal lab directory, usually `/sci/labs/PI/USERNAME`. The launcher requests one billed hour on Glacier. Verify the [current charges](https://wiki.rcs.huji.ac.il/hurcs/accounts/billing) and funded account. See [HURCS access](https://ai.huji.ac.il/en/skills/moriah-cluster/).
- **Phoenix** — check `sinfo -p interactive`, `slimits` and the personal lab directory, usually `/cs/labs/PI/USERNAME`. The launcher requests two hours from the lab's shared allocation. See [CS access](https://wiki.cs.huji.ac.il/en/wiki/Connecting_Remotely), [Slurm](https://wiki.cs.huji.ac.il/en/wiki/Slurm) and [Phoenix policy](https://wiki.cs.huji.ac.il/en/wiki/Phoenix_cluster_policy).

Both use 2 CPUs, 8 GB RAM and no GPU, with the selected cluster's default Slurm account. Resolve unexpected accounts, storage permissions or quotas before requesting resources. Exit the gateway shell.

## 3. Add local launch buttons

If T3 has no local project yet, add a folder on the user’s computer first. They can also run the matching command below in a local terminal. Find the **local checkout** by absolute path under **Settings → Projects → Actions**. A cluster-only project goes offline with its node. Add the manual Play actions printed by the installer. For agents, use `t3_project_list`, `t3_project_read` and `t3_project_update` if available. Merge by ID and command, preserve other scripts, handle conflicts and read back to verify. Keep automatic triggers off. Never allocate from a reconnect hook.

| Button | Command |
|---|---|
| Start Moriah | `"$HOME/bin/huji-t3" moriah` |
| Start Phoenix | `"$HOME/bin/huji-t3" phoenix` |

Install both buttons only for dual access. For both, start with Phoenix. With no argument `~/bin/huji-t3` selects the user's only cluster or Phoenix for dual access.

**Before a new reservation**, show the cluster, account, resources, time and any charges. Obtain explicit approval or let the user click the action. Use `~/bin/huji-t3 --help` to test locally for free. The launcher reuses a single running T3 job and stops on pending or conflicting jobs. To attach to another suitable running single-node allocation, use `~/bin/huji-t3 phoenix JOB_ID` or `~/bin/huji-t3 moriah JOB_ID`. Wait through queueing without starting a duplicate.

The launcher checks the compute host key through Slurm, updates the compute alias and opens SSH. Stop on a host-key mismatch and check with HUJI. At the prompt, match `hostname -s` and `grep slurm /proc/self/cgroup` to the reported node and job. Keep the terminal open. Exiting releases a job created by the launcher. Attached jobs remain under their original owner's control.

## 4. Prepare private storage and sign in once

Choose an existing, persistent directory owned by the user inside their lab storage. If the personal lab folder is group-writable, make a private subdirectory with mode 700 first. For dual access, choose one location available on both clusters. Use absolute paths without spaces or shell metacharacters.

From **another local terminal** in the skill directory, set `node` to the compute alias in step 1 and `lab` to that private path. Replace both uppercase placeholders.

```sh
node=COMPUTE_ALIAS
lab=/ABSOLUTE/PERSONAL/LAB/PATH
ssh "$node" "bash -s -- $lab" < scripts/prepare.sh
ssh "$node" 'sh -lc "command -v codex && codex login status"'
```

The script links `~/.t3` and `~/.codex` to private lab directories. Stop if it reports conflicts. Inspect and plan a backup before migrating existing state. Keep persistent files off node-local scratch. If the [Codex CLI](https://developers.openai.com/codex/cli/) is missing, install it in private lab storage and verify the noninteractive login PATH.

Skip sign-in if already authenticated. Otherwise, from the same local terminal, forward the callback and open the displayed link privately. Cancel only the forward just created after sign-in.

```sh
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:1455:127.0.0.1:1455 "$node" 'sh -lc "codex login"'
ssh -O cancel -L 127.0.0.1:1455:127.0.0.1:1455 "$node"
ssh "$node" 'sh -lc "codex login status"'
```

If the port is occupied, use `codex login --device-auth` on the node where supported. Other providers have their own sign-in flows.

## 5. Connect and verify

In [T3 desktop](https://t3.codes/docs/remote-access), open **Settings → Environments → Add environment → SSH**, enter the compute alias from step 1 and connect. Name it **HUJI Moriah**, **HUJI Phoenix** or **HUJI Cluster** for both. Add the user's project directory in lab storage. Reuse this SSH entry after every allocation. A separate agent-to-agent link is optional.

With permission, start a short thread asking for `hostname`, `pwd` and `grep slurm /proc/self/cgroup`. Verify an answer reaches T3 and matches the project, node and allocation. Report which checks passed. A health check alone cannot verify a provider turn.

For one sidebar entry across the local and remote machines, read [Share a project across environments](references/shared-projects.md) before modifying Git. Grouping does not sync files. Protect unrelated nested projects with **Keep separate**.

## Both clusters only

Use a single SSH entry and one shared T3 data directory. Verify that the same home links, private lab storage and project path are available from both compute nodes. A gateway check alone is insufficient.

1. On the first Phoenix session, finish steps 4–5. From a second **local** terminal run `~/bin/huji-t3 --bind /ABSOLUTE/SHARED/PROJECT` with the actual remote project path. This records the resolved T3 and Codex directories, project path and inode, and T3 environment ID locally. It does not copy files or credentials.
2. Disconnect T3, exit the first session and check `squeue -M phoenix,moriah --me` on a gateway. Start Moriah only with separate approval for that billed session. Reconnect the same **HUJI Cluster** environment and verify the same project, previous conversations, provider status and new job ID.
3. On later launches, the launcher checks both queues and verifies the saved identity through Slurm before switching the SSH alias. It refuses a missing queue, conflicting T3 job or mismatched storage. If checks fail, keep using the verified cluster, investigate mounts and permissions, and leave existing state intact. Do not bypass the check by deleting the binding.

The local lock and queue checks cover sessions started with this launcher. They cannot detect every manually started server. Never run two T3 servers against one database, even from different computers. Independent batch jobs can run on both clusters.

## Troubleshooting

- **Missing action or SSH failure.** Check the local checkout, login prompts, `ssh -O check "$node"` and `squeue --me`. Reopen the launcher first. When finished, disconnect T3 and exit the owning shell. Confirm release. Cancel only the user's confirmed job with permission. Use `ssh -O exit ALIAS` for an idle connection only when no other client needs it.
- **Unexpected grouping.** Under **Settings → Projects → [group] → Checkouts**, choose **Keep separate** for the unrelated path only. [Verify the sidebar](references/shared-projects.md#verify-the-sidebar).
- **Home is full.** Check `quota -s`, `du -sh ~/.cache/pip` and `python3 -m pip cache info`. Confirm ownership and obtain permission before `python3 -m pip cache purge`. Recheck free space.
- **Runtime download timed out.** After the desktop attempt stops, on Linux x64 nodes use `bash scripts/retry-runtime.sh VERSION "$node"` locally with the exact stable desktop version. The helper verifies the official release checksum on both hosts and leaves existing installations alone.
- **Starting Codex takes minutes.** Compare provider and transaction timings in `~/.t3/userdata/logs/provider/` and `~/.t3/userdata/logs/server.trace.ndjson` without sharing private log content. Avoid sending the same prompt twice. Never copy a live database or discard its WAL. Only for repeated NFS waits on Moriah Glacier, see the [optional writeback helper](references/glacier-nfs.md).
