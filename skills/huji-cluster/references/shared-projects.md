# Share a project across environments

Use this when someone wants one T3 sidebar entry with a choice of local or cluster execution. The two folders can contain different files. Each thread uses the filesystem, tools and resources of its selected environment.

## Choose the simplest setup

- **Separate projects** work immediately. Keep the selected launch action in a local project. This is enough to launch a session without typing commands.
- **Two existing checkouts** can share an entry when T3 recognizes the same Git remote. Compare `git remote get-url origin` and the T3 repository identity on both hosts. Add each existing path in its own environment and choose **Group by repository** for those two checkouts. Leave existing remotes alone.
- **A folder containing independent repositories** can use the optional empty Git setup below. Get permission first. A new Git root changes repository discovery for every descendant without its own repository. Never initialize Git over an existing repository or the user's home directory.

## Protect nested projects first

1. List existing T3 projects on each host. Record the environment, absolute workspace path, project ID, grouping rule and actions. Agents can use `t3_project_list` and `t3_project_read` where available. A desktop SSH connection alone may not expose the remote host to agent tools.
2. For each project under the proposed root, run `git -C "$path" rev-parse --show-toplevel`. Record independent child roots. Check plain folders and symlinks too. A list of nested Git repositories alone misses plain T3 projects.
3. In **Settings → Projects → [project] → Checkouts**, set **Keep separate** for each unrelated plain project that would inherit the new root. Select by environment and full path. For example, a local `Research/Literature` project can inherit `Research` even when Git ignores every file in it. Leave independent repositories and the global grouping preference alone.

## Optional empty Git setup

The following example uses a private bare repository as a shared identifier. It requires Git 2.28+ and the private lab storage prepared in the main guide. No clone, initial commit, push or file sync is needed. The example uses Moriah. For Phoenix use your private path under `/cs/labs/PI/USERNAME` and `phoenix-gw.cs.huji.ac.il` in the identifier. For both, use the same shared storage path, project and identifier on both clusters. Replace all example paths and the username on each host. Run each block in a fresh Bash shell without Git environment overrides. Stop on a failure and inspect any partial setup.

**On the allocated node**, create two new private directories. Use a dedicated path for the project, separate from the server's data. Check that neither path already exists.

```bash
set -eu
umask 077
lab=/sci/labs/PI/USERNAME
root="$lab/Research"
bare="$lab/.t3/Research.git"
test -d "$lab/.t3" && test -O "$lab/.t3" || exit 1
mkdir -m 700 "$root" "$bare"
git init -q --bare --template= --initial-branch=main "$bare"
git -C "$bare" config core.hooksPath "$bare/hooks"
mkdir -p "$bare/hooks"
printf '%s\n' '#!/bin/sh' 'exit 1' > "$bare/hooks/pre-receive"
chmod 700 "$bare/hooks/pre-receive"
git -C "$bare" config receive.hideRefs refs/
```

**On each host**, set `root` to the intended folder and use the identical absolute SSH URL. Use the stable gateway name even if the compute node changes. Confirm the path is outside any other Git worktree and has no existing Git metadata. Check ownership and permissions before proceeding.

```bash
set -eu
umask 077
root="$HOME/Research"  # On the node use /sci/labs/PI/USERNAME/Research
url=ssh://USERNAME@moriah-gw.cs.huji.ac.il/sci/labs/PI/USERNAME/.t3/Research.git
cd "$root"
root=$(pwd -P)
test "$root" != "$HOME" && test "$root" != / || exit 1
if test -e .git || test -L .git || git rev-parse --git-dir >/dev/null 2>&1; then
    echo 'Existing Git metadata or parent repository. Stop and inspect.' >&2
    exit 1
fi
git init -q --template= --initial-branch=main
printf '%s\n' '/*' > .git/research-exclusions
git config core.excludesFile "$root/.git/research-exclusions"
git config core.hooksPath "$root/.git/hooks"
mkdir -p .git/hooks
printf '%s\n' '#!/bin/sh' 'echo "Use the appropriate child repository." >&2' 'exit 1' > .git/hooks/pre-commit
chmod 700 .git/hooks/pre-commit
git config push.default nothing
git config core.sshCommand 'ssh -o BatchMode=yes -o ConnectTimeout=5'
git remote add origin "$url"
git config remote.origin.pushurl /dev/null
git config remote.origin.skipDefaultUpdate true
git remote get-url origin
git remote get-url --push origin
git ls-files
git status --porcelain
```

Expect the same fetch URL on each host, `/dev/null` for pushes, and no tracked files or status entries. On the node, `git -C "$bare" for-each-ref` should print nothing after setting `bare` to the path above. These safeguards reduce accidental commits and pushes. Git ignores are not access controls. Keep auto-pull off, skip normal Git sync at the empty roots and run Git inside each child repository. T3 may create local checkpoint refs. Never delete the outer Git directory as a shortcut to fixing grouping.

## Verify the sidebar

1. Add the lab folder to the connected HUJI environment. If the desktop cannot pick the folder, use `t3 project add "$root" --title Research` on the node with the **node's** path. If needed use the matching executable under `~/.t3/runtime/versions/<version>/t3`. Reuse the existing local entry.
2. Under **Settings → Projects → [project] → Checkouts**, verify both intended paths use **Group by repository** or inherit that default. Check that only the intended paths appear together. Matching titles alone do not group projects. If identities look stale, reopen T3 and compare the two repository keys and paths.
3. If an unrelated project joined, expand its environment in that group's **Checkouts** and choose **Keep separate** on the unrelated path. Confirm its old threads appear in its own entry. Repeat on another desktop if needed. **Use global default** clears an individual override. No project removal, thread migration or new nested repository is needed.
4. Verify each child repository still resolves to its original root. Check that the selected launch action is available from a local thread. For the next cluster thread select the connected HUJI environment and check `hostname`, `pwd` and `grep slurm /proc/self/cgroup`. Do not reserve another node just to test a sidebar change.
