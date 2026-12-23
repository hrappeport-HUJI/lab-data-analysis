#!/bin/bash
# Run inside the allocated compute node. Never replace an existing home or link.
set -eu
umask 077
lab=${1:?Supply your existing personal lab directory}
grep -Eq '/job_[0-9]+(/|$)' /proc/self/cgroup || {
    echo 'Run inside an allocated Slurm compute node.' >&2; exit 1;
}
[[ $lab == /* && -d $lab && -O $lab && -w $lab ]] || {
    echo 'Choose an existing writable lab directory owned by your account.' >&2; exit 1;
}
lab=$(cd "$lab" && pwd -P)
case "$lab/" in "$HOME/"*|/tmp/*|/var/tmp/*|/sci/nosnap/*) echo 'Choose persistent lab storage.' >&2; exit 1;; esac
if probe=$(mktemp "$HOME/.quota-check.XXXXXX"); then
    if ! printf 'check\n' > "$probe"; then
        rm -- "$probe"
        echo 'Home directory write failed. Check your quota before continuing.' >&2
        exit 1
    fi
    rm -- "$probe"
else
    echo 'Home directory write failed. Check your quota before continuing.' >&2
    exit 1
fi
for name in .t3 .codex; do
    dest="$lab/$name"
    if [[ -e $HOME/$name || -L $HOME/$name ]]; then
        [[ -L $HOME/$name && $HOME/$name -ef $dest ]] || {
            echo "Inspect existing $HOME/$name before proceeding. Nothing replaced." >&2; exit 1;
        }
    fi
    if [[ -e $dest || -L $dest ]]; then
        [[ -d $dest && ! -L $dest && -O $dest && $(stat -c %a "$dest") =~ ^2?700$ ]] || {
            echo "Inspect ownership and permissions of $dest." >&2; exit 1;
        }
    fi
done
for name in .t3 .codex; do
    [[ -d $lab/$name ]] || mkdir -m 700 "$lab/$name"
    [[ -L $HOME/$name ]] || ln -sT "$lab/$name" "$HOME/$name"
    probe=$(mktemp "$HOME/$name/.write-check.XXXXXX")
    printf 'check\n' > "$probe" || { rm -- "$probe"; exit 1; }
    rm -- "$probe"
done
echo "T3 and Codex storage ready in $lab"
sh -lc 'command -v codex && codex --version' || echo 'No Codex CLI in the login PATH.'
