#!/bin/bash
# Fallback for a timed-out T3 desktop download on a Linux x64 Glacier node.
set -euo pipefail
umask 077
version=${1:?Supply the desktop version, e.g. 0.1.17}
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || exit 2
base="https://github.com/pingdotgg/t3code/releases/download/v$version"
archive="t3-$version-linux-x64.tar.gz"
ssh moriah-t3 'test "$(uname -sm)" = "Linux x86_64" && hostname -s | grep -Eq "^glacier-[0-9]+$" && test -L ~/.t3 && test -w ~/.t3' ||
    { echo 'Verify Glacier architecture, allocation and lab storage first.' >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -f "$work/SHA256SUMS" "$work/$archive"; rmdir "$work"' EXIT
cd "$work"
curl -fsSL --max-time 60 "$base/SHA256SUMS" -o SHA256SUMS
expected=$(awk -v file="$archive" '$2==file || $2=="*"file {print $1}' SHA256SUMS)
[[ $expected =~ ^[a-fA-F0-9]{64}$ ]] || { echo 'Release checksum missing.' >&2; exit 1; }
curl -fL --max-time 900 "$base/$archive" -o "$archive"
if command -v shasum >/dev/null; then
    printf '%s  %s\n' "$expected" "$archive" | shasum -a 256 -c -
else
    printf '%s  %s\n' "$expected" "$archive" | sha256sum -c -
fi
# Pass the verified archive on stdin. Publish under the T3 desktop version only after testing.
remote=$(cat <<'REMOTE'
set -eu
umask 077
v=$1
hash=$2
cd "$HOME/.t3"
mkdir -p runtime/versions
cd runtime/versions
if [[ -e $v || -L $v || -e .$v.install.lock ]]; then
    echo 'An installation exists or is in progress. Inspect it before retrying.' >&2
    exit 1
fi
dir=$(mktemp -d .transfer-XXXXXXXX)
trap 'rm -rf -- "$dir"' EXIT
cat > "$dir/archive.tgz"
printf '%s  %s\n' "$hash" "$dir/archive.tgz" | sha256sum -c -
nice -n 10 tar -xzf "$dir/archive.tgz" --strip-components=1 -C "$dir"
rm "$dir/archive.tgz"
[[ $("$dir/t3" --version) == "t3 v$v" ]]
printf '%s\n' "$v" > "$dir/.install-complete"
[[ ! -e .$v.install.lock ]]
mv -nT "$dir" "$v"
[[ ! -e $dir ]]
trap - EXIT
echo "Installed T3 $v. Retry the SSH connection in T3."
REMOTE
)
quoted=$(python3 -c 'import shlex,sys; print(shlex.quote(sys.stdin.read()))' <<< "$remote")
ssh moriah-t3 "bash -c $quoted bash $version $expected" < "$archive"
