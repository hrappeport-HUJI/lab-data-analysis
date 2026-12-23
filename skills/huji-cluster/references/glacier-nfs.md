# Moriah Glacier workaround for repeated 30-second database stalls

Use the compute alias from the main guide for `$node`. Only use this helper on Moriah. On x86-64 Glacier, we observed T3 waiting for Linux NFS writeback while locking `statev2.sqlite-shm`. Several waits can add up to minutes on **Starting Codex**. Check the T3 trace for repeated multi-second COMMIT or BEGIN events. Use a second terminal with `ssh "$node"` to observe the node while the affected thread is waiting. A new agent on the same server may be waiting on the same database. During a stall, run the following **on the node**.

```sh
pid=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.t3/userdata/server-runtime.json")))["pid"])')
ps -T -p "$pid" -o tid,stat,comm,wchan:28
```

If a worker repeatedly shows `nfs_iocounter_wait`, the optional helper may help. It asks Linux to flush pending writes only when it sees T3 blocked in that wait while locking the exact shared-memory file. It uses a separate process with a read-only descriptor. It does not modify SQLite settings or move data. It requires visibility into the user's own Linux process status. Install once from the **local** skill directory after preparing private storage. This command refuses to replace an existing helper.

```sh
ssh "$node" 'umask 077; test -L ~/.t3 && test -d ~/.t3/userdata && set -C && cat > ~/.t3/moriah-nfs-wait.py' < scripts/nfs_wait.py
```

The next interactive **Start Moriah** session starts it automatically. To start it now, run the following inside the existing node shell.

```sh
nohup nice -n 10 python3 -I ~/.t3/moriah-nfs-wait.py >> ~/.t3/moriah-nfs-wait.log 2>&1 </dev/null &
tail ~/.t3/moriah-nfs-wait.log
```

The helper waits for T3 and exits with the Slurm job. A second launch in the same job exits immediately. Verify that the log shows the expected server PID and job. Compare subsequent turn times and trace durations. To disable it for future allocations, remove only the helper you installed after confirming the user wants it removed. This is a latency workaround. [SQLite warns against WAL on network filesystems](https://www.sqlite.org/wal.html). Keep one server on one node, preserve backups, and never assume a live database is safe to copy.
