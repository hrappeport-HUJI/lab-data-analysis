# Codex on an allocated HUJI node

**On the compute node**, check the login shell first.

```sh
bash -lc 'command -v codex && codex --version && codex login status'
```

Reuse the cluster CLI if available. If missing, use the [official Codex installer](https://developers.openai.com/codex/cli/) on the allocated node. Check quota and place binaries and caches on private persistent storage as needed. Verify the executable in a fresh login shell. Keep the default `~/.codex` link from the storage step unless the user already manages `CODEX_HOME`.

If sign-in is needed, use `codex login --device-auth` where supported. Keep the code and link private. Alternatively, from a second **local** terminal with the compute alias in `$node`, use the [SSH callback flow](https://developers.openai.com/codex/auth).

```sh
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:1455:127.0.0.1:1455 "$node" 'bash -lc "codex login"'
ssh -O cancel -L 127.0.0.1:1455:127.0.0.1:1455 "$node"
ssh "$node" 'bash -lc "codex login status"'
```

Cancel only the forward just created, after successful login. If the port is already occupied, inspect the existing connection first.

- **Terminal.** In the node shell, change to the project and run `codex`. After binding, use `huji phoenix codex` on Phoenix or `huji moriah codex` on Moriah.
- **Desktop.** In the ChatGPT desktop app's Codex interface, open **Settings → Connections**, enable the printed SSH host and choose the remote folder. The app starts its remote Codex server over SSH. Keep the launcher shell open. See [remote connections](https://learn.chatgpt.com/docs/remote-connections#connect-to-an-ssh-host).
- **T3 provider.** Verify `ssh "$node" 'sh -lc "command -v codex && codex login status"'` locally, then use the T3 instructions.

If the app cannot find the CLI, check the remote login PATH and the active SSH target. Avoid copying tokens between machines.
