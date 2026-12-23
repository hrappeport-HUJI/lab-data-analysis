# Claude Code on an allocated HUJI node

Prepare the private `~/.claude` link before first use. Keep existing `~/.claude.json` and credentials intact. Check quota and executable mounts. With a custom `CLAUDE_CONFIG_DIR`, verify the actual directory before relying on shared state.

## Terminal or T3 provider

**On the compute node**, check `bash -lc 'command -v claude && claude --version'`. If missing, follow [Anthropic's native installation instructions](https://code.claude.com/docs/en/setup) on the allocated node. Check free space for the executable and downloads under `~/.local` too. Ensure a new login shell finds `claude`.

Check `claude auth status`. For a Claude account, run `claude auth login` if needed and follow the private browser prompts. If no browser opens, use the displayed link on the user's computer and paste any returned code into the waiting terminal. Respect an organization's configured [authentication method](https://code.claude.com/docs/en/authentication).

Change to the remote project and run `claude`. After binding, use `huji phoenix claude` on Phoenix or `huji moriah claude` on Moriah. For T3, also verify the noninteractive login PATH with `ssh "$node" 'sh -lc "command -v claude && claude --version"'` from the local computer.

## Claude Desktop only

In the **Code** tab, open the environment selector, choose **Add SSH connection**, enter the printed compute alias, and choose the remote project. Use the local desktop sign-in flow. Desktop installs its own remote helper under `~/.claude/remote/`. Allow about 1 GB of executable storage. A separate terminal CLI installation is optional for desktop-only use.

Keep the allocation terminal open. If connection fails, test the alias in local OpenSSH, confirm the app can use the jump host, and check the remote disk quota and outbound network. See [Claude Desktop SSH sessions](https://code.claude.com/docs/en/desktop-ssh). Skills that need to run inside a remote terminal must be available on that machine.
