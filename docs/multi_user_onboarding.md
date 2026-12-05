# Lab PC & Hub Onboarding Guide

Welcome! This guide walks through adding a new lab member to the shared Windows lab PC so they can:
1. **Work on their own copy (fork) of the code** from T3 Code on their own laptop (Mac or Windows).
2. **Use the shared Lab Hub** (`:8896`) with their own password-protected folder — and switch the Hub into their fork so analyses and viewers run *their* code without affecting anyone else.
3. **Share improvements back** via a GitHub Pull Request, which only the lab owner (`hrappeport-HUJI`) can merge into `main`.

Everything heavy is shared automatically: the 4 TB SSD (`D:\`), the RTX 2080 Ti GPU (with a built-in queue so jobs never collide), 128 GB RAM, pretrained models (`D:\NQBLabHub\models`), and the Python environments (`D:\NQBLabHub\env*`).

---

## Before You Start (New Member Checklist — 2 min on your own laptop)

Ask the new member to do these three quick things before setup:
1. Have a **T3 account** (and a subscription/login for whichever AI model they want to use in T3, e.g. Claude or Codex).
2. Have a **GitHub account**.
3. **Fork the lab repository:**
   - Open `https://github.com/hrappeport-HUJI/lab-data-analysis` (it is a **public** repository — no collaborator invitation is needed).
   - Click **Fork** (top-right) → **Create fork**.
   - Note their GitHub username (e.g. `alice-smith`).

> **Why a fork instead of Collaborator access?** Because the repo is public, anyone can fork it and open a Pull Request, while only the repository owner can merge changes into `main`.

---

## Step 1 — Admin Setup on the Lab PC (once per new person, ~3 min)

*What this does:* Creates a separate Windows login for the new member (`t3-<name>`), creates their private folder on `D:\NQBLabHub\users\<name>\`, automatically picks an unused port number for their background T3 server, and sets up Windows to keep their T3 server running automatically.

1. On the lab PC, click the **Start Menu**, type **PowerShell**, right-click **Windows PowerShell**, and choose **Run as administrator**.
2. Copy the block below, **change `'alice'` on line 1** to the new person's short lowercase name (letters/numbers only, e.g. `'alice'`, `'bob'`), and press **Enter**.
3. When prompted, type a Windows password for their account (write it down — you will need it once in Step 2).

```powershell
$name = 'alice'   # <-- CHANGE THIS to the new person's short lowercase name

# --- Nothing below needs editing ---
if ($name -notmatch '^[a-z][a-z0-9-]{0,16}$') { throw 'Use a short lowercase name (letters/numbers only, e.g. alice).' }
$account   = "t3-$name"
$principal = "$env:COMPUTERNAME\$account"
$workspace = "D:\NQBLabHub\users\$name"
$t3Home    = Join-Path $workspace '.t3'
$repoDir   = Join-Path $workspace 'lab-data-analysis'
$script    = "C:\T3\run-t3-$name.ps1"
$task      = "T3 Code Server - $name"

if ((Get-LocalUser -Name $account -ErrorAction SilentlyContinue) -or
    (Test-Path -LiteralPath $workspace) -or (Test-Path -LiteralPath $script) -or
    (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue)) {
    throw "Account, folder, script, or task for '$name' already exists."
}

# Automatically pick the next free port starting at 3774 (checks existing users + active ports)
$usedPorts = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty LocalPort)
Get-ChildItem 'C:\T3\run-t3-*.ps1' -ErrorAction SilentlyContinue | ForEach-Object {
    if ((Get-Content $_.FullName -Raw) -match "T3CODE_PORT\s*=\s*'(\d+)'") {
        $usedPorts += [int]$Matches[1]
    }
}
$t3Port = (3774..3850 | Where-Object { $_ -notin $usedPorts } | Select-Object -First 1)
if (-not $t3Port) { throw 'Could not find a free port in 3774..3850.' }
Write-Host "Assigned T3 port $t3Port to $name." -ForegroundColor Cyan

# 1. Create a standard (non-admin) Windows user account
$password = Read-Host "Choose a Windows password for $principal" -AsSecureString
$member = New-LocalUser -Name $account -Password $password -Description "Lab T3 Code member ($name)" -ErrorAction Stop
$usersGroup = Get-LocalGroup -SID 'S-1-5-32-545'
if ($member.SID.Value -notin (Get-LocalGroupMember -Group $usersGroup).SID.Value) {
    Add-LocalGroupMember -Group $usersGroup -Member $member -ErrorAction Stop
}
$memberSid = '*' + $member.SID.Value
$hubSid    = '*' + (Get-LocalUser -Name 't3').SID.Value

function Set-LabAcl {
    & icacls.exe @args | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'Folder permission update (icacls) failed.' }
}

# 2. Create their workspace on D:\ (keeps C:\ free)
New-Item -ItemType Directory -Path $workspace -Force -ErrorAction Stop | Out-Null
Set-LabAcl $workspace /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${memberSid}:(OI)(CI)M"
foreach ($sub in 'data', 'work', 'logs', '.t3', 'lab-data-analysis') {
    New-Item -ItemType Directory -Path (Join-Path $workspace $sub) -Force -ErrorAction Stop | Out-Null
}
# Let the shared Hub read ONLY their code folder (read-only) so their fork works in the Hub
Set-LabAcl $workspace /grant "${hubSid}:(X)"
Set-LabAcl $repoDir   /grant "${hubSid}:(OI)(CI)RX"

# Give them read-only access to the shared Python environments and models
foreach ($p in 'D:\NQBLabHub\python', 'D:\NQBLabHub\env', 'D:\NQBLabHub\env-gpu', 'D:\NQBLabHub\env-scanlag', 'D:\NQBLabHub\models') {
    if (Test-Path -LiteralPath $p) {
        Set-LabAcl $p /grant "${memberSid}:(OI)(CI)RX"
    }
}

# 3. Create their background T3 launcher and Windows startup task
$scriptBody = @'
$env:Path = "$env:USERPROFILE\.local\bin;$env:APPDATA\npm;C:\Program Files\nodejs;C:\Program Files\Git\cmd;" + $env:Path
$env:T3CODE_PORT = '__PORT__'
$env:T3CODE_HOME = '__T3HOME__'
$root = '__WORKSPACE__'
$log  = Join-Path $root 'logs\t3-serve.log'
Set-Location -LiteralPath $root
while ($true) {
    if ((Test-Path -LiteralPath $log) -and ((Get-Item -LiteralPath $log).Length -gt 20MB)) {
        Move-Item -LiteralPath $log -Destination "$log.old" -Force
    }
    $cli = Join-Path $env:APPDATA 'npm\t3.cmd'
    if (Test-Path -LiteralPath $cli) {
        Add-Content -LiteralPath $log -Encoding UTF8 "[$(Get-Date -Format o)] Starting T3 Code on port $env:T3CODE_PORT"
        & $cli serve --no-browser --host 127.0.0.1 --port $env:T3CODE_PORT 2>&1 |
            Out-File -LiteralPath $log -Append -Encoding UTF8
        Add-Content -LiteralPath $log -Encoding UTF8 "[$(Get-Date -Format o)] T3 Code exited with $LASTEXITCODE"
    } else {
        Add-Content -LiteralPath $log -Encoding UTF8 "[$(Get-Date -Format o)] Waiting for $cli"
    }
    Start-Sleep -Seconds 15
}
'@
$scriptBody.Replace('__PORT__', "$t3Port").Replace('__T3HOME__', $t3Home.Replace("'", "''")).Replace('__WORKSPACE__', $workspace.Replace("'", "''")) |
    Set-Content -LiteralPath $script -Encoding UTF8 -ErrorAction Stop
Set-LabAcl $script /inheritance:r /grant:r '*S-1-5-18:F' '*S-1-5-32-544:F' "${memberSid}:RX"

$action   = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" `
    -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}"' -f $script) `
    -WorkingDirectory $workspace
$trigger  = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -StartWhenAvailable -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
try {
    Register-ScheduledTask -TaskName $task -Action $action -Trigger $trigger -Settings $settings `
        -User $principal -RunLevel Limited `
        -Password ([pscredential]::new($principal, $password).GetNetworkCredential().Password) -ErrorAction Stop | Out-Null
} finally {
    Remove-Variable password
}

Write-Host "`nStep 1 complete!" -ForegroundColor Green
Write-Host "  Windows account : $account"
Write-Host "  Workspace       : $workspace"
Write-Host "  Assigned port   : $t3Port  (found automatically in Step 2)"
```

Keep this Admin PowerShell window open: you'll come back to it for one line in Step 3.

---

## Step 2 — Link the New Member's T3 (at the PC, ~3 min)

*What this does:* Connects the T3 server in the new member's Windows account to **their** T3 account. This is the only part that needs someone at the PC; everything else happens later from their laptop.

1. Sign in to Windows **as the new member**: Start → click the user icon → **Switch user** → **Other user** → `t3-alice` and the password from Step 1. The first sign-in takes about a minute.
   - Don't use `runas` or `Start-Process -Credential` from the admin window instead: on this PC `runas` refuses the password, and windows opened that way don't accept typing.
   - Copy-paste doesn't work between Windows accounts, so the only thing to type is the short command below.
2. Open PowerShell (normally, **not** as administrator) and type:

   ```powershell
   D:\NQBLabHub\link-t3
   ```

   It works out the member's name and port by itself (from the Windows account name and Step 1's launcher), installs T3 if needed, and prints a **link and a short code**.
3. The new member opens that link on **their own phone or laptop**, signs in to **their T3 account**, and enters the code. Wait until the window says it is linked, then close it and **sign out** of the member's account.

---

## Step 3 — Turn On Their Remote Connection (admin, 30 sec)

1. Back in an **admin** account, in an **Administrator PowerShell**, start their background T3 server (replace `alice`). It needs admin rights, so it fails if run in the member's own account:

   ```powershell
   Start-ScheduledTask -TaskName 'T3 Code Server - alice'
   ```

   From now on it also starts by itself whenever the PC boots.
2. *(Optional)* Hide the member's account from the Windows sign-in screen, like the `t3` account. It keeps working, and **Other user** can still sign in to it:

   ```powershell
   New-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon\SpecialAccounts\UserList' -Name 't3-alice' -Value 0 -PropertyType DWord -Force
   ```

---

## Step 4 — Finish From Their Own Laptop (~5 min, any time later)

1. In **T3 Code** on their laptop, signed in to their own T3 account, select the lab-PC environment and add the project folder **`D:\NQBLabHub\users\alice`**.
2. In that project's terminal, edit the first 4 lines and run this to sign in to GitHub, download their fork and check the shared Python environments:

   ```powershell
   $name       = 'alice'                   # <-- same short name as Step 1
   $githubUser = 'ALICE_GITHUB_USERNAME'   # <-- their GitHub username
   $gitName    = 'Alice Smith'             # <-- their full name (for git commits)
   $gitEmail   = 'alice@example.com'       # <-- their GitHub email

   # --- Nothing below needs editing ---
   $workspace = "D:\NQBLabHub\users\$name"

   # 1. Sign into the member's GitHub account (shows a short code + link to approve on any device)
   gh auth login --hostname github.com --git-protocol https --web
   gh auth setup-git
   git config --global user.name  $gitName
   git config --global user.email $gitEmail

   # 2. Download their fork and link it to the main lab repo
   $repo = Join-Path $workspace 'lab-data-analysis'
   git clone "https://github.com/$githubUser/lab-data-analysis.git" $repo
   git -C $repo remote add upstream https://github.com/hrappeport-HUJI/lab-data-analysis.git
   git -C $repo checkout -b "$name/dev"

   # 3. Quick check that shared Python & GPU environments work with their fork
   $env:PYTHONPATH = $repo
   $env:CELLPOSE_LOCAL_MODELS_PATH = 'D:\NQBLabHub\models'
   & 'D:\NQBLabHub\env\Scripts\python.exe' -B -c "import microscopy; print('CPU OK:', microscopy.__file__)"
   & 'D:\NQBLabHub\env-gpu\Scripts\python.exe' -B -c "import importlib.util; assert importlib.util.find_spec('microscopy.gpu_lock'); print('GPU OK')"
   ```

   Confirm `CPU OK:` prints a path inside `D:\NQBLabHub\users\<name>\lab-data-analysis` and `GPU OK` prints with no errors.

3. *(Optional — AI provider login)* In the same terminal, sign into whichever AI CLI they use inside T3:
   - **Claude Code:** `irm https://claude.ai/install.ps1 | iex` then `claude auth login`
   - **Codex (OpenAI):** `codex login`
   - *(You can also configure providers inside T3 Code under **Settings → Providers**.)*
4. Add **`D:\NQBLabHub\users\alice\lab-data-analysis`** as a second T3 project. That's their fork, where they edit and run code on the lab PC from their laptop.

---

## Step 5 — Day-to-Day Guide (Using the Shared Lab Hub & Your Fork)

### 1. Create & protect your Hub folder
1. Open the Lab Hub link (`:8896`) in your browser.
2. Click **+ Add User Folder**, enter your name, set a **password**, and choose who can view your experiments:
   - **Public read-only (default):** Everyone on the Hub can view your experiments in Position Viewer and Data Explorer, but only you (with your password) can add/rename/delete/retry experiments or save reviews.
   - **Private:** Your experiments are hidden and blocked from viewing/exporting unless unlocked with your password.
3. Click **⚙ Folder Access** inside your folder anytime to change your password or switch between Public read-only and Private.
   - *Good to know:* Unlocking lasts **12 hours** in your browser. Five wrong passwords in 1 minute pauses attempts for 60 seconds. Changing a protected folder's password or privacy setting always asks for the current password.

### 2. Run a new experiment (`+ New Experiment`)
- **Step 1 (Type & Folder):** Choose **Microscopy** or **ScanLag**, select your folder, and pick your raw data folder (copy acquisitions into `D:\NQBLabHub\raw\`).
- **Step 2 (Position / Plate Map):**
  - Starts cleanly with only **Condition**. Click `+ Strain`, `+ Notes`, or `+ Replicate` (or type any custom field name) to add columns; click `×` on a column header to remove it.
  - **Bulk fill:** Type a range like `0-9` or `0-7, 12-15` to immediately select those rows (or Shift-click checkboxes), type the value(s), and click **Apply to N selected**. You can also paste directly from Excel/CSV.
- **Step 3 (Analyses & Run):**
  - Pick analyses (e.g. `founder_v2` on GPU, `raw_viewer`, or ScanLag).
  - **Optional custom Omnipose model:** Click **Browse…** to pick a fine-tuned weights file (e.g. from `D:\NQBLabHub\models\`).
  - **Optional Min cell area (px²):** Defaults to `25 px²` (merges tiny split outlines back into neighboring cells; skipped automatically when using pre-computed `masks_dir` unless you enter a number).
  - **Unfocused frames** are automatically detected and marked with dashed vertical lines/bands in Data Explorer charts and ticks/warnings in Position Viewer.

### 3. Test your own fork inside the shared Hub
Your fork at `D:\NQBLabHub\users\<name>\lab-data-analysis` appears automatically in the **Code** dropdown at the top of the Hub:
1. Pick your fork in the **Code** dropdown. **Only your browser** switches — nobody else is affected.
2. **Viewer edits** (`microscopy/position_viewer/web/*` and `explorer.py`): Save your edit in T3 Code and refresh Position Viewer or Data Explorer to see changes immediately.
3. **Analysis edits** (`founder_tracker.py`, `fast_omnipose.py`, `onboarding.py`, ScanLag): Launch an experiment while your fork is selected — the Hub runs your fork's pipeline on the shared GPU and tags the experiment with your branch & commit.
4. **Propose changes to `main`:** When ready, sync with `upstream/main`, push to your fork (`git push`), and open a **Pull Request** on GitHub to `hrappeport-HUJI/lab-data-analysis:main`.
5. **After the lab owner merges a PR:** The owner runs `git pull` in `D:\NQBLabHub\lab-data-analysis` (and restarts the Hub with `D:\NQBLabHub\start-hub.ps1` if Python server files changed) to make it the new lab-wide `main` default.

> **When to use a temporary dev port instead of `:8896`:** Only if you are adding brand-new HTTP endpoints in `server.py` or editing the Hub page itself (`hub.py` / `hub.html`). In that case, start a temporary test server on a separate port like `8900` so you don't interrupt `:8896`.

---

## Reference: Storage Layout on This PC

Everything lives on the SSD under **`D:\NQBLabHub\`**. The old paths still work but should not be used for new work: `D:\microscopy` is a link to the same folder, and `E:\microscopy` on the old hard disk is a backup copy from before the move (2026-12-05).

| Folder | What lives there |
| --- | --- |
| `D:\NQBLabHub\hub\` | Shared Hub database (`hub.sqlite`) and every Hub experiment, in `hub\users\<folder>\<experiment>\` (locked to Hub account + Admins) |
| `D:\NQBLabHub\users\<name>\` | Each member's personal workspace: `lab-data-analysis\` (fork), `data\`, `work\`, `logs\`, `.t3\` |
| `D:\NQBLabHub\raw\` | Raw microscopy / ScanLag acquisitions (copy new ones here; analyses never modify them) |
| `D:\NQBLabHub\models\` | Shared pretrained & fine-tuned models (`bact_phase_omnitorch_0`, `delta\`) |
| `D:\NQBLabHub\lab-data-analysis\` | Production `main` checkout that the Hub runs |
| `D:\NQBLabHub\env`, `env-gpu`, `env-scanlag`, `env-delta3`, `python\` | Shared read-only Python environments (CPU, GPU/Omnipose, ScanLag, DeLTA) and their interpreters |
| `D:\NQBLabHub\work\`, `code\` | Older analysis projects and frozen code exports from before the Hub |
| `D:\NQBLabHub\logs\`, `D:\NQBLabHub\start-hub.ps1` | Hub logs (`hub-stdout.log`, `hub-stderr.log`) and the script that starts/restarts the Hub on port `8896` (stop the running Hub first) |
| `D:\NQBLabHub\link-t3.cmd` | Shortcut for Step 2; runs `lab_pc\link-t3.ps1` from the production checkout |

---

## Quick Troubleshooting

| Problem | How to fix |
| --- | --- |
| **Hub not loading on `:8896`** | Check `D:\NQBLabHub\logs\hub-stderr.log` and restart by running `D:\NQBLabHub\start-hub.ps1`. |
| **My fork isn't in the Hub's Code dropdown** | Make sure `D:\NQBLabHub\users\<name>\lab-data-analysis` finished cloning (Step 4) and click **Refresh** in the Hub. If still missing, an admin can re-run the two `Set-LabAcl` lines for `$hubSid` from Step 1. |
| **Locked out of a Hub folder** | After 5 wrong passwords in a minute, wait 60 seconds and try again. If a password is forgotten, an admin can clear `password_hash` for that user in `D:\NQBLabHub\hub\hub.sqlite`. |
| **Member's T3 environment shows offline on their Mac** | Admin runs `Get-ScheduledTaskInfo -TaskName 'T3 Code Server - <name>'` and checks `D:\NQBLabHub\users\<name>\logs\t3-serve.log`. |
| **Cannot open GPU lock** | Ask an admin to grant lab accounts Modify access on the parent directory and existing lock file as shown in the appendix. The Windows default is `%ProgramData%\lab-microscopy\gpu.lock`. If `LAB_MICROSCOPY_GPU_LOCK` is configured, check the reported path and ensure every account and the Hub runner use that same file. |
| **Job says waiting on GPU lock** | Another GPU analysis is currently running — wait for it to finish; your job will start automatically. |

---

<details>
<summary><b>Appendix (admin, once): Folder permission hardening</b></summary>

An admin runs this once after setting up `D:\NQBLabHub`, and again after moving it. It protects `hub\` (`hub.sqlite` and `.hub_session_secret`), makes the shared Python environments and models read-only for standard accounts, lets every account add acquisitions to `raw\`, and keeps `users\` / `worktrees\` admin-managed. The root itself becomes read-only for standard accounts, so nobody can delete or rename a top-level folder by accident:

```powershell
$hubSid = '*' + (Get-LocalUser -Name 't3').SID.Value
function Set-LabAcl { & icacls.exe @args | Out-Host; if ($LASTEXITCODE -ne 0) { throw 'icacls failed' } }
$root = 'D:\NQBLabHub'
# The default GPU lock is outside the hardened data tree. Lab accounts
# need to create the lock and replace its adjacent holder metadata here.
$lockDir = Join-Path $env:ProgramData 'lab-microscopy'
New-Item -ItemType Directory -Force -Path $lockDir | Out-Null
Set-LabAcl $lockDir /grant '*S-1-5-32-545:(OI)(CI)M' /T
Set-LabAcl $root /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${hubSid}:(OI)(CI)M" '*S-1-5-32-545:(OI)(CI)RX'
Set-LabAcl "$root\hub" /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${hubSid}:(OI)(CI)M"
Set-LabAcl "$root\raw" /grant '*S-1-5-32-545:(OI)(CI)M'
foreach ($p in 'python', 'env', 'env-gpu', 'env-scanlag', 'env-delta3', 'models') {
    $p = Join-Path $root $p
    if (Test-Path -LiteralPath $p) {
        Set-LabAcl $p /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${hubSid}:(OI)(CI)RX" '*S-1-5-32-545:(OI)(CI)RX'
    }
}
foreach ($p in 'users', 'worktrees') {
    $p = Join-Path $root $p
    if (Test-Path -LiteralPath $p) {
        Set-LabAcl $p /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${hubSid}:(OI)(CI)RX" '*S-1-5-32-545:(X)'
    }
}
```
</details>
