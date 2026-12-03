# Lab PC & Hub Onboarding Guide

Welcome! This guide walks through adding a new lab member to the shared Windows lab PC so they can:
1. **Work on their own copy (fork) of the code** from T3 Code on their own laptop (Mac or Windows).
2. **Use the shared Lab Hub** (`:8896`) with their own password-protected folder — and switch the Hub into their fork so analyses and viewers run *their* code without affecting anyone else.
3. **Share improvements back** via a GitHub Pull Request, which only the lab owner (`hrappeport-HUJI`) can merge into `main`.

Everything heavy is shared automatically: the 4 TB SSD (`D:\`), the RTX 2080 Ti GPU (with a built-in queue so jobs never collide), 128 GB RAM, pretrained models (`D:\microscopy\models`), and the Python environments (`E:\microscopy\env*`).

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

*What this does:* Creates a separate Windows login for the new member (`t3-<name>`), creates their private folder on `D:\microscopy\users\<name>\`, automatically picks an unused port number for their background T3 server, and sets up Windows to keep their T3 server running automatically.

1. On the lab PC, click the **Start Menu**, type **PowerShell**, right-click **Windows PowerShell**, and choose **Run as administrator**.
2. Copy the block below, **change `'alice'` on line 1** to the new person's short lowercase name (letters/numbers only, e.g. `'alice'`, `'bob'`), and press **Enter**.
3. When prompted, type a Windows password for their account (write it down — you will need it once in Step 2).

```powershell
$name = 'alice'   # <-- CHANGE THIS to the new person's short lowercase name

# --- Nothing below needs editing ---
if ($name -notmatch '^[a-z][a-z0-9-]{0,16}$') { throw 'Use a short lowercase name (letters/numbers only, e.g. alice).' }
$account   = "t3-$name"
$principal = "$env:COMPUTERNAME\$account"
$workspace = "D:\microscopy\users\$name"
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
foreach ($p in 'E:\microscopy\python', 'E:\microscopy\env', 'E:\microscopy\env-gpu', 'E:\microscopy\env-scanlag', 'D:\microscopy\models') {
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
Write-Host "  Assigned port   : $t3Port  (use this number in Step 2)"
```

Keep this Admin PowerShell window open — you'll run one final line in it at the end of Step 3.

---

## Step 2 — Connect the New Member's T3 & GitHub Fork (~5 min)

*What this does:* Opens a window running as the new member, connects the lab PC to **their** T3 account, signs into **their** GitHub account, and downloads **their** fork to `D:\microscopy\users\<name>\lab-data-analysis`.

1. In any PowerShell window on the lab PC, open a new PowerShell window signed in as the new member (replace `alice` with their name and enter the Windows password you just chose):

   ```powershell
   runas.exe /profile /user:".\t3-alice" powershell.exe
   ```

2. In the **new PowerShell window that pops up**, edit the first 5 lines and run:

   ```powershell
   $name       = 'alice'                   # <-- same short name as Step 1
   $t3Port     = 3774                      # <-- the "Assigned port" printed at the end of Step 1
   $githubUser = 'ALICE_GITHUB_USERNAME'   # <-- their GitHub username
   $gitName    = 'Alice Smith'             # <-- their full name (for git commits)
   $gitEmail   = 'alice@example.com'       # <-- their GitHub email

   # --- Nothing below needs editing ---
   $workspace       = "D:\microscopy\users\$name"
   $env:Path        = "$env:USERPROFILE\.local\bin;$env:APPDATA\npm;C:\Program Files\nodejs;C:\Program Files\Git\cmd;" + $env:Path
   $env:T3CODE_PORT = "$t3Port"
   $env:T3CODE_HOST = '127.0.0.1'
   $env:T3CODE_HOME = Join-Path $workspace '.t3'

   # 1. Install T3 and link this PC to the member's own T3 account
   npm.cmd install --global --prefix "$env:APPDATA\npm" t3@0.1.8
   @("T3CODE_PORT=$t3Port", 'T3CODE_HOST=127.0.0.1') |
       Set-Content -LiteralPath (Join-Path $env:T3CODE_HOME 'service.env') -Encoding Ascii
   t3.cmd connect link --headless
   ```

   - **On screen:** A web link and short code will appear.
   - **Action:** The new member opens that link on **their own laptop/phone**, signs into **their T3 account**, and enters the code.

3. Still in the same `t3-<name>` PowerShell window, connect their GitHub fork and verify the shared Python environments:

   ```powershell
   # 2. Sign into the member's GitHub account (opens a short code + link to approve on any device)
   gh auth login --hostname github.com --git-protocol https --web
   gh auth setup-git
   git config --global user.name  $gitName
   git config --global user.email $gitEmail

   # 3. Download their fork and link it to the main lab repo
   $repo = Join-Path $workspace 'lab-data-analysis'
   git clone "https://github.com/$githubUser/lab-data-analysis.git" $repo
   git -C $repo remote add upstream https://github.com/hrappeport-HUJI/lab-data-analysis.git
   git -C $repo checkout -b "$name/dev"

   # 4. Quick check that shared Python & GPU environments work with their fork
   $env:PYTHONPATH = $repo
   $env:CELLPOSE_LOCAL_MODELS_PATH = 'D:\microscopy\models'
   & 'E:\microscopy\env\Scripts\python.exe' -B -c "import microscopy; print('CPU OK:', microscopy.__file__)"
   & 'E:\microscopy\env-gpu\Scripts\python.exe' -B -c "import importlib.util; assert importlib.util.find_spec('microscopy.gpu_lock'); print('GPU OK')"
   ```

   Confirm `CPU OK:` prints a path inside `D:\microscopy\users\<name>\lab-data-analysis` and `GPU OK` prints with no errors.

4. *(Optional — AI provider login)* In the same window, sign into whichever AI CLI they use inside T3:
   - **Claude Code:** `irm https://claude.ai/install.ps1 | iex` then `claude auth login`
   - **Codex (OpenAI):** `codex login`
   - *(You can also configure providers inside T3 Code under **Settings → Providers**.)*

---

## Step 3 — Turn On Their Remote Connection (30 sec)

1. Back in your **Admin PowerShell** window from Step 1, start their background T3 server (replace `alice` with their name):

   ```powershell
   Start-ScheduledTask -TaskName 'T3 Code Server - alice'
   ```

2. **On the new member's laptop (Mac/Windows):**
   - Open **T3 Code** signed into their own T3 account.
   - Select their newly connected lab-PC environment.
   - Add the project folder: **`D:\microscopy\users\alice\lab-data-analysis`**.
   - They can now edit and run code on the lab PC remotely from their Mac!

---

## Step 4 — Day-to-Day Guide (Using the Shared Lab Hub & Your Fork)

### 1. Create & protect your Hub folder
1. Open the Lab Hub link (`:8896`) in your browser.
2. Click **+ Add User Folder**, enter your name, set a **password**, and choose who can view your experiments:
   - **Public read-only (default):** Everyone on the Hub can view your experiments in Position Viewer and Data Explorer, but only you (with your password) can add/rename/delete/retry experiments or save reviews.
   - **Private:** Your experiments are hidden and blocked from viewing/exporting unless unlocked with your password.
3. Click **⚙ Folder Access** inside your folder anytime to change your password or switch between Public read-only and Private.
   - *Good to know:* Unlocking lasts **12 hours** in your browser. Five wrong passwords in 1 minute pauses attempts for 60 seconds. Changing a protected folder's password or privacy setting always asks for the current password.

### 2. Run a new experiment (`+ New Experiment`)
- **Step 1 (Type & Folder):** Choose **Microscopy** or **ScanLag**, select your folder, and pick your raw data folder (put active acquisitions in `D:\microscopy\raw\` or on an attached SSD).
- **Step 2 (Position / Plate Map):**
  - Starts cleanly with only **Condition**. Click `+ Strain`, `+ Notes`, or `+ Replicate` (or type any custom field name) to add columns; click `×` on a column header to remove it.
  - **Bulk fill:** Type a range like `0-9` or `0-7, 12-15` to immediately select those rows (or Shift-click checkboxes), type the value(s), and click **Apply to N selected**. You can also paste directly from Excel/CSV.
- **Step 3 (Analyses & Run):**
  - Pick analyses (e.g. `founder_v2` on GPU, `raw_viewer`, or ScanLag).
  - **Optional custom Omnipose model:** Click **Browse…** to pick a fine-tuned weights file (e.g. from `D:\microscopy\models\`).
  - **Optional Min cell area (px²):** Defaults to `25 px²` (merges tiny split outlines back into neighboring cells; skipped automatically when using pre-computed `masks_dir` unless you enter a number).
  - **Unfocused frames** are automatically detected and marked with dashed vertical lines/bands in Data Explorer charts and ticks/warnings in Position Viewer.

### 3. Test your own fork inside the shared Hub
Your fork at `D:\microscopy\users\<name>\lab-data-analysis` appears automatically in the **Code** dropdown at the top of the Hub:
1. Pick your fork in the **Code** dropdown. **Only your browser** switches — nobody else is affected.
2. **Viewer edits** (`microscopy/position_viewer/web/*` and `explorer.py`): Save your edit in T3 Code and refresh Position Viewer or Data Explorer to see changes immediately.
3. **Analysis edits** (`founder_tracker.py`, `fast_omnipose.py`, `onboarding.py`, ScanLag): Launch an experiment while your fork is selected — the Hub runs your fork's pipeline on the shared GPU and tags the experiment with your branch & commit.
4. **Propose changes to `main`:** When ready, sync with `upstream/main`, push to your fork (`git push`), and open a **Pull Request** on GitHub to `hrappeport-HUJI/lab-data-analysis:main`.
5. **After the lab owner merges a PR:** The owner runs `git pull` in `E:\microscopy\lab-data-analysis` (and restarts the Hub with `D:\microscopy\start-hub.ps1` if Python server files changed) to make it the new lab-wide `main` default.

> **When to use a temporary dev port instead of `:8896`:** Only if you are adding brand-new HTTP endpoints in `server.py` or editing the Hub page itself (`hub.py` / `hub.html`). In that case, start a temporary test server on a separate port like `8900` so you don't interrupt `:8896`.

---

## Reference: Storage Layout on This PC

| Folder | What lives there |
| --- | --- |
| `D:\microscopy\hub\` | Shared Hub database (`hub.sqlite`) and all Hub experiment outputs (locked to Hub account + Admins) |
| `D:\microscopy\raw\` | Active raw microscopy / ScanLag acquisitions (read-only during analysis) |
| `D:\microscopy\models\` | Shared pretrained & fine-tuned models (`bact_phase_omnitorch_0`, `delta\`) |
| `D:\microscopy\users\<name>\` | Each member's personal folder: `lab-data-analysis\` (fork), `data\`, `work\`, `logs\`, `.t3\` |
| `D:\microscopy\caches\`, `D:\microscopy\logs\` | Shared viewer caches and Hub logs (`hub-stdout.log`, `hub-stderr.log`) |
| `D:\microscopy\start-hub.ps1` | Script to start/restart the shared Hub on port `8896` |
| `E:\microscopy\env*`, `E:\microscopy\python` | Shared read-only Python runtimes (CPU, GPU/Omnipose, ScanLag) |
| `E:\microscopy\raw\`, `E:\microscopy\work\` | Deep archive (keep new working data on `D:\`) |

---

## Quick Troubleshooting

| Problem | How to fix |
| --- | --- |
| **Hub not loading on `:8896`** | Check `D:\microscopy\logs\hub-stderr.log` and restart by running `D:\microscopy\start-hub.ps1`. |
| **My fork isn't in the Hub's Code dropdown** | Make sure `D:\microscopy\users\<name>\lab-data-analysis` finished cloning (Step 2) and click **Refresh** in the Hub. If still missing, an admin can re-run the two `Set-LabAcl` lines for `$hubSid` from Step 1. |
| **Locked out of a Hub folder** | After 5 wrong passwords in a minute, wait 60 seconds and try again. If a password is forgotten, an admin can clear `password_hash` for that user in `D:\microscopy\hub\hub.sqlite`. |
| **Member's T3 environment shows offline on their Mac** | Admin runs `Get-ScheduledTaskInfo -TaskName 'T3 Code Server - <name>'` and checks `D:\microscopy\users\<name>\logs\t3-serve.log`. |
| **Job says waiting on GPU lock** | Another GPU analysis is currently running — wait for it to finish; your job will start automatically. |

---

<details>
<summary><b>Appendix (Already completed on this PC): One-time folder permission hardening</b></summary>

This was already run once on this PC to protect `D:\microscopy\hub` (`hub.sqlite` and `.hub_session_secret`), make shared Python/models read-only for standard accounts, and keep `users\` / `worktrees\` roots admin-managed. Kept here for reference in case of a future fresh setup:

```powershell
$hubSid = '*' + (Get-LocalUser -Name 't3').SID.Value
function Set-LabAcl { & icacls.exe @args | Out-Host; if ($LASTEXITCODE -ne 0) { throw 'icacls failed' } }
Set-LabAcl 'D:\microscopy\hub' /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${hubSid}:(OI)(CI)M"
foreach ($p in 'E:\microscopy\python', 'E:\microscopy\env', 'E:\microscopy\env-gpu', 'E:\microscopy\env-scanlag', 'D:\microscopy\models') {
    if (Test-Path -LiteralPath $p) {
        Set-LabAcl $p /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${hubSid}:(OI)(CI)RX" '*S-1-5-32-545:(OI)(CI)RX'
    }
}
foreach ($p in 'D:\microscopy\users', 'D:\microscopy\worktrees') {
    if (Test-Path -LiteralPath $p) {
        Set-LabAcl $p /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${hubSid}:(OI)(CI)RX" '*S-1-5-32-545:(X)'
    }
}
```
</details>
