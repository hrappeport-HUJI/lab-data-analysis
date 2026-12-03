# Shared Windows Lab PC & Hub Onboarding Guide

## Overview & Architecture

The lab PC runs Windows with a 10-core/20-thread Intel Core i9-9900X, 128 GB RAM, and one NVIDIA RTX 2080 Ti (11 GB VRAM). All active work and data live on the 4 TB NVMe SSD (`D:\`), while shared read-only Python environments and deep archives remain on `E:\`.

### How lab members work together

1. **Shared Lab Experiment Hub (`:8896`, started via `D:\microscopy\start-hub.ps1`):**
   - Everyone opens the same Hub to browse, run, review, and explore Microscopy and ScanLag experiments.
   - Experiments are organized into **User Folders**. Each folder can be **password-protected** for writes/reviews and set to either **Public read-only** (anyone on the Hub can view/explore) or **Private** (password required even to view or export).
2. **Independent Fork Development (T3 Code + GitHub Fork + Shared Hub):**
   - Each developer gets a **Standard Windows account** (`t3-<name>`), a separate password-backed Scheduled Task + T3 Connect tunnel on a dedicated loopback port (`3774`, `3775`, …), and their own GitHub fork cloned at `D:\microscopy\users\<name>\lab-data-analysis`.
   - The shared Hub auto-discovers valid checkouts in `D:\microscopy\users\*\lab-data-analysis` (and `D:\microscopy\worktrees\*`) without running `git` inside them.
   - Switching the **Code** dropdown in the Hub header affects **only your browser tab** (`hub_code_source_<port>` cookie): analyses you launch run in a subprocess from your fork's `PYTHONPATH`, and **Position Viewer** / **Data Explorer** load live from your fork on every refresh — while everyone else stays on `main`.
   - When your feature works on real data, push to your fork and open a pull request to `hrappeport-HUJI/lab-data-analysis:main`.

### Storage & Port Layout

| Resource | Where it lives | Access |
| --- | --- | --- |
| Active Hub database & user experiment folders | `D:\microscopy\hub\` (`hub.sqlite`, `users\`, `.hub_session_secret`) | Hub account (`t3`), SYSTEM, Administrators only |
| Active raw acquisitions (read-only during analysis) | `D:\microscopy\raw\` | Read-only during runs |
| Shared models (Omnipose, DeLTA, fine-tuned weights) | `D:\microscopy\models\` (includes `bact_phase_omnitorch_0`, `delta\`) | Read & Execute for all lab accounts |
| Personal workspace per member | `D:\microscopy\users\<name>\` (`lab-data-analysis\`, `data\`, `work\`, `logs\`, `.t3\`) | Member = Modify; `t3` = Read & Execute on `lab-data-analysis\` only |
| Optional shared branch worktrees | `D:\microscopy\worktrees\` | Admin-managed; `t3` = Read & Execute |
| Shared caches & Hub logs | `D:\microscopy\caches\`, `D:\microscopy\logs\` | Hub account (`t3`) & Admins |
| Shared Python runtimes (read-only) | `E:\microscopy\python`, `E:\microscopy\env`, `E:\microscopy\env-gpu`, `E:\microscopy\env-scanlag` | Read & Execute for all lab accounts |
| Deep archive | `E:\microscopy\raw\`, `E:\microscopy\work\` | Archive only; keep new work on `D:\` |
| Ports | Hub: `8896` · Owner T3 (`t3`): default · New members: T3 port `3774`, `3775`, … and optional standalone dev viewer range `8900–8909`, `8910–8919`, … | Disjoint per member |

> **Why `.t3` lives on `D:\`:** `C:\` is a 500 GB OS drive with limited headroom. Setting `T3CODE_HOME=D:\microscopy\users\<name>\.t3` keeps each member's ~2–3 GB of T3 runtime state off `C:\`.

---

## Part 0 — One-Time Lab PC ACL Hardening (Admin, once)

Before onboarding the first additional Windows user, lock down shared directories in an **elevated 64-bit PowerShell** so standard accounts cannot read `.hub_session_secret` / `hub.sqlite`, tamper with shared Python environments, or drop untrusted checkouts into discovery roots:

```powershell
$hubSid = '*' + (Get-LocalUser -Name 't3').SID.Value
function Set-LabAcl {
    & icacls.exe @args | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'icacls failed. Check the path and ACL before proceeding.' }
}

# 1. Lock D:\microscopy\hub (hub.sqlite + .hub_session_secret) to t3, SYSTEM, and Administrators
Set-LabAcl 'D:\microscopy\hub' /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${hubSid}:(OI)(CI)M"

# 2. Shared Python runtimes & models: Read & Execute only for standard users
foreach ($p in 'E:\microscopy\python', 'E:\microscopy\env', 'E:\microscopy\env-gpu', 'E:\microscopy\env-scanlag', 'D:\microscopy\models') {
    if (Test-Path -LiteralPath $p) {
        Set-LabAcl $p /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${hubSid}:(OI)(CI)RX" '*S-1-5-32-545:(OI)(CI)RX'
    }
}

# 3. Lock users\ and worktrees\ roots so only admins can create new top-level member folders
foreach ($p in 'D:\microscopy\users', 'D:\microscopy\worktrees') {
    if (Test-Path -LiteralPath $p) {
        Set-LabAcl $p /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${hubSid}:(OI)(CI)RX" '*S-1-5-32-545:(X)'
    }
}
```

- Confirm `D:\microscopy\models\bact_phase_omnitorch_0` exists (used by `env-gpu` so no account needs access to `C:\Users\t3\.cellpose`).
- Optional: set `MICROSCOPY_ALLOWED_CODE_SOURCES` in the Hub launcher environment to a `;`- or `,`-separated list of checkout paths or Hub IDs if you want an explicit allowlist of forks (`main` always stays listed).

---

## Part 1 — Admin Setup per New Member (~5 min)

### 1. GitHub access
If `hrappeport-HUJI/lab-data-analysis` is private, invite the member under **Settings → Collaborators** (or via `gh api --method PUT "repos/hrappeport-HUJI/lab-data-analysis/collaborators/<githubUser>"`) so they can fork the repo and open PRs. Have them click **Fork** on GitHub to create `https://github.com/<githubUser>/lab-data-analysis`.

### 2. Create Windows account, `D:\` workspace, ACLs & T3 Scheduled Task
Reserve an unused T3 port (e.g. `3774` for the first member, `3775` for the next) and run this block in an **elevated 64-bit PowerShell**, editing `$name` and `$t3Port`:

```powershell
$name      = 'alice'
$t3Port    = 3774

if ($name -notmatch '^[a-z][a-z0-9-]{0,16}$') { throw 'Use a short lowercase account name.' }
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
    throw 'An account, workspace, script or task already exists. Check the allocation.'
}
if (Get-NetTCPConnection -LocalPort $t3Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $t3Port is already in use. Choose another T3 port."
}

$password = Read-Host "Windows password for $principal" -AsSecureString
$member = New-LocalUser -Name $account -Password $password -Description "Lab T3 Code member ($name)" -ErrorAction Stop
$usersGroup = Get-LocalGroup -SID 'S-1-5-32-545'
if ($member.SID.Value -notin (Get-LocalGroupMember -Group $usersGroup).SID.Value) {
    Add-LocalGroupMember -Group $usersGroup -Member $member -ErrorAction Stop
}
$memberSid = '*' + $member.SID.Value
$hubSid    = '*' + (Get-LocalUser -Name 't3').SID.Value

function Set-LabAcl {
    & icacls.exe @args | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'icacls failed. Check the path and ACL before proceeding.' }
}

# Workspace on D:\ (member = Modify; Admins/SYSTEM = Full; Hub account 't3' = RX on repo ONLY)
New-Item -ItemType Directory -Path $workspace -Force -ErrorAction Stop | Out-Null
Set-LabAcl $workspace /inheritance:r /grant:r '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' "${memberSid}:(OI)(CI)M"
foreach ($sub in 'data', 'work', 'logs', '.t3', 'lab-data-analysis') {
    New-Item -ItemType Directory -Path (Join-Path $workspace $sub) -Force -ErrorAction Stop | Out-Null
}
# Allow the shared Hub ('t3') to traverse $workspace and read ONLY their fork checkout
Set-LabAcl $workspace /grant "${hubSid}:(X)"
Set-LabAcl $repoDir   /grant "${hubSid}:(OI)(CI)RX"

# Ensure member has RX on shared Python runtimes and models
foreach ($p in 'E:\microscopy\python', 'E:\microscopy\env', 'E:\microscopy\env-gpu', 'E:\microscopy\env-scanlag', 'D:\microscopy\models') {
    if (Test-Path -LiteralPath $p) {
        Set-LabAcl $p /grant "${memberSid}:(OI)(CI)RX"
    }
}

# Password-backed startup script & Scheduled Task (T3 state kept on D:\)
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
(Get-ScheduledTask -TaskName $task).Principal | Select-Object UserId, LogonType, RunLevel
```

Verify `LogonType` is `Password` and `RunLevel` is `Limited`. Start the task **after** the member finishes Part 2.

---

## Part 2 — New Member First-Time Setup (~5 min)

### 1. Open a shell as `t3-<name>`
Sign in to Windows once as `t3-<name>`, or from an existing session on the lab PC run:

```powershell
runas.exe /profile /user:".\t3-alice" powershell.exe
```

### 2. Install T3 CLI, pair T3 Connect, and clone your fork
Run in that **non-elevated** `t3-<name>` PowerShell (replacing the first five values):

```powershell
whoami
$name        = 'alice'
$t3Port      = 3774
$githubUser  = 'REPLACE_WITH_GITHUB_USERNAME'
$gitName     = 'Alice'
$gitEmail    = 'REPLACE_WITH_GITHUB_EMAIL'

$workspace       = "D:\microscopy\users\$name"
$env:Path        = "$env:USERPROFILE\.local\bin;$env:APPDATA\npm;C:\Program Files\nodejs;C:\Program Files\Git\cmd;" + $env:Path
$env:T3CODE_PORT = "$t3Port"
$env:T3CODE_HOST = '127.0.0.1'
$env:T3CODE_HOME = Join-Path $workspace '.t3'

# 1. Install the lab-approved T3 CLI version and link to your own T3 account
npm.cmd install --global --prefix "$env:APPDATA\npm" t3@0.1.8
t3.cmd --version

$serviceEnv = Join-Path $env:T3CODE_HOME 'service.env'
if (Test-Path -LiteralPath $serviceEnv) { throw 'Existing T3 configuration found.' }
@("T3CODE_PORT=$t3Port", 'T3CODE_HOST=127.0.0.1') | Set-Content -LiteralPath $serviceEnv -Encoding Ascii
t3.cmd connect link --headless
# Open the printed URL on any device (your laptop is fine), sign in with YOUR T3 account, and enter the code.

# 2. Sign in to YOUR GitHub account and clone YOUR fork
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
git config --global user.name  $gitName
git config --global user.email $gitEmail

$repo = Join-Path $workspace 'lab-data-analysis'
git clone "https://github.com/$githubUser/lab-data-analysis.git" $repo
git -C $repo remote add upstream https://github.com/hrappeport-HUJI/lab-data-analysis.git
git -C $repo checkout -b "$name/dev"
git -C $repo status --short --branch
```

### 3. Sign in to your AI provider & verify shared Python environments
In the same `t3-<name>` PowerShell:

```powershell
# Install/sign in to whichever provider(s) you use in T3 Code (use your own subscription/billing):
#   Claude Code:  irm https://claude.ai/install.ps1 | iex; claude auth login
#   Codex:        codex login

# Verify shared CPU/GPU Python & models work with your clone (no need to duplicate ~15 GB envs)
$repo = "D:\microscopy\users\$name\lab-data-analysis"
$env:PYTHONPATH = $repo
$env:CELLPOSE_LOCAL_MODELS_PATH = 'D:\microscopy\models'
$cpu = 'E:\microscopy\env\Scripts\python.exe'
$gpu = 'E:\microscopy\env-gpu\Scripts\python.exe'

& $cpu -B -c "import microscopy; print(microscopy.__file__)"
& $gpu -B -c "import importlib.util; assert importlib.util.find_spec('microscopy.gpu_lock'), 'Missing GPU lock'; print('GPU env OK')"
```

Confirm `microscopy.__file__` points inside `D:\microscopy\users\<name>\lab-data-analysis`.

### 4. Start the Scheduled Task & connect from your laptop
1. Admin runs in elevated PowerShell:
   ```powershell
   Start-ScheduledTask -TaskName 'T3 Code Server - alice'
   ```
2. On your laptop, open **T3 Code**, connect to your new lab-PC environment, and add **`D:\microscopy\users\alice\lab-data-analysis`** as a project.

---

## Part 3 — Day-to-Day Workflow

### A. Using the Shared Lab Hub (`:8896`)

1. **Create & protect your User Folder:**
   - Click **+ Add User Folder**, enter your name, set a **password**, and choose:
     - **Public read-only (default):** everyone on the Hub can view your experiments in Position Viewer and Data Explorer, but cannot create, rename, delete, move, retry, or save reviews.
     - **Private:** hides your experiments from listings and blocks Position Viewer, Data Explorer, exports, and reports until unlocked with your password.
   - Open any existing folder and click **⚙ Folder Access** to set/change its password or toggle Public vs Private.
   - **Access rules to know:**
     - Unlocking lasts **12 hours** per Hub port (scoped to your browser).
     - Five wrong password attempts within 60 seconds pause further attempts for that folder from your IP (`429 Too Many Requests`).
     - Changing a protected folder's password or privacy setting **always requires re-entering the current password** (even if unlocked in the browser).
     - Moving an experiment between folders requires write access to **both** folders.
     - The Hub file browser hides `D:\microscopy\hub\users`, and new experiments cannot point `raw_dir` / `masks_dir` into another user's private Hub folder.

2. **Adding & running an experiment (`+ New Experiment`):**
   - **Step 1 — Type & Folder:** Choose Microscopy or ScanLag, pick your folder, and browse `D:\microscopy\raw\` (or an attached SSD).
   - **Step 2 — Position / Plate Map:**
     - Starts cleanly with `Condition` only. Add optional columns in one click (`+ Strain`, `+ Notes`, `+ Replicate`), add custom field names inline, or click `×` on a header to remove a column.
     - **Bulk fill:** Type a range such as `0-9` or `0-7, 12-15` (immediately checks and highlights matching rows), or Shift-click checkboxes, then fill any non-empty fields and click **Apply to N selected**. You can also paste directly from Excel/CSV.
   - **Step 3 — Analyses & Run:**
     - Pick presets (e.g. `founder_v2` on GPU, `raw_viewer`, or ScanLag).
     - Optional **Custom Omnipose model weights**: browse to any fine-tuned `bact_phase_omni`-architecture weights file (e.g. under `D:\microscopy\models\`).
     - Optional **Min cell area (px²)**: defaults to `25 px²` for Omnipose/threshold runs (merges 8-connected small fragments back into touching neighbors to avoid splitting single cells). For pre-computed `masks_dir`, merging is skipped unless you explicitly enter a cutoff. The effective cutoff is recorded in `onboarding_manifest.json`.
   - **Defocused frames:** Automatically detected during tracking (and computed on demand for older caches) and marked with dashed vertical lines / shaded bands on Explorer time-axis charts and timeline ticks + warning badges in Position Viewer.

### B. Developing & Testing on Your Own Fork via the Shared Hub

Once your fork exists at `D:\microscopy\users\<name>\lab-data-analysis`, it automatically appears in the Hub header's **Code** dropdown (showing `label (branch @ commit) — path`):

1. Select your fork in the **Code** dropdown. Only **your browser** switches to fork mode; the rest of the lab stays on `main`.
2. **Viewer edits (`microscopy/position_viewer/web/*` and `explorer.py`):**
   - Edit files in `D:\microscopy\users\<name>\lab-data-analysis` (via T3 Code or your editor) and refresh Position Viewer or Data Explorer — assets serve with `Cache-Control: no-store` and `explorer.py` reloads automatically whenever any `position_viewer/*.py` file changes.
   - Public image tiles still use browser caching; only fork pages/Explorer and private folders disable caching.
3. **Analysis pipeline edits (`founder_tracker.py`, `fast_omnipose.py`, `onboarding.py`, ScanLag scripts):**
   - Launch a new experiment in your Hub folder while your fork is selected. The Hub runs the worker subprocess with `PYTHONPATH` pointed at your fork, shares the global GPU lock, and records `executed_branch` and `executed_commit` in the manifest and Hub summary.
   - Clicking **Retry** on a failed job reuses its original code source unless you explicitly override it.
4. **Opening a PR to `main`:**
   - Sync with upstream (`git fetch upstream && git rebase upstream/main`), push your branch (`git push -u origin <branch>`), and open a GitHub PR to `hrappeport-HUJI/lab-data-analysis:main`.
5. **When you DO need a separate dev server port (`8900–8909`):**
   - Only if you are adding new HTTP routes in `server.py` or editing the Hub itself (`hub.py` / `hub.html`). Start a temporary viewer/dev server on your assigned port from your clone without touching port `8896`.

### C. Standalone CLI / Agent Session Prompt Template

When running custom scripts or an agent directly in your T3 Code project (`D:\microscopy\users\<name>\lab-data-analysis`):

```text
Use AGENTS.md, skills/microscopy-experiment/SKILL.md and its workflow
reference. My fork is D:\microscopy\users\<name>\lab-data-analysis.
Raw acquisition (read-only): D:\microscopy\raw\<EXPERIMENT> (or D:\microscopy\users\<name>\data\<EXPERIMENT>).
Write configs, caches, logs and outputs under a new directory in
D:\microscopy\users\<name>\work.

Use the shared CPU/GPU interpreters (E:\microscopy\env\Scripts\python.exe and
E:\microscopy\env-gpu\Scripts\python.exe) with PYTHONPATH set to my fork and
CELLPOSE_LOCAL_MODELS_PATH=D:\microscopy\models. Keep the shared GPU lock
enabled (do not set LAB_MICROSCOPY_DISABLE_GPU_LOCK). Run heavy work below
normal priority. For standalone dev servers use port 8900 (leave Hub :8896
alone).
```

---

## Part 4 — Quick Troubleshooting

| Symptom | Check and fix |
| --- | --- |
| Hub unreachable on `:8896` | Check `Get-NetTCPConnection -LocalPort 8896 -State Listen` and read `D:\microscopy\logs\hub-stderr.log`. Restart using `D:\microscopy\start-hub.ps1` (never kill non-python processes). |
| Fork does not appear in Hub **Code** dropdown | Confirm `D:\microscopy\users\<name>\lab-data-analysis\microscopy\position_viewer` exists and that the Hub account (`t3`) has Read & Execute ACL on `lab-data-analysis\` plus Traverse `(X)` on `D:\microscopy\users\<name>`. If `MICROSCOPY_ALLOWED_CODE_SOURCES` is set, add the checkout there. Click **Refresh** in the Hub. |
| Locked out of a Hub folder (`403` / `429`) | After 5 wrong passwords in 60 s, wait up to 60 s for the cooldown. If a password is forgotten, an administrator on the lab PC can reset `password_hash = ''` (and `read_public = 1` if needed) for that user in `D:\microscopy\hub\hub.sqlite`. |
| Scheduled Task or T3 environment offline | Admin runs `Get-ScheduledTaskInfo -TaskName 'T3 Code Server - <name>'` and checks `D:\microscopy\users\<name>\logs\t3-serve.log`. Confirm `LogonType = Password`, `%APPDATA%\npm\t3.cmd` exists, and `T3CODE_HOME` matches `D:\microscopy\users\<name>\.t3`. |
| Waiting on the GPU lock | Another microscopy or ScanLag GPU job is running — let it finish and release the lock cleanly. Keep `LAB_MICROSCOPY_DISABLE_GPU_LOCK` unset. |
| Disk space low | Check `Get-PSDrive C, D, E`. Keep all active outputs, caches, and `.t3` state on `D:\` (4 TB NVMe); only use `E:\` for archive and shared read-only Python envs. |
| Permission denied on shared Python / models | Verify `whoami` and check ACLs with `icacls`. Shared `E:\microscopy\env*` and `D:\microscopy\models` must grant Read & Execute to the member; run Python with `-B` so it never writes `__pycache__` into shared folders. |
