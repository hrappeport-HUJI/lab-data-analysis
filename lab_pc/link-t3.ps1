# Link a lab member's T3 server on the lab PC to their own T3 account (Step 2 of docs/multi_user_onboarding.md).
# Run it signed in to Windows as the member (t3-<name>). Name and port come from the account name and
# C:\T3\run-t3-<name>.ps1, which the admin step created, so nothing needs typing.
# Shortcut on the lab PC: type  D:\NQBLabHub\link-t3  in PowerShell.
param([string]$name, [int]$t3Port)
$ErrorActionPreference = 'Stop'

if (-not $name) {
    if ($env:USERNAME -notmatch '^t3-(.+)$') { throw "Sign in to Windows as the member's t3-<name> account first (now: $env:USERNAME)." }
    $name = $Matches[1]
}
if (-not $t3Port) {
    $launcher = "C:\T3\run-t3-$name.ps1"
    if ((Get-Content -LiteralPath $launcher -Raw) -match "T3CODE_PORT\s*=\s*'(\d+)'") { $t3Port = [int]$Matches[1] }
    else { throw "Could not read the port from $launcher. Did the admin step (Step 1) finish?" }
}
Write-Host "Member: $name   T3 port: $t3Port" -ForegroundColor Cyan

$workspace       = "D:\NQBLabHub\users\$name"
$env:Path        = "$env:USERPROFILE\.local\bin;$env:APPDATA\npm;C:\Program Files\nodejs;C:\Program Files\Git\cmd;" + $env:Path
$env:T3CODE_PORT = "$t3Port"
$env:T3CODE_HOST = '127.0.0.1'
$env:T3CODE_HOME = Join-Path $workspace '.t3'

if (-not (Test-Path "$env:APPDATA\npm\t3.cmd")) {
    npm.cmd install --global --prefix "$env:APPDATA\npm" t3@0.1.8
}
@("T3CODE_PORT=$t3Port", 'T3CODE_HOST=127.0.0.1') |
    Set-Content -LiteralPath (Join-Path $env:T3CODE_HOME 'service.env') -Encoding Ascii

Write-Host "`nA link and a short code appear below. Open the link on your phone or laptop," -ForegroundColor Yellow
Write-Host "sign in to YOUR T3 account and type the code. Keep this window open until it says it is linked." -ForegroundColor Yellow
t3.cmd connect link --headless
