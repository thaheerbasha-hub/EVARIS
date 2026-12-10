$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $ScriptDir
Write-Host "Starting Mark LVII Assistant..." -ForegroundColor Cyan
& "$ScriptDir\.venv\Scripts\python.exe" "$ScriptDir\main.py"
