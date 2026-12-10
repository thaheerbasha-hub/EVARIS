$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $ScriptDir
Write-Host "Starting EVARIS Assistant..." -ForegroundColor Cyan
& "$ScriptDir\.venv\Scripts\python.exe" "$ScriptDir\main.py"
