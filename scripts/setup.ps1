# One-command Windows setup (PowerShell 5.1+):  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# Needs: Python 3.12+ (`winget install Python.Python.3.12`) and Ollama for Windows (https://ollama.com/download/windows).
param([switch]$Dev)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (Get-Command py -ErrorAction SilentlyContinue) { $py = "py" } else { $py = "python" }
& $py -c "import sys; assert sys.version_info >= (3, 12), 'Python 3.12+ required'"
if (-not (Test-Path .venv)) { & $py -m venv .venv }
$vpy = ".\.venv\Scripts\python.exe"
& $vpy -m pip install -q --upgrade pip
if ($Dev) { & $vpy -m pip install -q -r requirements-dev.txt } else { & $vpy -m pip install -q -r requirements-eval.txt }
if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "Created .env" }
$envs = @{}
Get-Content .env | Where-Object { $_ -match '^\s*[A-Z_]+=' } | ForEach-Object { $k, $v = $_ -split '=', 2; $envs[$k.Trim()] = $v.Trim() }
if (Get-Command ollama -ErrorAction SilentlyContinue) {
  foreach ($m in @($envs["CHEAP_MODEL"], $envs["STRONG_MODEL"])) { if ($m) { ollama pull $m } }
} else {
  Write-Warning "Ollama not found. Install from https://ollama.com/download/windows then re-run."
}
Write-Host "Setup done. Start with:  powershell -ExecutionPolicy Bypass -File scripts\run.ps1"
