param(
    [string]$Model = "",
    [string]$Image = "",
    [string]$Reasoning = "low",
    [switch]$Structured,
    [switch]$ListModels
)

$ErrorActionPreference = "Stop"
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "test_models.py"

if (-not (Test-Path $venvPy)) {
    Write-Error "Virtualenv not found at $venvPy"
    exit 1
}

$pyArgs = @($script)
if ($ListModels) { $pyArgs += "--list-models" }
if ($Model)      { $pyArgs += @("--model", $Model) }
if ($Image)      { $pyArgs += @("--image", $Image) }
if ($Reasoning)  { $pyArgs += @("--reasoning", $Reasoning) }
if ($Structured) { $pyArgs += "--structured" }

& $venvPy @pyArgs
