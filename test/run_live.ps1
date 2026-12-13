param(
    [ValidateSet("rfdetr", "yolo")]
    [string]$Backend = "rfdetr",
    [double]$Conf = 0.38,
    [int]$Monitor = 1,
    [switch]$HideHud
)

$ErrorActionPreference = "Stop"
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "live_overlay.py"

$pyArgs = @($script, "--backend", $Backend, "--conf", "$Conf", "--monitor", "$Monitor")
if ($HideHud) { $pyArgs += "--hide-hud" }

& $venvPy @pyArgs
