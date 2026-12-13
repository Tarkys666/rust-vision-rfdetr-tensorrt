param(
    [string]$Model = "test\runs\rfdetr_small_v1\rfdetr-small.onnx",
    [double]$Conf = 0.38,
    [int]$Monitor = 0,
    [switch]$HideHud,
    [switch]$Bench,
    [switch]$NoTrt
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$torchLib = Join-Path $root "test\.venv\Lib\site-packages\torch\lib"
$trtLib = Join-Path $root "test\.venv\Lib\site-packages\tensorrt_libs"
$exe = Join-Path $PSScriptRoot "target\release\rust_overlay.exe"

if (-not (Test-Path $exe)) {
    Write-Error "Executable not found at $exe. Run cargo build --release first."
    exit 1
}

# Expose TensorRT 10 + CUDA 12.6 + cuDNN 9 DLLs from test/.venv
$env:PATH = "$trtLib;$torchLib;$PSScriptRoot\target\release;$env:PATH"

$cliArgs = @(
    "--model", (Join-Path $root $Model),
    "--classes", (Join-Path $root "test\dataset_25class\classes.txt"),
    "--conf", "$Conf",
    "--monitor", "$Monitor"
)
if ($HideHud) { $cliArgs += "--hide-hud" }
if ($Bench)   { $cliArgs += "--bench" }
if ($NoTrt)   { $cliArgs += "--no-trt" }

& $exe @cliArgs
