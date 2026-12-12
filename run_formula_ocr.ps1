$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$envPython = if ($env:FORMULA_OCR_CONDA_ENV) {
    Join-Path $env:FORMULA_OCR_CONDA_ENV "python.exe"
} elseif (Test-Path -LiteralPath (Join-Path $root ".venv\Scripts\python.exe")) {
    Join-Path $root ".venv\Scripts\python.exe"
} else {
    "C:\D\anaconda3\envs\formula_ocr\python.exe"
}
if (Test-Path $envPython) {
    & $envPython -m formula_ocr_app.app
} else {
    python -m formula_ocr_app.app
}
