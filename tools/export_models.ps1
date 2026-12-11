<#
.SYNOPSIS
Export release models and upstream parity fixtures (developer/CI only).
.DESCRIPTION
Creates a workspace-local Python environment, installs pinned export packages,
and validates all four EpICL variants and Kumo-Epi small against upstream
PyTorch and the pinned Kumo ONNX graph. End users install
the resulting ONNX/JSON release assets with setup.ps1 and do not need Python.
.EXAMPLE
.\tools\export_models.ps1
#>
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw 'Developer model export requires uv (https://docs.astral.sh/uv/).'
    }
    if (-not (Test-Path '.venv\Scripts\python.exe')) {
        uv venv .venv --python 3.12 --managed-python
        if ($LASTEXITCODE -ne 0) { throw 'Python environment creation failed.' }
    }
    uv pip install --python .venv\Scripts\python.exe -r requirements-export.txt `
        --index https://download.pytorch.org/whl/cpu --index https://pypi.org/simple `
        --index-strategy unsafe-best-match
    if ($LASTEXITCODE -ne 0) { throw 'Export dependency installation failed.' }
    # Produce both plain and latent exports, each with upstream parity fixtures.
    foreach ($size in @('small','large')) {
        & .venv\Scripts\python.exe tools\export_epicl.py --output models --size $size
        if ($LASTEXITCODE -ne 0) { throw "ONNX export/parity failed for $size." }
        & .venv\Scripts\python.exe tools\export_epicl.py --output models --size $size --latent
        if ($LASTEXITCODE -ne 0) { throw "Latent ONNX export/parity failed for $size." }
    }
    & .venv\Scripts\python.exe tools\export_epicl.py --output models --size small --kumo-marginals
    if ($LASTEXITCODE -ne 0) { throw 'Kumo-Epi export/parity failed.' }
}
finally {
    Pop-Location
}
