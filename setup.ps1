param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

function Require-Command($Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required tool '$Name' was not found on PATH."
    }
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Require-Command $Python
    & $Python -m pipeline.gpu_check --python-only
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Creating Python virtual environment in .venv..."
    & $Python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv" }
}

$VenvPython = ".\.venv\Scripts\python.exe"
& $VenvPython -m pipeline.gpu_check --driver-only
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Require-Command git
Require-Command npm

Write-Host "Installing CUDA-enabled PyTorch (cu128)..."
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip" }

& $VenvPython -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "Failed to install CUDA PyTorch" }

Write-Host "Installing bundled FFmpeg and verifying NVIDIA hardware..."
& $VenvPython -m pipeline.fetch_models --ffmpeg-only
if ($LASTEXITCODE -ne 0) { throw "Bundled FFmpeg provisioning failed" }
& $VenvPython -m pipeline.gpu_check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Installing Python dependencies from requirements.txt..."
& $VenvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Failed to install requirements.txt" }

Write-Host "Building Studio frontend..."
Push-Location studio_app
try {
    npm ci
    if ($LASTEXITCODE -ne 0) { throw "npm ci failed" }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build failed" }
} finally {
    Pop-Location
}

Write-Host "Provisioning external models, LR-ASD, and local runtimes..."
& $VenvPython -m pipeline.fetch_models --cuda-runtime --with-runtime
if ($LASTEXITCODE -ne 0) { throw "Model/runtime provisioning failed" }

New-Item -ItemType Directory -Force -Path "input", "work" | Out-Null
