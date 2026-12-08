param(
    [switch]$SkipVLM,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

function Require-Command($Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required tool '$Name' was not found on PATH."
    }
}

Require-Command $Python
Require-Command git
Require-Command npm

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating Python virtual environment in .venv..."
    & $Python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv" }
}

$VenvPython = (Resolve-Path ".venv\Scripts\python.exe").Path

Write-Host "Installing CUDA-enabled PyTorch (cu128)..."
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip" }

& $VenvPython -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "Failed to install CUDA PyTorch" }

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
$FetchArgs = @("-m", "pipeline.fetch_models", "--cuda-runtime", "--with-runtime")
if ($SkipVLM) {
    $FetchArgs += "--skip-vlm"
}
& $VenvPython @FetchArgs
if ($LASTEXITCODE -ne 0) { throw "Model/runtime provisioning failed" }

New-Item -ItemType Directory -Force -Path "input", "work" | Out-Null

Write-Host "Verifying CUDA availability..."
& $VenvPython -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Ready:', torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "CUDA verification failed" }
