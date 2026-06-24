# Talk2Mind — Kaggle API setup (Windows, KGAT token)
# Usage: .\scripts\setup_kaggle.ps1 -Token "KGAT_your_token_here"

param(
    [string]$Token = $env:KAGGLE_API_TOKEN
)

$ErrorActionPreference = "Stop"
$KaggleDir = Join-Path $env:USERPROFILE ".kaggle"
$TokenFile = Join-Path $KaggleDir "access_token"

if (-not $Token) {
    $Token = Read-Host "Paste your KAGGLE_API_TOKEN (KGAT_...)"
}

New-Item -ItemType Directory -Force -Path $KaggleDir | Out-Null
Set-Content -Path $TokenFile -Value $Token -NoNewline
$env:KAGGLE_API_TOKEN = $Token

Write-Host "Token saved to: $TokenFile"

$python = Join-Path $PSScriptRoot "..\venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

& $python -m pip install kagglesdk -q

Write-Host "Testing API..."
& $python -c @"
from kagglesdk import KaggleClient
from kagglesdk.competitions.types.competition_api_service import ApiListCompetitionsRequest
c = KaggleClient()
r = c.competitions.competition_api_client.list_competitions(ApiListCompetitionsRequest())
print('OK -', r.competitions[0].title if r.competitions else 'connected')
"@

Write-Host "`nDownload datasets:"
Write-Host "  python scripts/download_kaggle_datasets.py"
