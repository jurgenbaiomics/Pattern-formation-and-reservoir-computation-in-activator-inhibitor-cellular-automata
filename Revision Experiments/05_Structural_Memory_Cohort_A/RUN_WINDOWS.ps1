# XMEM-R1-03: run in a PowerShell where the ucl Conda environment is active.
# All new outputs go to RESULTS_WINDOWS (no prior data modified).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
python -m unittest -v test_fresh_xmem.py
if ($LASTEXITCODE -ne 0) { throw "Source/protocol test failure" }
python fresh_xmem.py --out RESULTS_WINDOWS --sources _original
if ($LASTEXITCODE -ne 0) { throw "Fresh experiment failed" }
python verify_results.py --out RESULTS_WINDOWS
if ($LASTEXITCODE -ne 0) { throw "Raw-data audit failed" }
Write-Host "Fresh experiment and raw-data audit both PASS: $PSScriptRoot\RESULTS_WINDOWS"
