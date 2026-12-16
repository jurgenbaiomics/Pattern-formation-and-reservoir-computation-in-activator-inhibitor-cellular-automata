# XMEM-R1-04: execute from the extracted XMEM_R1_04_CONFIRMATION folder.
# Activate your EXISTING conda environment first: conda activate ucl
# No pip install. Do not overwrite the distributed RESULTS_CONFIRM reference.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
Write-Host 'XMEM-R1-04 | FROZEN SOURCE + INDEPENDENT SEEDS'

python run04.py --check-only
if ($LASTEXITCODE -ne 0) { throw 'Frozen protocol preflight failed' }
python run_core_tests.py
if ($LASTEXITCODE -ne 0) { throw 'Frozen 13 core tests failed' }
python -m unittest -v test04.py
if ($LASTEXITCODE -ne 0) { throw 'R1-04 eight tests failed' }
python run04.py --out RESULTS_PC --sources _original
if ($LASTEXITCODE -ne 0) { throw 'Fresh independent-seed experiment failed' }
python verify04.py --out RESULTS_PC
if ($LASTEXITCODE -ne 0) { throw 'Raw-data verifier failed' }
python analyze04.py --out RESULTS_PC --bootstraps 1200
if ($LASTEXITCODE -ne 0) { throw 'Sensitivity/uncertainty analysis failed' }
Get-Content RESULTS_PC\R1_04_VERIFY_RECEIPT.json
Get-Content RESULTS_PC\R1_04_ANALYSIS_RECEIPT.json
Write-Host 'XMEM-R1-04 COMPLETE: RESULTS_PC saved under the extracted project folder'
