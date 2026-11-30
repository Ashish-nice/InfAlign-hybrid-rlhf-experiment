# Builds the end-semester report PDF with a portable LaTeX compiler (Tectonic) and creates the
# submission zip in D:\Ashish\BITS\Courses\RL.
# Run from PowerShell inside this folder:
#   powershell -ExecutionPolicy Bypass -File .\build_submission.ps1
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Here
$OutDir = "D:\Ashish\BITS\Courses\RL"
$ZipName = "CS_F317_Project_Submission_Peddi_Pathak.zip"

# 1. Portable LaTeX compiler (one exe; fetches the LaTeX packages it needs on first use)
$Tools = Join-Path $Here "_tools"
$Tec = Join-Path $Tools "tectonic.exe"
if (-not (Test-Path $Tec)) {
    New-Item -ItemType Directory -Force -Path $Tools | Out-Null
    $Url = "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.15.0/tectonic-0.15.0-x86_64-pc-windows-msvc.zip"
    Write-Host "Downloading Tectonic (portable LaTeX compiler)..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $Url -OutFile (Join-Path $Tools "tectonic.zip") -UseBasicParsing
    Expand-Archive -Path (Join-Path $Tools "tectonic.zip") -DestinationPath $Tools -Force
}

# 2. Compile the report (runs BibTeX automatically; the first run downloads packages, 1-3 minutes)
Write-Host "Compiling the report..."
Push-Location (Join-Path $Here "Submission\Report\latex_source")
& $Tec -X compile main.tex
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "LaTeX compilation failed - see the messages above." }
Pop-Location
Copy-Item -Force (Join-Path $Here "Submission\Report\latex_source\main.pdf") (Join-Path $Here "Submission\Report\EndSem_Report_Peddi_Pathak.pdf")
Remove-Item -Force (Join-Path $Here "Submission\Report\latex_source\main.pdf")

# 3. Zip Report + Presentation + Code
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Zip = Join-Path $OutDir $ZipName
if (Test-Path $Zip) { Remove-Item -Force $Zip }
Compress-Archive -Path (Join-Path $Here "Submission\*") -DestinationPath $Zip
Write-Host ""
Write-Host "Done: $Zip"
Write-Host "Report PDF: $(Join-Path $Here 'Submission\Report\EndSem_Report_Peddi_Pathak.pdf')"
