[CmdletBinding()]
param(
    [string]$DatasetRoot = 'datasets/raw/hydrogen_oxygen_nitrogen_v1_calibrated',
    [string]$Config = 'configs/hydrogen_oxygen_nitrogen.yaml',
    [string]$ConvergenceRoot,
    [ValidateRange(1, 61)]
    [int]$Workers = 8,
    [string]$Python = 'python',
    [string]$PilotBaseline
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot

function Invoke-ChemarPython {
    param([string[]]$Arguments)

    & $Python -B -u -X utf8 @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Failed (exit code ${LASTEXITCODE}): $Python $($Arguments -join ' ')"
    }
}

function Read-Report {
    param([string]$Path)

    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
    }
}

function Resolve-ProjectPath {
    param([string]$Path)

    if (![IO.Path]::IsPathRooted($Path)) {
        $Path = Join-Path $project $Path
    }
    [IO.Path]::GetFullPath($Path)
}

Push-Location -LiteralPath $project
try {
    $root = Resolve-ProjectPath $DatasetRoot
    $configPath = Resolve-ProjectPath $Config
    $archive = Join-Path $project 'archive/chemar_convergence/hydrogen_oxygen_nitrogen_v1'
    if (!$ConvergenceRoot) {
        $ConvergenceRoot = if (Test-Path -LiteralPath (Join-Path $archive 'manifest.json') -PathType Leaf) {
            $archive
        } else {
            'archive/chemar_convergence/reference'
        }
    }
    $reference = Resolve-ProjectPath $ConvergenceRoot
    if ($reference -eq $root) {
        throw 'Choose separate paths for the convergence study and the published dataset.'
    }

    $base = @('-m', 'chemar_dataset')
    $run = @('--config', $configPath, '--root', $root)
    $referenceArgs = @('--config', $configPath, '--root', $reference)
    $parallel = @('--workers', "$Workers")

    Write-Host '[1/5] Validate plan and inputs'
    Invoke-ChemarPython ($base + @('plan') + $run)

    Write-Host '[2/5] Calibrate or reuse the convergence study'
    $convergencePath = Join-Path $root 'convergence_report.json'
    $convergence = Read-Report $convergencePath
    if (!$convergence.complete -or !$convergence.passed -or !$convergence.selected_solver) {
        if ($reference -eq $archive -and (Test-Path -LiteralPath (Join-Path $reference 'manifest.json') -PathType Leaf)) {
            Write-Host "Using archived reference runs: $reference"
        } else {
            Invoke-ChemarPython ($base + @('convergence') + $referenceArgs + $parallel)
            Invoke-ChemarPython ($base + @('check-convergence') + $referenceArgs)
        }
        Invoke-ChemarPython ($base + @('calibrate') + $run + @('--convergence-from', $reference))
        $convergence = Read-Report $convergencePath
    }
    if (!$convergence.complete -or !$convergence.passed -or !$convergence.selected_solver) {
        throw "Convergence criteria did not pass. See $convergencePath"
    }

    Write-Host '[3/5] Generate or resume the pilot and check sources'
    Invoke-ChemarPython ($base + @('pilot') + $run + $parallel)
    $pilotPath = Join-Path $root 'pilot_report.json'
    $pilot = Read-Report $pilotPath
    if (!$pilot.passed) { throw "Pilot checks did not pass. See $pilotPath" }

    $sourcePath = Join-Path $root 'source_audit.json'
    $sourceAudit = Read-Report $sourcePath
    $convergenceHash = (Get-FileHash -LiteralPath $convergencePath -Algorithm SHA256).Hash
    if (!$sourceAudit.passed -or $sourceAudit.convergence_report_sha256 -ne $convergenceHash) {
        Invoke-ChemarPython ($base + @('audit-sources') + $run)
        $sourceAudit = Read-Report $sourcePath
    }
    if (!$sourceAudit.passed -or $sourceAudit.convergence_report_sha256 -ne $convergenceHash) {
        throw "Source audit did not pass for this convergence report. See $sourcePath"
    }

    Write-Host '[4/5] Generate or resume the full dataset'
    Invoke-ChemarPython ($base + @('full') + $run + $parallel + @('--confirm-full'))

    Write-Host '[5/5] Verify the published dataset'
    $verify = @('-m', 'chemar_dataset.verify_release', '--root', $root) + $parallel
    if ($PilotBaseline) {
        $verify += @('--pilot-baseline', (Resolve-ProjectPath $PilotBaseline))
    }
    Invoke-ChemarPython $verify
    Write-Host "Verification report: $(Join-Path $root 'release_verification.json')"
}
finally {
    Pop-Location
}
