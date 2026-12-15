param(
    [Parameter(Mandatory)][string]$OutputRoot,
    [string[]]$Methods = @("standard","advanced","candidate"),
    [string[]]$Modes = @("txt","ocr")
)
$ErrorActionPreference = "Stop"
$cases = @(
    @{ Name="paper"; Pattern="PaperOrchestrator*.pdf"; Pages=@(15) },
    @{ Name="sci"; Pattern="2026_scifig*.pdf"; Pages=@(5,6,7,21) }
)
New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
$failed = @()
foreach ($method in $Methods) {
    foreach ($mode in $Modes) {
        foreach ($case in $cases) {
            $pdf = @(Get-ChildItem -File -Filter $case.Pattern)
            if ($pdf.Count -ne 1) { throw "Expected one PDF for $($case.Name)" }
            $dir = Join-Path $OutputRoot "$($case.Name)-$method-$mode"
            if ((Test-Path -LiteralPath $dir) -or (Test-Path -LiteralPath "$dir.log")) { throw "Existing run $dir" }
            $arguments = @("-B","tools/compare_pdf_pipeline.py",('"' + $pdf[0].FullName + '"'),('"' + $dir + '"'),$method,$mode) + $case.Pages
            $timer = [Diagnostics.Stopwatch]::StartNew()
            $originalPath = $env:PYTHONPATH
            try {
                $env:PYTHONPATH = "$PWD;$PWD/../DocVortex"
                $process = Start-Process -FilePath ".venv/Scripts/python.exe" -ArgumentList $arguments -Wait -PassThru -WindowStyle Hidden -RedirectStandardOutput "$dir.log" -RedirectStandardError "$dir.err"
            } finally {
                $env:PYTHONPATH = $originalPath
            }
            $record = @{ seconds=$timer.Elapsed.TotalSeconds; exitCode=$process.ExitCode }
            $record | ConvertTo-Json | Set-Content -Encoding utf8 "$dir.stats.json"
            Write-Output "$dir $($record | ConvertTo-Json -Compress)"
            if ($process.ExitCode -ne 0 -or !(Test-Path -LiteralPath "$dir/markdown.md")) { $failed += $dir }
        }
    }
}
if ($failed.Count) { throw "Failed runs: $failed" }
