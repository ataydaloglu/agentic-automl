# Run one experiment group (4 datasets, budget 20, seed 0) with extra run_agent.py flags.
# Usage: .\scripts\run_group.ps1 -Tag 0.5b-no-hints -Flags "--backend transformers"
param([string]$Tag, [string]$Flags = "", [string[]]$Datasets = @("sonar", "phoneme", "concrete_strength", "kin8nm"))
$root = Split-Path -Parent $PSScriptRoot
foreach ($d in $Datasets) {
    "=== $Tag $d"
    $args_ = @("$root\scripts\run_agent.py", "--dataset", $d, "--budget", "20", "--seed", "0", "--tag", $Tag) + ($Flags -split " " | Where-Object { $_ })
    & "$root\.venv\Scripts\python.exe" @args_ 2>&1 | Select-Object -Last 5
}
