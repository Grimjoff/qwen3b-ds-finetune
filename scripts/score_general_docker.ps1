# Score sanitized + raw HumanEval+/MBPP+ samples in the official evalplus image (Linux sandbox).
# Usage (repo root, Docker Desktop running):
#   python eval_general.py --sanitize eval_results/general/<tag>      # on the host, per run
#   .\scripts\score_general_docker.ps1 eval_results/general/<tag> [more dirs...]
param([Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)][string[]]$Dirs)
# "Continue", not "Stop": in Windows PowerShell 5.1 any native stderr line (e.g. docker info warnings,
# evalplus progress) becomes a terminating error under "Stop". Failures are caught via $LASTEXITCODE.
$ErrorActionPreference = "Continue"
docker info *> $null
if ($LASTEXITCODE -ne 0) { throw "Docker daemon not running: start Docker Desktop first." }
foreach ($d in $Dirs) {
    $rel = ($d -replace "\\", "/").TrimEnd("/")
    docker run --rm -v "${PWD}:/work" -w /work --entrypoint python ganler/evalplus:latest eval_general.py --score $rel
    if ($LASTEXITCODE -ne 0) { throw "scoring failed for $d" }
}
python eval_general.py --report
