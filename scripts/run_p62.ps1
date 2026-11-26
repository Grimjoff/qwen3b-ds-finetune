# P6.2 GPU plan: speculative-decoding baselines, k sweep on the fixed 50-problem latency subset (never on fold B).
# NOT run yet. Start from the repo root when no training/eval job holds the GPU:
#     powershell -ExecutionPolicy Bypass -File scripts\run_p62.ps1
# Resumable: a run whose result (eval_results\spec\<tag>_latest.json) already exists is skipped.
# Already measured in P6.1 (target Instruct_Aligned, k = 4 only) and not repeated here.
#
# Runs (2 targets x 3 drafts x k in {2,4,6,8} = 24, each ~3-6 min incl. model load, plain+spec per problem):
#   targets: unsloth/Qwen2.5-3B-Instruct (base, 16-bit)   and   models/sft-mix-inline-c3b-s42 (R3, final recipe, 16-bit)
#   drafts : prompt lookup | unsloth/Qwen2.5-0.5B-Instruct (bf16) | unsloth/Qwen2.5-1.5B-Instruct (--draft_4bit)
# Estimated total GPU time: about 2 h (range 1.5-3 h); the first 1.5B run downloads ~3 GB from the HF hub.
# Result tags: <target>__<lookup|draft[-4bit]>_k<k>_subset (the 4-bit draft cannot collide with a bf16 draft).

$ErrorActionPreference = "Continue"
$py = ".\.venv\Scripts\python.exe"
$logDir = "runs\_logs"
New-Item -ItemType Directory -Force $logDir | Out-Null

function Invoke-Step {
    param([string]$Name, [string[]]$StepArgs)
    $log = Join-Path $logDir ("p62_" + $Name + ".log")
    Write-Host ("[" + (Get-Date -Format "HH:mm:ss") + "] " + $Name)
    & $py @StepArgs 2>&1 | ForEach-Object { "$_" } | Out-File -Encoding utf8 $log
    Write-Host ("    exit " + $LASTEXITCODE + " -> " + $log)
}

# Step 0: rebuild the merged R3 model from adapters\sft-mix-inline-c3b-s42 (CPU/GPU light, ~2-5 min) and keep it
# at models\sft-mix-inline-c3b-s42 for the whole script; removed in the last step (it is reproducible from the adapter).
$r3 = "sft-mix-inline-c3b-s42"
$r3Dir = "models\$r3"
$r3Built = $false
if (-not (Test-Path $r3Dir)) {
    Invoke-Step "rebuild_r3" @("scripts\rebuild_merged.py", $r3, "--out", $r3Dir, "--verify")
    $r3Built = Test-Path $r3Dir
}

$targets = @("unsloth/Qwen2.5-3B-Instruct")
if (Test-Path $r3Dir) { $targets += $r3Dir } else { Write-Host "R3 model missing, skipping the fine-tuned target" }

# draft spec: name, extra args, tag fragment ("" = prompt lookup)
$drafts = @(
    @{ Name = "lookup"; Args = @("--draft_mode", "prompt_lookup"); Tag = "lookup" },
    @{ Name = "d05";    Args = @("--draft", "unsloth/Qwen2.5-0.5B-Instruct"); Tag = "Qwen2.5-0.5B-Instruct" },
    @{ Name = "d15";    Args = @("--draft", "unsloth/Qwen2.5-1.5B-Instruct", "--draft_4bit"); Tag = "Qwen2.5-1.5B-Instruct-4bit" }
)

foreach ($t in $targets) {
    $tName = Split-Path $t -Leaf
    foreach ($d in $drafts) {
        foreach ($k in 2, 4, 6, 8) {
            $tag = "${tName}__$($d.Tag)_k${k}_subset"
            if (Test-Path "eval_results\spec\${tag}_latest.json") { Write-Host "skip $tag (exists)"; continue }
            $stepArgs = @("scripts\spec_decode_bench.py", "--model", $t) + $d.Args +
                @("--num_draft", "$k", "--scope", "subset", "--crosscheck_hf", "0")
            Invoke-Step ("${tName}_$($d.Name)_k${k}") $stepArgs
        }
    }
}

# Last step: delete the rebuilt R3 copy, but only if this script built it and the adapter still exists.
if ($r3Built -and (Test-Path "adapters\$r3")) {
    Remove-Item -Recurse -Force $r3Dir
    Write-Host "removed $r3Dir (rebuild again with: python scripts\rebuild_merged.py $r3 --out $r3Dir)"
}

# Then on CPU: .\.venv\Scripts\python.exe eval_ds1000.py --generate_report   (adds the rows to BENCHMARK.md)
