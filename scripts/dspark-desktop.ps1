# Reproduce the local study in a fresh worktree run directory. No device commands.
param(
    [Parameter(Mandatory)][string]$InputRoot,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Name,
    [string]$HistoricalComparison
)
$ErrorActionPreference = 'Stop'
$orig = (Resolve-Path -LiteralPath $InputRoot).Path
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$run = "runs/$Name"
if (Test-Path -LiteralPath $run) { throw "Choose a fresh run name" }
New-Item -ItemType Directory -Path $run | Out-Null
$py = "$orig/staging/dflash-cpu/Scripts/python.exe"
$ctl = "$orig/.venv/Scripts/python.exe"
$ck = "$orig/staging/mini-fcd43a4"
$mtp = "$orig/staging/dspark-mini-mtp"
$vllmVersion = (Get-Content -Raw -LiteralPath "cdna2/data/runtime.lock.json" | ConvertFrom-Json).vllm
$up = "$orig/staging/vllm-$vllmVersion"
$manifest = "configs/dspark-workloads.json"
$site = "$run/measured/site"
$env:PYTHONPATH = "$PWD;$PWD/tests"
$env:HF_HOME = "$PWD/$run/hf"
$env:PYTHONDONTWRITEBYTECODE = $env:UV_OFFLINE = $env:PIP_NO_INDEX = "1"
$env:HF_HUB_OFFLINE = $env:TRANSFORMERS_OFFLINE = $env:VLLM_NO_USAGE_STATS = "1"
$env:CUDA_VISIBLE_DEVICES = $env:HIP_VISIBLE_DEVICES = ""
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "4"

function Invoke-DesktopCheck($Label, $Python, [string[]]$Arguments) {
    Write-Output "Running $Label"
    $Arguments | ConvertTo-Json | Set-Content -LiteralPath "$run/$Label.argv.json"
    & $Python -B -u @Arguments *> "$run/$Label.log"
    if ($LASTEXITCODE -ne 0) { throw "Inspect $run/$Label.log" }
}

git rev-parse HEAD | Set-Content -LiteralPath "$run/checkout.txt"
Invoke-DesktopCheck versions $py @('-c', 'import sys,cdna2,importlib.metadata as m; from pathlib import Path; print(sys.version,cdna2.__file__); assert Path(cdna2.__file__).resolve().is_relative_to(Path.cwd()); print({x:m.version(x) for x in ["torch","transformers","tokenizers","numpy","safetensors","pytest"]})')
foreach ($build in 'measured','measured-repeat','mini-parity') {
    $profile = if ($build -eq 'measured-repeat') {'measured'} else {$build}
    Invoke-DesktopCheck $build $py @('-m','cdna2.stage','--offline','--profile',$profile,'--output',"$run/$build")
}
$first = Get-Content -Raw "$run/measured/build.json" | ConvertFrom-Json
$second = Get-Content -Raw "$run/measured-repeat/build.json" | ConvertFrom-Json
if ($first.site_hash -ne $second.site_hash -or $first.wheel_sha256 -ne $second.wheel_sha256) {
    throw 'Nonreproducible measured build'
}
$study = @('-m','cdna2.dspark_cpu','--checkpoint',$ck,'--mtp',$mtp,'--site',$site,'--manifest',$manifest,'--steps','2')
Invoke-DesktopCheck pilot $py ($study + @('--case','lake','--output',"$run/pilot"))
# Preserve partial failures and replay every completed case, including divergences.
& $py -B -u @study --output "$run/study" *> "$run/study.log"
$studyCode = $LASTEXITCODE
& $py -B -u scripts/dspark-greedy.py --checkpoint $ck --comparison "$run/study" --manifest $manifest --output "$run/greedy" *> "$run/greedy.log"
$replayCode = $LASTEXITCODE
Invoke-DesktopCheck summary $py @('-m','scripts.dspark_summary',$manifest,"$run/study","$run/greedy","$run/summary.json")
Invoke-DesktopCheck weighted $py @('-m','scripts.dspark_weighted_cache','--checkpoint',$ck,'--mtp',$mtp,'--site',$site,'--output',"$run/weighted.json")
Invoke-DesktopCheck render $py @('-m','scripts.dspark_workloads',$manifest,$up,$ck,"$run/inputs.json")
Invoke-DesktopCheck hybrid $py @('-m','scripts.dspark_cache_cpu',$up,"$run/hybrid.json")
Invoke-DesktopCheck slots $py @('-m','scripts.dspark_slots',$up,"$run/slots.json")
Invoke-DesktopCheck skip $py @('-m','scripts.dspark_skip',$up,"$run/skip-observed")
Invoke-DesktopCheck compat $ctl @('-m','cdna2.compat',$up,'--site',$site)
Invoke-DesktopCheck compat-parity $ctl @('-m','cdna2.compat',$up,'--site',"$run/mini-parity/site")
Invoke-DesktopCheck original-plan $ctl @('scripts/parity-handoff.py','plan')
Invoke-DesktopCheck original $ctl @('scripts/dspark-rehearse.py','--method','dspark',"$run/original")
Invoke-DesktopCheck fake $ctl @('-m','scripts.dspark_fake',"$run/rehearsal",'--inputs',"$run/inputs.json")
Invoke-DesktopCheck dry-eager $ctl @('-m','scripts.dspark_device')
Invoke-DesktopCheck dry-cache $ctl @('-m','scripts.dspark_device','--probe')
Invoke-DesktopCheck hypothetical $ctl @('-m','scripts.dspark_cost','hypothetical','configs/dspark-hypothetical.json',"$run/hypothetical.json")
if ($HistoricalComparison) {
    Invoke-DesktopCheck historical $py @('-m','scripts.dspark_cost','historical',$HistoricalComparison,"$run/historical.json")
}
Invoke-DesktopCheck targeted $ctl @('-m','pytest','--tier','cpu','-q','tests/tiers/cpu/test_dspark_desktop.py','tests/tiers/cpu/test_mini_parity.py','--basetemp',"$run/tmp-targeted")
Invoke-DesktopCheck cpu-final $ctl @('-m','pytest','--tier','cpu','-q','--basetemp',"$run/tmp-cpu-final",'--junitxml',"$run/cpu-final.xml")
Invoke-DesktopCheck draft-final $py @('-m','pytest','--tier','draft_cpu','-q','--basetemp',"$run/tmp-draft-final",'--junitxml',"$run/draft-final.xml")
$env:PYTHONPATH = "$PWD/$site"
Invoke-DesktopCheck source $py @('scripts/dspark-check.py','--source',$up,'--site',$site,'--output',"$run/source.json")
if ($studyCode -or $replayCode) { throw "Study or replay divergence. Inspect $run/summary.json" }
