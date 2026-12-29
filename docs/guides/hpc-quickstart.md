# HPC quick start on one AMD Instinct MI210

Run a weight-free check first. Then, if you have the Inkling 2 Mini checkpoint,
send one request to a temporary vLLM server on the same compute node. The
[4K profile](../../configs/mini-4k.yaml) runs the target alone. It does not
exercise DSpark, Mooncake or the fused [benchmark](../../README.md#performance-on-one-mi210).

## 1. Stage the image

Use a clean checkout on a permitted Linux build host with Apptainer 1.5+,
disk-backed temporary space and access to the [pinned image](../../src/vllm_cdna2/data/runtime.lock.json)
and [Mooncake wheel](../../src/vllm_cdna2/data/mooncake.lock.json). The build
helper uses fakeroot for non-root users. Keep heavy builds off login nodes.
From the checkout root, run the following in Bash.

~~~bash
git rev-parse HEAD
export SIF="$PWD/vllm-cdna2-0.2.0.sif"
VLLM_CDNA2_SIF="$SIF" bash scripts/build-container.sh --apptainer
sha256sum "$SIF"
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 \
  "$SIF" python /opt/cdna2/smoke.py
~~~

Expect JSON with `runtime` and `profile`. For an offline cluster, transfer the SIF
to shared storage, compare its SHA-256 and export `SIF` again with its absolute
path on the cluster. See [Apptainer setup](../../deploy/apptainer/README.md)
for temporary storage and additional CPU checks.

## 2. Check the allocated GPU and plugin

Follow the [GPU access policy](../../CONTRIBUTING.md#gpu-access). On the project
cluster use only the MI210 partition. Check existing jobs, memory entitlement
and site limits first. The example needs Bash, Apptainer on the compute node,
a compatible ROCm driver and access to `/dev/kfd` and the allocated render node.
The optional request also uses curl and Python 3 on the host.

Save the following as `cdna2-check.sh` in a private shared working directory
outside the checkout. Leave the file unchanged until the job finishes.
The script forwards the device mask from the Slurm step into the container.

~~~bash
set -euo pipefail
: "${SLURM_JOB_ID:?run under Slurm}" "${SLURM_STEP_ID:?use srun}" "${SIF:?export SIF}"
test -r "$SIF"
umask 077
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/cdna2.XXXXXXXX")
server=
cleanup() {
  if [[ -n $server ]]; then
    kill "$server" 2>/dev/null || true
    wait "$server" || true
  fi
  rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 1' INT TERM

for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
  if [[ -v $key ]]; then export "APPTAINERENV_$key=${!key}"; fi
done
run=(apptainer exec --cleanenv --rocm --bind "$work:/scratch"
     --env HF_HUB_OFFLINE=1,HF_HOME=/scratch/hf,VLLM_CACHE_ROOT=/scratch/vllm
     --env TRITON_CACHE_DIR=/scratch/triton,TORCHINDUCTOR_CACHE_DIR=/scratch/inductor)
"${run[@]}" "$SIF" python -c '
import torch
from vllm_cdna2.plugin import capability
devices = capability(torch)
print(devices)
if len(devices) != 1 or not devices[0]["supported"] or "MI210" not in devices[0]["name"]:
    raise SystemExit("Check the MI210 allocation and device mask")
'
"${run[@]}" "$SIF" python /opt/cdna2/smoke.py --gpu
[[ ${1:-} == mini ]] || exit 0

: "${WEIGHTS:?export the absolute path to the Mini snapshot}"
test -r "$WEIGHTS/config.json"
port=$((18000 + SLURM_JOB_ID % 10000))
url="http://localhost:$port"
model="mini-$SLURM_JOB_ID"
"${run[@]}" --bind "$WEIGHTS:/models:ro" "$SIF" vllm serve /models \
  --config /opt/cdna2/configs/mini-4k.yaml --port "$port" --served-model-name "$model" &
server=$!
request=(curl --noproxy '*' -fsS)
for attempt in {1..120}; do
  kill -0 "$server"
  if "${request[@]}" --max-time 2 "$url/health" >/dev/null 2>&1; then
    "${request[@]}" --max-time 90 "$url/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello\"}],\"max_tokens\":32}" \
      | python3 -c '
import json, sys
reply = json.load(sys.stdin)
if reply["model"] != sys.argv[1] or not reply["choices"] or reply["usage"]["completion_tokens"] < 1:
    raise SystemExit("No generated tokens from the expected model")
print(reply["usage"])
' "$model"
    exit 0
  fi
  sleep 5
done
echo "Server did not become ready" >&2
exit 1
~~~

Submit from that directory with `SIF` exported. Use a fresh shell without
inherited container overrides. Add your site's account and memory options as
needed. The time limits below are example budgets.

~~~bash
sbatch --partition=MI210 --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 \
  --time=00:10:00 --no-requeue --output=probe-%j.log \
  --wrap='srun --ntasks=1 bash cdna2-check.sh'
~~~

Use the job ID printed by `sbatch` to check `sacct -j JOB_ID --format=JobID,State,ExitCode` and `probe-<job-id>.log`. Expect one MI210 with
`arch` set to `gfx90a`, then [plugin probe](../../src/vllm_cdna2/plugin.py)
JSON with `vllm`, `models`, `quantization` and `parsed_profiles`.
This checks registration and argument parsing without loading weights.

## 3. Optional offline request

On a connected staging host, use the Hugging Face CLI to download the complete
[locked snapshot](../../src/vllm_cdna2/data/models.lock.json) outside Git.
Keep its tokenizer and original weight files together.

~~~bash
export WEIGHTS="$PWD/inkling2-mini"
hf download thinkingmachines/Inkling-2-Mini \
  --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --local-dir "$WEIGHTS"
~~~

After transfer, export `WEIGHTS` and `SIF` with their cluster paths. Check
the target files on a CPU worker before reserving a GPU. This reads about
20 GB. The [checker](../../src/vllm_cdna2/catalog.py) skips the optional
`mtp.safetensors` draft file.

~~~bash
apptainer exec --cleanenv --bind "$WEIGHTS:/models:ro" \
  --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 "$SIF" \
  vllm-cdna2 doctor --checkpoint /models --verify-sha
~~~

After the probe passes and `checkpoint_errors` is empty, submit from the
shared working directory.

~~~bash
sbatch --partition=MI210 --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 \
  --time=00:30:00 --no-requeue --output=mini-%j.log \
  --wrap='srun --ntasks=1 bash cdna2-check.sh mini'
~~~

Look for a successful exit and a positive `completion_tokens` count in
`mini-<job-id>.log`. The server binds to loopback via the YAML. The script
stops it and removes the temporary cache on exit. Cancel a running job with
`scancel JOB_ID`. A successful request checks the serving path only.

## If a check fails

- **Wrong or missing device** — check the partition, Slurm GPU binding, render
  permissions and host ROCm compatibility. Never clear the scheduler mask.
  The [MI250 and MI250X](https://instinct.docs.amd.com/projects/system-acceptance/en/latest/gpus/mi250.html) expose two logical devices per module.
  A single visible die does not give a process the full 128 GiB.
- **Plugin import or profile error** — check the SIF digest and runtime version.
  Use the plugin image built above. A site's stock vLLM module may use different
  APIs. See the [runtime settings](architecture.md).
- **Startup failure** — check the first worker error, local snapshot, writable
  scratch space and port availability. For Nano, follow the
  [separate tokenizer and 4K requirements](../research/2026-12-20-nano-4k.md#final-audit).
  Changing only the Mini checkpoint path will fail.

For a reproducible report, include the commit, image digest, GPU model and
visible count, profile, checkpoint revision, exit status and first failing
stage. Remove credentials, hostnames, personal paths and private prompts.
