#!/usr/bin/env bash
# Request protocol only. No Slurm submission or worker startup.
set -euo pipefail
umask 077
exec python -m scripts.mini_1m "$@"
