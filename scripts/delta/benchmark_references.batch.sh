#!/usr/bin/env bash
# Arguments are supplied by the budgeted Delta launcher.
set -euo pipefail
umask 077
if [[ $# != 7 || -z ${SLURM_JOB_ID:-} || $6 != --shutdown-margin ]]; then
    echo "Expected one budgeted benchmark allocation and its shutdown margin" >&2
    exit 2
fi
code=$1
data=$2
python=$3
suite=$4
runtime=$5
margin=$7
if [[ $code != /* || $data != /* || $data == / || $suite != "$data/suite.json" \
    || ! -r $suite || $python != /* || ! -x $python \
    || ! $runtime =~ ^[1-9][0-9]*$ || ! $margin =~ ^[1-9][0-9]*$ \
    || ! ${SLURM_CPUS_PER_TASK:-} =~ ^([1-9]|1[0-6])$ ]]; then
    echo "Invalid benchmark allocation arguments" >&2
    exit 2
fi
export PATH=/usr/bin:/bin
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONHOME
export PYTHONPATH="$code/src" PYTHONUNBUFFERED=1
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 VPML_JAX_BACKEND=gpu
cd -- "$code"
runtime=$("$python" "$code/scripts/delta/budget.py" worker-seconds "$runtime" "$margin")
exec /usr/bin/srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus-per-task=1 \
    --kill-on-bad-exit=1 --export=ALL "$python" -m vpml.cli.benchmark_references \
    run --out "$data" --max-seconds "$runtime" --backend gpu
