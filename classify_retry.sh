set -euo pipefail
source /mnt/ddn/prod-runs/gson/math-collection/.venv/bin/activate
export HF_HOME=/mnt/ddn/prod-runs/gson/math-collection/.cache/hf
export HF_HUB_DISABLE_TELEMETRY=1
export TRANSFORMERS_CACHE=/mnt/ddn/prod-runs/gson/math-collection/.cache/hf
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export TRITON_DISABLE_AUTO_FP8=1
export VLLM_USE_V1=1
export VLLM_ENABLE_LOGGING=1
cd /mnt/ddn/prod-runs/gson/math-collection
/mnt/ddn/prod-runs/gson/math-collection/.venv/bin/python /mnt/ddn/prod-runs/gson/math-collection/classify_questions_vllm.py   --input-path /mnt/ddn/prod-runs/gson/math-collection/seeds/TR-290k-first5.csv   --text-column problem   --model deepseek-ai/DeepSeek-V3.2-Speciale   --output-dir /mnt/ddn/prod-runs/gson/math-collection/runs/classify_ds   --repo-id amphora/math-collection   --split-name metadata   --batch-size 5   --max-rows 5   --tensor-parallel-size 8   --dtype bfloat16   --max-model-len 4096   --max-num-seqs 1   --gpu-memory-utilization 0.65   --swap-space 16   --enforce-eager   --skip-hf-upload
