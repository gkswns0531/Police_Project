#!/bin/bash

# 단일 모델 실행 스크립트 - 메모리 안전성 보장

set -e

if [ "$#" -ne 1 ]; then
    echo "사용법: $0 <model_name>"
    echo ""
    echo "사용 가능한 모델들:"

    echo "  gpt_oss_120b "
    echo "  gpt_oss_20b "  

    echo "  lg_exaone_4_32b "
    echo "  exaone_deep_32b "
    echo "  exaone_3_5_32b_instruct "
    echo "  exaone_3_5_7_8b_instruct "

    echo "  qwen3_30b_thinking "
    echo "  qwen3_30b_instruct " 
    echo "  qwen3_32b "
    echo "  qwen3_14b "

    echo "  qwen2_5_32b_instruct "
    echo "  qwen2_5_32b "
    echo "  qwen2_5_14b_instruct "
    echo "  qwen2_5_14b "

    # echo "  llama_3_3_70b_instruct "
    echo "  llama_3_2_3b_instruct "
    echo "  llama_3_1_8b_instruct "
    echo ""
    echo "예시:"
    echo "  $0 qwen2_5_14b_instruct"
    exit 1
fi

MODEL_NAME=$1

echo "=== 단일 모델 실행: $MODEL_NAME ==="
echo " 메모리 최적화 모드: GPU 사용률 0.9"
echo " 최적화: TTFT/TPS 성능 측정 포함"

# 가상환경 활성화 (존재하는 경우)
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# CUDA 확인
echo "Checking CUDA availability..."
python -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
"

# GPU 메모리 정리
echo "Clearing GPU memory before execution..."
python -c "
import torch
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.ipc_collect()
    print('GPU memory cleared')
"

# Python 가비지 컬렉션
python -c "import gc; gc.collect()"

# 메모리 상태 확인
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk '{printf "GPU Memory: %d/%d MB (%.1f%% used)\n", $1, $2, $1/$2*100}'

echo ""
echo "Starting single model execution..."
echo "Model: $MODEL_NAME"
echo "GPU Memory Utilization: 0.9"
echo ""

# 단일 모델 실행
python main_pipeline.py --models "$MODEL_NAME" --gpu-memory-utilization 0.9

echo ""
echo "=== 실행 완료: $MODEL_NAME ==="

# 결과 확인
if [ -d "model_outputs/${MODEL_NAME}_output" ]; then
    echo ""
    echo "Generated files:"
    ls -la "model_outputs/${MODEL_NAME}_output/"
fi

if [ -f "performance_results/${MODEL_NAME}_performance.json" ]; then
    echo ""
    echo "Performance results:"
    echo "  File: performance_results/${MODEL_NAME}_performance.json"
    
    # 성능 요약 출력
    python -c "
import json
try:
    with open('performance_results/${MODEL_NAME}_performance.json', 'r') as f:
        data = json.load(f)
    
    if 'statistics' in data and data['statistics']:
        stats = data['statistics']
        print(f'  Average TTFT: {stats[\"ttft_stats\"][\"mean\"]:.0f}ms')
        print(f'  Average TPS: {stats[\"tps_stats\"][\"mean\"]:.1f} tokens/sec')
        print(f'  Cases processed: {data[\"measurement_count\"]}')
    else:
        print('  Performance data available (raw metrics only)')
except:
    print('  Performance file exists but could not parse')
"
fi

echo ""
echo "단일 모델 실행 완료!"
