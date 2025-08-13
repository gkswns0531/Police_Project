#!/bin/bash

# 불송치결정서 생성 파이프라인 실행 스크립트

set -e  # 오류 시 즉시 종료

echo "=== 불송치결정서 생성 파이프라인 시작 ==="
echo " 업데이트: TTFT & TPS 성능 측정 지원 (warm-up 3라운드 포함)"
echo " 최적화: max_tokens 3072 (실제 데이터 분석 기반)"

# 가상환경 활성화 (존재하는 경우)
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# 필요한 패키지 설치 확인
echo "Checking required packages..."
python -c "import vllm, transformers, torch" 2>/dev/null || {
    echo "Installing required packages..."
    pip install -r requirements.txt
}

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

# 커맨드라인 인자 파싱
PIPELINE_ARGS=""

# 모델 선택
MODELS_SPECIFIED=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --max-tokens)
            PIPELINE_ARGS="$PIPELINE_ARGS --max-tokens $2"
            shift 2
            ;;
        --temperature)
            PIPELINE_ARGS="$PIPELINE_ARGS --temperature $2"
            shift 2
            ;;
        --top-p)
            PIPELINE_ARGS="$PIPELINE_ARGS --top-p $2"
            shift 2
            ;;
        --models)
            shift
            MODELS=""
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                MODELS="$MODELS $1"
                shift
            done
            PIPELINE_ARGS="$PIPELINE_ARGS --models$MODELS"
            MODELS_SPECIFIED=true
            ;;
        --grouped)
            PIPELINE_ARGS="$PIPELINE_ARGS --grouped"
            shift
            ;;
        --groups)
            PIPELINE_ARGS="$PIPELINE_ARGS --groups"
            shift
            # 그룹 이름들 처리
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                PIPELINE_ARGS="$PIPELINE_ARGS $1"
                shift
            done
            ;;
        *)
            # 기본적으로 모델 이름으로 간주
            if [ "$MODELS_SPECIFIED" = false ]; then
                MODELS="$MODELS $1"
            fi
            shift
            ;;
    esac
done

# 모델이 지정된 경우
if [ -n "$MODELS" ] && [ "$MODELS_SPECIFIED" = false ]; then
    echo "Selected models: $MODELS"
    PIPELINE_ARGS="$PIPELINE_ARGS --models$MODELS"
fi

# LibreOffice 설치 확인
if ! command -v libreoffice &> /dev/null; then
    echo "Warning: LibreOffice not found. Installing..."
    
    # Ubuntu/Debian
    if command -v apt-get &> /dev/null; then
        sudo apt-get update
        sudo apt-get install -y libreoffice
    # CentOS/RHEL
    elif command -v yum &> /dev/null; then
        sudo yum install -y libreoffice
    else
        echo "Please install LibreOffice manually for HWP file conversion"
    fi
fi

# 파이프라인 실행
echo "Starting pipeline execution..."
echo "Arguments: $PIPELINE_ARGS"
echo ""
echo "  예상 작동:"
echo "  1. PDF 파일 텍스트 변환"
echo "  2. 모델 warmup (3라운드)"
echo "  3. TTFT & TPS 성능 측정"
echo "  4. Output 생성"
echo "  5. 성능 결과 저장 (performance_results/)"
echo ""
python main_pipeline.py $PIPELINE_ARGS

echo "=== 파이프라인 실행 완료 ==="

# 결과 요약 출력
if [ -f "execution_summary.txt" ]; then
    echo ""
    echo "=== 실행 결과 요약 ==="
    cat execution_summary.txt
fi

echo ""
echo "Output directories:"
ls -la model_outputs/ 2>/dev/null || echo "No output directories found"

echo ""
echo "Performance results:"
ls -la performance_results/ 2>/dev/null || echo "No performance results found"

echo ""
echo "성능 결과 확인:"
echo "  cat performance_results/{model_name}_performance.json"
echo ""
echo "파이프라인 완료! 성능 측정과 함께 모든 작업이 완료되었습니다."
