# 수사결과보고서 기반 불송치결정서 생성 시스템

이 프로젝트는 수사결과보고서를 입력으로 받아 오픈소스 LLM 모델들을 사용하여 불송치결정서를 자동 생성하고, LLM as Judge 방식으로 결과를 평가하는 시스템입니다.

## 📋 프로젝트 구조

```
sejin/
├── eval_data/                          # 평가 데이터 (HWP 파일들)
│   ├── 1-1_증거불충분,각하_수사결과보고서_비식별화.hwp
│   ├── 1-2_증거불충분,각하_불송치결정서_비식별화.hwp
│   ├── 2-1_공소권없음_수사결과보고서_비식별화.hwp
│   ├── 2-2_공소권없음_불송치결정서_비식별화.hwp
│   ├── 3-1_병존_수사결과보고서_비식별화.hwp
│   ├── 3-2_병존_불송치결정서_비식별화.hwp
│   ├── 4-1_병존_수사결과보고서_비식별화.hwp
│   └── 4-2_병존_불송치결정서_비식별화.hwp
├── fewshot.txt                         # Few-shot 학습용 예시 데이터
├── hwp_converter.py                    # HWP 파일 텍스트 변환 모듈
├── model_inference.py                  # 모델 추론 모듈
├── main_pipeline.py                    # 메인 파이프라인 스크립트
├── run_pipeline.sh                     # 실행 스크립트
├── requirements.txt                    # 필수 패키지 목록
├── llm_judge.py                        # LLM-as-a-Judge 평가 시스템
├── test_llm_judge.py                   # LLM Judge 테스트 스크립트
├── evaluation_results/                 # 평가 결과 저장 폴더
└── README.md                           # 프로젝트 문서
```

## 🚀 지원 모델

시스템에서 지원하는 20개 최신 오픈소스 모델들 (3B-120B 범위):

### **GPT-OSS 시리즈**
- **openai/gpt-oss-120b** - GPT 오픈소스 대형 모델
- **openai/gpt-oss-20b** - GPT 오픈소스 중형 모델

### **LG AI Research**
- **LGAI-EXAONE/EXAONE-4.0-32B** - LG의 최신 EXAONE 4.0 모델
- **LGAI-EXAONE/EXAONE-Deep-32B** - EXAONE Deep 32B 모델
- **LGAI-EXAONE/EXAONE-3.5-32B-Instruct** - EXAONE 3.5 인스트럭션 튜닝 32B
- **LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct** - EXAONE 3.5 인스트럭션 튜닝 7.8B

### **Upstage**
- **upstage/solar-pro-preview-instruct** - Upstage의 최신 Solar Pro 모델

### **Alibaba Qwen3 시리즈**
- **Qwen/Qwen3-30B-A3B-Thinking-2507** - 사고 체인 기능 포함 (2507 버전)
- **Qwen/Qwen3-30B-A3B-Instruct-2507** - 최신 인스트럭션 튜닝 모델 (2507 버전)
- **Qwen/Qwen3-32B** - Qwen3 기본 32B 모델
- **Qwen/Qwen3-14B** - Qwen3 14B 기본 모델

### **Alibaba Qwen2.5 시리즈**
- **Qwen/Qwen2.5-32B-Instruct** - Qwen2.5 인스트럭션 튜닝 32B
- **Qwen/Qwen2.5-32B** - Qwen2.5 기본 32B 모델
- **Qwen/Qwen2.5-14B-Instruct** - Qwen2.5 인스트럭션 튜닝 14B
- **Qwen/Qwen2.5-14B** - Qwen2.5 기본 14B 모델

### **Meta Llama 시리즈** *(HuggingFace 토큰 필요)*
- **meta-llama/Llama-4-Scout-17B-16E-Instruct** - Llama 4 Scout 17B 모델 
- **meta-llama/Llama-4-Maverick-17B-128E-Instruct** - Llama 4 Maverick 17B 모델
- **meta-llama/Llama-3.3-70B-Instruct** - Llama 3.3 70B 인스트럭션 모델
- **meta-llama/Llama-3.2-3B-Instruct** - Llama 3.2 3B 경량 모델
- **meta-llama/Llama-3.1-8B-Instruct** - Llama 3.1 8B 인스트럭션 모델

### **🎯 모델별 특징**
- **Chat Template 최적화**: 각 모델별로 최적의 대화 형식 적용
- **한국어 법률 특화**: 수사결과보고서→불송치결정서 변환에 특화된 프롬프트
- **VLLM FP8 양자화**: 메모리 효율성과 추론 속도 최적화

## 📦 설치 및 설정

### 1. 시스템 요구사항

- Python 3.8+
- CUDA 지원 GPU (권장)
- LibreOffice (HWP 파일 변환용)
- 최소 16GB RAM

### 2. 의존성 설치

```bash
# 가상환경 생성 (권장)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate     # Windows

# 필수 패키지 설치
pip install -r requirements.txt

# LibreOffice 설치 (Ubuntu/Debian)
sudo apt-get update
sudo apt-get install libreoffice
```

### 3. HuggingFace 토큰 설정 (Llama 모델용)

```bash
# 방법 1: 환경 변수 설정
export HUGGINGFACE_TOKEN="your_hf_token_here"
# 또는
export HF_TOKEN="your_hf_token_here"



# 방법 2: .env 파일 생성
echo "HUGGINGFACE_TOKEN=your_hf_token_here" > .env

# HuggingFace CLI로 로그인
huggingface-cli login
```

### 3. 모델 다운로드

```bash
# Hugging Face에서 모델 다운로드 (예시)
python -c "
from transformers import AutoModel, AutoTokenizer
models = [
    'upstage/SOLAR-10.7B-Instruct-v1.0',
    'LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct',
    'Qwen/Qwen2.5-32B-Instruct'
]
for model in models:
    print(f'Downloading {model}...')
    AutoTokenizer.from_pretrained(model)
    AutoModel.from_pretrained(model)
"
```

## 🏃‍♂️ 사용법

### 1. 기본 실행 모드 (표준)

```bash
# 모든 모델로 실행 (결정적 설정: 3072 토큰, 온도 0.1)
./run_pipeline.sh

# 특정 모델만 실행
./run_pipeline.sh upstage_solar_pro qwen3_14b llama_3_3_70b_instruct

# Python으로 직접 실행
python main_pipeline.py --models upstage_solar_pro lg_exaone_4_32b
```

### 2. 그룹별 배치 처리 모드 (2TB 디스크 제한 환경 최적화) 

```bash
# 모든 그룹을 배치 처리로 실행 (디스크 효율적)
./run_pipeline.sh --grouped

# 특정 그룹만 실행
python main_pipeline.py --grouped --groups llama qwen3 exaone

# 특정 모델들을 그룹별로 배치 처리
python main_pipeline.py --grouped --models llama_3_3_70b_instruct qwen3_32b
```

### **결정적 파라미터 설정 (최상의 일관성)**

```bash
# 기본 결정적 설정 (최적화됨)
python main_pipeline.py  # temperature=0.1, top_p=0.85

# 더 보수적인 설정 (극도의 일관성)
python main_pipeline.py --temperature 0.05 --top-p 0.8

# 약간 더 다양한 설정 (균형)
python main_pipeline.py --temperature 0.2 --top-p 0.9
```

### **파라미터 설명 (직관적)**
- `--max-tokens`: 최대 생성 토큰 수 (기본값: 3072)
- `--temperature`: **생성 일관성** - 낮을수록 더 결정적이고 일관된 답변 (기본값: 0.1)  
- `--top-p`: **답변 다양성 제한** - 낮을수록 더 집중된 답변 (기본값: 0.85)
- `--grouped`: **디스크 효율 모드** - 그룹별로 처리하고 캐시 삭제

### **모델 그룹 구성**
- `gpt_oss`: GPT-OSS 120B, 20B
- `exaone`: EXAONE 4.0, Deep, 3.5 시리즈 (4개)
- `solar`: Solar Pro 
- `qwen3`: Qwen3 30B 시리즈 (4개)
- `qwen2_5`: Qwen2.5 시리즈 (4개)  
- `llama`: Llama 4/3.3/3.2/3.1 시리즈 (5개)

### 2. 개별 모듈 실행

```bash
# HWP 파일 변환만 실행
python convert_hwp_all.py

# 특정 모델로만 추론 실행
python model_inference.py

# 사용 가능한 모델 목록 확인
python main_pipeline.py --list-models
```

### 3. LLM-as-a-Judge 평가 시스템 🎯

불송치결정서의 품질을 8개 기준으로 자동 평가하는 시스템입니다.

**🚀 GPT-5 nano 기본 채택**: 시범 운영을 위해 가장 저렴하면서도 요약/분류 작업에 최적화된 GPT-5 nano를 기본 모델로 설정했습니다.

**💰 경제적인 평가**: GPT-5 nano는 4개 문서 전체 평가가 단 $0.16-0.64로 매우 저렴합니다.

#### **평가 기준 (8개, 1-5점 척도)**
- **정확성 (Accuracy)**: 사실의 정확성과 완전성
- **명료성 (Clarity)**: 문서의 이해하기 쉬운 정도
- **일관성 (Coherence)**: 논리적 흐름과 구조
- **완전성 (Completeness)**: 필수 요소의 포함 여부
- **일치성 (Consistency)**: 내부 모순 없음
- **중립성 (Neutrality)**: 편견 없는 객관적 서술
- **설득력 (Persuasiveness)**: 결론의 타당성
- **유효성 (Validity)**: 법적 근거의 적절성

#### **사용법**

```bash
# 1. OpenAI API 키 설정
export OPENAI_API_KEY="your_api_key_here"

# 2. 사전 테스트 (필수)
python test_llm_judge.py

# 3. 실제 불송치결정서 정답 평가 (GPT-5 nano 기본, 가장 저렴)
python llm_judge.py

# 4. 더 정교한 모델로 평가 (GPT-5 mini, 중간 성능)
python llm_judge.py --model gpt-5-mini

# 5. 최고 품질 모델로 평가 (GPT-5, 최고 성능)
python llm_judge.py --model gpt-5

# 6. 단일 파일만 평가
python llm_judge.py --single-file ./converted_texts/decisions/증거불충분_각하_불송치결정서_정답.txt

# 7. 모든 모델의 생성 결과 평가
python llm_judge.py --model-outputs

# 8. 4개 불송치결정서를 모아서 한번에 평가
python llm_judge.py --collected-decisions
```

#### **예상 비용** (4개 문서 × 8개 기준 = 32회 API 호출)
- **GPT-5 nano**: $0.16 - $0.64 **(기본, 가장 저렴!)**
- **GPT-5 mini**: $0.32 - $1.28 **(권장, 성능/비용 최적화)**  
- **GPT-5**: $1.60 - $6.40 **(최고 품질)**
- **GPT-4o**: $1.92 - $7.68 (이전 세대)
- **GPT-4o-mini**: $0.12 - $0.48 (이전 세대 저가형)

#### **결과 형태**
```
evaluation_results/
├── evaluation_summary.json              # 전체 요약 + 비용 정보
├── model_comparison.json                # 모델별 순위 비교
├── 증거불충분_각하_불송치결정서_정답_evaluation.json
├── 공소권없음_불송치결정서_정답_evaluation.json
├── 병존_case3_불송치결정서_정답_evaluation.json
├── 병존_case4_불송치결정서_정답_evaluation.json
├── qwen3_14b_generated_decision_evaluation.json    # 모델별 결과
├── llama_3_3_70b_instruct_generated_decision_evaluation.json
└── ... (모델별 평가 결과들)
```

#### **포함된 정보**
- ✅ **8개 기준별 상세 점수** (1-5점)
- ✅ **평가 근거 (Rationale)** - GPT-5 nano의 Chain-of-Thought 설명
- ✅ **실시간 비용 추적** - 입출력 토큰 수 & 정확한 비용 계산
- ✅ **모델별 순위** - 평균 점수 기준 자동 랭킹
- ✅ **통계 분석** - 평균, 최고점, 최저점, 표준편차
- ✅ **전체 비용 요약** - 총 토큰 사용량 & 누적 비용

#### **🎯 권장 사용 시나리오**
1. **시범/테스트**: `GPT-5 nano` (기본) - 가장 저렴하고 빠름
2. **본격 평가**: `GPT-5 mini` (권장) - 성능과 비용의 균형  
3. **최종 검증**: `GPT-5` - 최고 품질, 연구/논문용

## 📊 출력 구조

실행 후 다음과 같은 디렉토리 구조가 생성됩니다:

```
model_outputs/
├── upstage_solar_output/
│   ├── 증거불충분_각하_generated_decision.txt
│   ├── 공소권없음_generated_decision.txt
│   ├── 병존_case3_generated_decision.txt
│   └── 병존_case4_generated_decision.txt
├── lg_exaone_output/
│   └── ...
├── qwen3_output/
│   └── ...
└── ...

converted_texts/                        # 변환된 텍스트 파일들
execution_summary.txt                    # 실행 결과 요약
pipeline.log                            # 상세 실행 로그
```

## 📈 성능 최적화

### VLLM FP8 양자화

시스템은 VLLM의 FP8 양자화를 사용하여 메모리 사용량을 줄이고 추론 속도를 향상시킵니다:

```python
llm = LLM(
    model=model_path,
    quantization="fp8",           # FP8 양자화
    gpu_memory_utilization=0.9,   # GPU 메모리 90% 활용
    tensor_parallel_size=1        # 멀티 GPU 지원
)
```

### 배치 처리

여러 케이스를 효율적으로 처리하기 위해 배치 처리를 지원합니다.

### 🎯 성능 측정 시스템

**실시간 TTFT & TPS 측정**
- **TTFT** (Time To First Token): 첫 번째 토큰 생성까지의 시간
- **TPS** (Tokens Per Second): 초당 토큰 처리량

```bash
# 성능 측정과 함께 실행
python main_pipeline.py --models exaone_3_5_7_8b_instruct
```

**측정 방식**:
- **Warm-up**: 3라운드 사전 실행으로 캐시 최적화
- **TTFT**: `max_tokens=1` 설정으로 첫 토큰만 측정
- **TPS**: 실제 생성 토큰 수 ÷ 생성 시간으로 계산

**결과 저장**:
- `performance_results/{model_name}_performance.json`
- 통계값 (평균, 중간값, 최대/최소, 표준편차) 포함

### ⚙️ 최적화된 토큰 설정

**실제 데이터 분석 결과**:
```
Label 문서 분석:
- 최소: 593 토큰
- 최대: 1,552 토큰  
- 평균: 1,072 토큰

LLM 실제 생성:
- GPT-5 nano: 5,982 토큰 (Label의 3.9배)
```

**최적화된 설정**:
- **생성용 (오픈소스)**: 2,552 토큰 (Label 기준)
- **평가용 (LLM Judge)**: 8,000 토큰 (실제 생성 기준)

## 🔧 설정 옵션

### 모델 설정 커스터마이징

`model_inference.py`의 `ModelConfig` 클래스에서 각 모델의 설정을 조정할 수 있습니다:

```python
ModelConfig(
    name="custom_model",
    model_path="path/to/model", 
    max_tokens=3072,
    temperature=0.1,
    top_p=0.9
)
```

### 프롬프트 엔지니어링

`fewshot.txt` 파일을 수정하여 Few-shot 예시를 조정할 수 있습니다.

## 🐛 문제 해결

### 일반적인 문제들

1. **LibreOffice 변환 실패**
   ```bash
   # LibreOffice 재설치
   sudo apt-get remove --purge libreoffice*
   sudo apt-get install libreoffice
   ```

2. **CUDA Out of Memory**
   ```python
   # model_inference.py에서 설정 조정
   gpu_memory_utilization=0.9
   ```

3. **HWP 파일 읽기 실패**
   - pyhwp 라이브러리 설치: `pip install pyhwp`
   - 또는 HWP 파일을 수동으로 TXT로 변환

### 로그 확인

```bash
# 상세 실행 로그 확인
tail -f pipeline.log

# 에러만 필터링
grep ERROR pipeline.log
```
