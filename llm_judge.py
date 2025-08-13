#!/usr/bin/env python3

"""
LLM-as-a-Judge 시스템
불송치결정서 품질 평가를 위한 10개 기준 자동 평가
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import openai
from openai import OpenAI
import tiktoken

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('llm_judge.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    """평가 결과 데이터 클래스"""
    criterion: str
    score: int
    rationale: str
    raw_response: str

@dataclass
class CostInfo:
    """비용 정보 데이터 클래스"""
    input_tokens: int
    output_tokens: int
    input_cost: float
    output_cost: float
    total_cost: float

@dataclass
class DocumentEvaluation:
    """문서 평가 결과 데이터 클래스"""
    document_name: str
    document_content: str
    evaluations: List[EvaluationResult]
    total_score: float
    evaluation_time: float
    cost_info: CostInfo

class LLMJudge:
    """LLM-as-a-Judge 평가 시스템"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-5-nano"):
        """
        초기화
        
        Args:
            api_key: OpenAI API 키 (None이면 환경변수에서 가져옴)
            model: 사용할 모델 (gpt-5, gpt-5-mini, gpt-5-nano)
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        
        if not self.api_key:
            raise ValueError("OpenAI API key가 필요합니다. 환경변수 OPENAI_API_KEY 설정 또는 직접 전달")
        
        self.client = OpenAI(api_key=self.api_key)
        
        # 평가 기준 로드
        self.evaluation_criteria = self._load_evaluation_criteria()
        
        # 결과 저장 디렉토리
        self.results_path = Path("./evaluation_results")
        self.results_path.mkdir(exist_ok=True)
        
        # 비용 계산을 위한 토큰 가격 (1000토큰당 USD)
        self.token_prices = self._get_token_prices(self.model)
        
        # 토큰 계산을 위한 tokenizer 초기화
        try:
            self.tokenizer = tiktoken.encoding_for_model(self.model)
        except KeyError:
            # GPT-5 시리즈는 아직 tiktoken에 없으므로 GPT-4 tokenizer 사용
            self.tokenizer = tiktoken.encoding_for_model("gpt-4")
            logger.warning(f"모델 {self.model}의 tokenizer가 없어 GPT-4 tokenizer 사용")
        
        # 비용 누적 추적
        self.total_cost_info = CostInfo(0, 0, 0.0, 0.0, 0.0)
        
        logger.info(f"LLMJudge 초기화 완료")
        logger.info(f"모델: {self.model}")
        logger.info(f"평가 기준: {len(self.evaluation_criteria)}개")
        logger.info(f"결과 저장 경로: {self.results_path}")
        logger.info(f"토큰 가격: Input ${self.token_prices['input']}/1K, Output ${self.token_prices['output']}/1K")

    def _load_evaluation_criteria(self) -> Dict[str, str]:
        """10개 평가 기준 프롬프트 로드"""
        prompts_path = Path("./prompts")
        
        if not prompts_path.exists():
            raise FileNotFoundError("prompts/ 디렉토리를 찾을 수 없습니다.")
        
        criteria = {}
        criteria_files = {
            "accurate": "정확성 (Factual Accuracy & Completeness)",
            "clarity": "명료성 (Clarity)",
            "coherence": "일관성 (Coherence)", 
            "completeness": "완전성 (Completeness)",
            "consistency": "일치성 (Consistency)",
            "neutrality": "중립성 (Neutrality)",
            "persuasiveness": "설득력 (Persuasiveness)",
            "validity": "유효성 (Validity)",
            "fluency": "유창성 (Fluency)",
            "correctness": "문법 정확성 (Grammatical Correctness)"
        }
        
        for file_key, description in criteria_files.items():
            prompt_file = prompts_path / f"{file_key}.txt"
            
            if prompt_file.exists():
                with open(prompt_file, 'r', encoding='utf-8') as f:
                    criteria[file_key] = {
                        "name": description,
                        "prompt": f.read().strip()
                    }
                logger.info(f"로드됨: {description}")
            else:
                logger.warning(f"누락: {prompt_file}")
        
        if len(criteria) != 10:
            logger.warning(f"예상과 다른 기준 수: {len(criteria)}/10")
        
        return criteria

    def _get_token_prices(self, model: str) -> Dict[str, float]:
        """모델별 토큰 가격 반환 (1000토큰당 USD)"""
        # 2025년 1월 기준 실제 OpenAI 가격
        pricing = {
            # GPT-5 시리즈 (2025년 1월 출시)
            "gpt-5": {"input": 0.00125, "output": 0.01},        # $1.25/1M input, $10.00/1M output
            "gpt-5-mini": {"input": 0.00025, "output": 0.002},  # $0.25/1M input, $2.00/1M output  
            "gpt-5-nano": {"input": 0.00005, "output": 0.0004}, # $0.05/1M input, $0.40/1M output
            
            # 기존 모델들
            "gpt-4o": {"input": 0.0030, "output": 0.0120},      # $3.00/1M input, $12.00/1M output
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006}, # $0.15/1M input, $0.60/1M output
            "gpt-4": {"input": 0.0030, "output": 0.0060},       # $3.00/1M input, $6.00/1M output
            "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002}  # $1.50/1M input, $2.00/1M output
        }
        
        if model in pricing:
            return pricing[model]
        else:
            logger.warning(f"알 수 없는 모델 {model}, GPT-5 가격 적용")
            return pricing["gpt-5"]

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> CostInfo:
        """토큰 사용량 기반 비용 계산"""
        input_cost = (input_tokens / 1000.0) * self.token_prices["input"]
        output_cost = (output_tokens / 1000.0) * self.token_prices["output"]
        total_cost = input_cost + output_cost
        
        return CostInfo(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_cost=input_cost,
            output_cost=output_cost,
            total_cost=total_cost
        )

    def _count_tokens(self, messages: List[Dict]) -> int:
        """메시지 리스트의 정확한 토큰 수 계산"""
        try:
            # OpenAI Chat Completions API 형식에 맞춰 토큰 계산
            # 각 메시지마다 role, content에 대한 토큰 + 메타데이터 토큰
            num_tokens = 0
            
            for message in messages:
                # 메시지당 기본 토큰 (role, content 구조)
                num_tokens += 4  # role, content 등의 구조 토큰
                
                for key, value in message.items():
                    if isinstance(value, str):
                        num_tokens += len(self.tokenizer.encode(value))
                        if key == "role":
                            num_tokens += 1  # role 토큰 추가
            
            # 대화 전체의 시작/끝 토큰
            num_tokens += 2
            
            return num_tokens
            
        except Exception as e:
            logger.warning(f"토큰 계산 실패: {e}")
            # Fallback: 대략적인 추정
            total_text = ""
            for message in messages:
                for value in message.values():
                    if isinstance(value, str):
                        total_text += value
            
            # 대략적으로 4자당 1토큰으로 추정
            return len(total_text) // 4

    def evaluate_document(self, document_content: str, document_name: str = "Unknown") -> DocumentEvaluation:
        """단일 문서 평가"""
        logger.info(f"문서 평가 시작: {document_name}")
        start_time = time.time()
        
        evaluations = []
        document_cost_info = CostInfo(0, 0, 0.0, 0.0, 0.0)
        
        for criterion_key, criterion_info in self.evaluation_criteria.items():
            logger.info(f"  평가 중: {criterion_info['name']}")
            
            try:
                result, cost_info = self._evaluate_single_criterion(
                    document_content, 
                    criterion_key,
                    criterion_info
                )
                evaluations.append(result)
                
                # 비용 누적
                document_cost_info.input_tokens += cost_info.input_tokens
                document_cost_info.output_tokens += cost_info.output_tokens
                document_cost_info.input_cost += cost_info.input_cost
                document_cost_info.output_cost += cost_info.output_cost
                document_cost_info.total_cost += cost_info.total_cost
                
                logger.info(f"  {criterion_info['name']}: {result.score}점 (${cost_info.total_cost:.4f})")
                
            except Exception as e:
                logger.error(f"  {criterion_info['name']} 평가 실패: {e}")
                # 실패 시 기본값으로 처리
                result = EvaluationResult(
                    criterion=criterion_key,
                    score=0,
                    rationale=f"평가 실패: {str(e)}",
                    raw_response=""
                )
                evaluations.append(result)
        
        # 전체 비용 누적
        self.total_cost_info.input_tokens += document_cost_info.input_tokens
        self.total_cost_info.output_tokens += document_cost_info.output_tokens
        self.total_cost_info.input_cost += document_cost_info.input_cost
        self.total_cost_info.output_cost += document_cost_info.output_cost
        self.total_cost_info.total_cost += document_cost_info.total_cost
        
        evaluation_time = time.time() - start_time
        total_score = sum(e.score for e in evaluations) / len(evaluations) if evaluations else 0.0
        
        document_eval = DocumentEvaluation(
            document_name=document_name,
            document_content=document_content,
            evaluations=evaluations,
            total_score=total_score,
            evaluation_time=evaluation_time,
            cost_info=document_cost_info
        )
        
        logger.info(f"{document_name} 평가 완료: 평균 {total_score:.2f}점 ({evaluation_time:.1f}초)")
        
        return document_eval

    def _evaluate_single_criterion(self, document: str, criterion_key: str, 
                                  criterion_info: Dict) -> Tuple[EvaluationResult, CostInfo]:
        """단일 기준으로 문서 평가"""
        
        # 프롬프트 구성
        evaluation_prompt = f"""{criterion_info['prompt']}

---

[Document to Evaluate]
{document}

---

[Instructions]
Please evaluate this document based on the criterion described above. 
Provide your reasoning first, then give a score from 1 to 5.

Format your response as:
Rationale: [Your detailed reasoning here]
Score: [1-5]
"""
        
        try:
            api_params = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system", 
                        "content": "You are an expert legal document evaluator. Always respond with valid JSON format exactly as requested."
                    },
                    {
                        "role": "user", 
                        "content": evaluation_prompt + "\n\nIMPORTANT: Response must be valid JSON only, no additional text or markdown formatting."
                    }
                ],
                "response_format": {"type": "json_object"}  # JSON 강제
            }
            
            response = self.client.chat.completions.create(**api_params)
            
            raw_response = response.choices[0].message.content
            usage = response.usage
            input_tokens = usage.prompt_tokens
            output_tokens = usage.completion_tokens
            
            cost_info = self._calculate_cost(input_tokens, output_tokens)
            
            score, rationale = self._parse_evaluation_response(raw_response)
            
            evaluation_result = EvaluationResult(
                criterion=criterion_key,
                score=score,
                rationale=rationale,
                raw_response=raw_response
            )
            
            return evaluation_result, cost_info
            
        except Exception as e:
            logger.error(f"API 호출 실패 ({criterion_key}): {e}")
            raise

    def _parse_evaluation_response(self, response: str) -> Tuple[int, str]:
        """평가 응답 파싱 (JSON 형태) - 개선된 버전"""
        try:
            import json
            import re
            
            # 1단계: 전체 응답이 JSON인지 확인 (response_format 사용 시)
            try:
                data = json.loads(response.strip())
                score = data.get('score', -1)
                rationale = data.get('rationale', '')
                
                # 점수 유효성 검사
                if isinstance(score, int) and 1 <= score <= 5:
                    return score, rationale
                else:
                    logger.warning(f"유효하지 않은 점수: {score}")
                    
            except json.JSONDecodeError:
                pass
            
            # 2단계: ```json ... ``` 블록에서 추출
            json_match = re.search(r'```json\s*({[^}]*(?:{[^}]*}[^}]*)*})\s*```', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
                try:
                    data = json.loads(json_str)
                    score = data.get('score', -1)
                    rationale = data.get('rationale', '')
                    
                    if isinstance(score, int) and 1 <= score <= 5:
                        return score, rationale
                except json.JSONDecodeError:
                    pass
            
            # 3단계: 가장 큰 JSON 객체 찾기
            json_matches = re.findall(r'{[^{}]*(?:{[^{}]*}[^{}]*)*}', response, re.DOTALL)
            for json_str in json_matches:
                try:
                    data = json.loads(json_str)
                    if 'score' in data and 'rationale' in data:
                        score = data.get('score', -1)
                        rationale = data.get('rationale', '')
                        
                        if isinstance(score, int) and 1 <= score <= 5:
                            return score, rationale
                except json.JSONDecodeError:
                    continue
            
            # 4단계: 텍스트에서 직접 추출
            score_match = re.search(r'"?score"?\s*:\s*(\d+)', response, re.IGNORECASE)
            rationale_match = re.search(r'"?rationale"?\s*:\s*"([^"]+)"', response, re.IGNORECASE | re.DOTALL)
            
            if score_match:
                score = int(score_match.group(1))
                rationale = rationale_match.group(1) if rationale_match else "추출된 근거 없음"
                
                if 1 <= score <= 5:
                    return score, rationale
            
            # 5단계: 더 관대한 텍스트 파싱
            # "Score: 4" 형태 찾기
            score_match2 = re.search(r'[Ss]core\s*:\s*(\d+)', response)
            if score_match2:
                score = int(score_match2.group(1))
                if 1 <= score <= 5:
                    # rationale 찾기
                    rationale_match2 = re.search(r'[Rr]ationale\s*:\s*(.+?)(?=[Ss]core|$)', response, re.DOTALL)
                    if rationale_match2:
                        rationale = rationale_match2.group(1).strip()
                    else:
                        # 전체 응답에서 첫 번째 문장 추출
                        sentences = response.split('.', 2)
                        rationale = sentences[0][:200] + "..."
                    
                    return score, rationale
            
            # 6단계: 숫자만 찾기
            numbers = re.findall(r'\b[1-5]\b', response)
            if numbers:
                score = int(numbers[0])
                # 전체 응답을 rationale로 사용
                rationale = f"파싱 실패, 원본 응답: {response[:300]}..."
                return score, rationale
            
            raise ValueError("JSON 파싱 완전 실패")
            
        except Exception as e:
            logger.error(f"모든 JSON 파싱 방법 실패: {e}")
            logger.error(f"원본 응답 (처음 500자): {response[:500]}")
            
            # 최종 fallback: 기존 텍스트 파싱
            try:
                score = 3  # 기본값
                rationale = "파싱 실패로 인한 기본 평가"
                
                # 점수만이라도 추출 시도
                score_nums = re.findall(r'\b[1-5]\b', response)
                if score_nums:
                    score = int(score_nums[0])
                    
                # 텍스트에서 근거 추출 시도
                sentences = response.split('.')
                if len(sentences) > 1:
                    rationale = sentences[0][:200] + "..."
                
                return score, rationale
                
            except Exception as e2:
                logger.error(f"최종 fallback도 실패: {e2}")
                return 3, f"완전 파싱 실패: {response[:200]}..."

    def evaluate_all_decisions(self, decisions_dir: Path = None, use_batch_api: bool = False) -> List[DocumentEvaluation]:
        """모든 불송치결정서 평가"""
        if use_batch_api:
            return self._evaluate_decisions_batch_api(decisions_dir)
            
        if decisions_dir is None:
            decisions_dir = Path("./converted_texts/decisions")
        
        if not decisions_dir.exists():
            raise FileNotFoundError(f"불송치결정서 디렉토리를 찾을 수 없습니다: {decisions_dir}")
        
        decision_files = list(decisions_dir.glob("*_Label.txt"))
        
        if not decision_files:
            raise FileNotFoundError(f"불송치결정서 파일을 찾을 수 없습니다: {decisions_dir}")
        
        logger.info(f"{len(decision_files)}개 불송치결정서 평가 시작")
        
        all_evaluations = []
        
        for i, decision_file in enumerate(sorted(decision_files), 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"진행률: {i}/{len(decision_files)} - {decision_file.name}")
            logger.info(f"{'='*60}")
            
            # 파일 읽기
            with open(decision_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            # 평가 실행
            evaluation = self.evaluate_document(content, decision_file.stem)
            all_evaluations.append(evaluation)
            
            # 중간 결과 저장
            self._save_single_evaluation(evaluation)
        
        # 전체 결과 요약 저장
        self._save_summary(all_evaluations)
        
        logger.info(f"\n총 비용: ${self.total_cost_info.total_cost:.4f}")
        logger.info(f"   입력 토큰: {self.total_cost_info.input_tokens:,}개 (${self.total_cost_info.input_cost:.4f})")
        logger.info(f"   출력 토큰: {self.total_cost_info.output_tokens:,}개 (${self.total_cost_info.output_cost:.4f})")
        
        return all_evaluations

    def _evaluate_decisions_batch_api(self, decisions_dir: Path = None):
        """4개 불송치결정서를 Batch API로 평가 (50% 할인)"""
        if decisions_dir is None:
            decisions_dir = Path("./converted_texts/decisions")
        
        if not decisions_dir.exists():
            raise FileNotFoundError(f"불송치결정서 디렉토리를 찾을 수 없습니다: {decisions_dir}")
        
        decision_files = list(decisions_dir.glob("*_Label.txt"))
        
        if not decision_files:
            raise FileNotFoundError(f"불송치결정서 파일을 찾을 수 없습니다: {decisions_dir}")
        
        logger.info(f"{len(decision_files)}개 불송치결정서 Batch API 준비")
        
        # 1단계: 모든 요청 준비 (4개 문서 × 10개 기준 = 40개 요청)
        batch_requests = []
        request_id = 0
        
        for decision_file in sorted(decision_files):
            with open(decision_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            document_name = decision_file.stem
            
            # 각 기준별로 요청 생성
            for criterion_key, criterion_info in self.evaluation_criteria.items():
                request_id += 1
                prompt = f"""{criterion_info['prompt']}

---

[Document to Evaluate]
{content}

---

[Instructions]
Please evaluate this document based on the criterion described above. 
Provide your reasoning first, then give a score from 1 to 5.

Format your response as:
Rationale: [Your detailed reasoning here]  
Score: [1-5]"""

                batch_requests.append({
                    "custom_id": f"{document_name}_{criterion_key}_{request_id}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": "You are an expert legal document evaluator."},
                            {"role": "user", "content": prompt}
                        ]
                    }
                })
        
        # 2단계: JSONL 파일 생성 및 Batch 제출
        batch_file = Path("batch_decisions.jsonl")
        with open(batch_file, 'w', encoding='utf-8') as f:
            for req in batch_requests:
                f.write(json.dumps(req, ensure_ascii=False) + '\n')
        
        # 파일 업로드 및 Batch 작업 제출
        with open(batch_file, 'rb') as f:
            file_obj = self.client.files.create(file=f, purpose="batch")
        
        batch_job = self.client.batches.create(
            input_file_id=file_obj.id,
            endpoint="/v1/chat/completions", 
            completion_window="24h"
        )
        
        # 실제 토큰 수 계산 (50% 할인 적용)
        total_input_tokens = 0
        estimated_output_tokens = 0
        
        logger.info("실제 토큰 수 계산 중...")
        
        for request in batch_requests:
            messages = request["body"]["messages"]
            input_tokens = self._count_tokens(messages)
            total_input_tokens += input_tokens
            
            # output 토큰은 보통 input의 15-25% 정도로 추정
            estimated_output_tokens += int(input_tokens * 0.2)
        
        # 실제 비용 계산 (50% 할인 적용)
        input_cost = (total_input_tokens / 1000.0) * self.token_prices["input"] * 0.5
        output_cost = (estimated_output_tokens / 1000.0) * self.token_prices["output"] * 0.5
        estimated_cost = input_cost + output_cost
        
        logger.info(f"Batch 제출 완료. ID: {batch_job.id}")
        logger.info(f"총 {len(batch_requests)}개 요청 ({len(decision_files)}개 문서 × 10개 기준)")
        logger.info(f"실제 입력 토큰: {total_input_tokens:,}개")
        logger.info(f"추정 출력 토큰: {estimated_output_tokens:,}개")
        logger.info(f"50% 할인 적용")
        logger.info(f"예상 비용: ${estimated_cost:.4f} (입력: ${input_cost:.4f}, 출력: ${output_cost:.4f})")
        logger.info(f"완료 예상 시간: 24시간 이내")
        logger.info(f"상태 확인: python llm_judge.py --check-batch")
        logger.info(f"완료 후 결과 다운로드: python llm_judge.py --download-batch")
        
        # batch ID 저장
        self._save_batch_id(batch_job.id, "decisions")
        
        return batch_job.id

    def evaluate_model_outputs(self, model_outputs_dir: Path = None, use_batch_api: bool = False) -> Dict[str, List[DocumentEvaluation]]:
        """모든 모델의 출력 결과 평가"""
        if use_batch_api:
            return self._evaluate_model_outputs_batch_api(model_outputs_dir)
        
        if model_outputs_dir is None:
            model_outputs_dir = Path("./model_outputs")
        
        if not model_outputs_dir.exists():
            raise FileNotFoundError(f"모델 출력 디렉토리를 찾을 수 없습니다: {model_outputs_dir}")
        
        model_dirs = [d for d in model_outputs_dir.iterdir() if d.is_dir() and d.name.endswith('_output')]
        
        if not model_dirs:
            raise FileNotFoundError(f"모델 출력 디렉토리를 찾을 수 없습니다: {model_outputs_dir}")
        
        logger.info(f"{len(model_dirs)}개 모델 출력 평가 시작")
        
        all_model_evaluations = {}
        
        for model_dir in sorted(model_dirs):
            model_name = model_dir.name.replace('_output', '')
            logger.info(f"\n{'='*60}")
            logger.info(f"모델: {model_name}")
            logger.info(f"{'='*60}")
            
            # 모델별 생성 파일들 찾기
            generated_files = list(model_dir.glob("*_Generated.txt"))
            
            if not generated_files:
                logger.warning(f"{model_name}: 생성된 파일이 없습니다.")
                continue
            
            model_evaluations = []
            
            for generated_file in sorted(generated_files):
                logger.info(f"평가 중: {generated_file.name}")
                
                # 파일 읽기
                with open(generated_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                
                if not content or len(content) < 50:
                    logger.warning(f"내용이 너무 짧음: {generated_file.name}")
                    continue
                
                # 평가 실행
                evaluation = self.evaluate_document(content, f"{model_name}_{generated_file.stem}")
                model_evaluations.append(evaluation)
                
                # 모델별 결과 저장
                self._save_single_evaluation(evaluation)
            
            all_model_evaluations[model_name] = model_evaluations
            
            # 모델별 평균 점수
            if model_evaluations:
                avg_score = sum(e.total_score for e in model_evaluations) / len(model_evaluations)
                logger.info(f" {model_name} 평균 점수: {avg_score:.2f}점 ({len(model_evaluations)}개 문서)")
        
        # 모델별 비교 결과 저장
        self._save_model_comparison(all_model_evaluations)
        
        logger.info(f"\n 총 비용: ${self.total_cost_info.total_cost:.4f}")
        
        return all_model_evaluations

    def _evaluate_model_outputs_batch_api(self, model_outputs_dir: Path = None):
        """Batch API로 640개 요청을 한번에 보내기 (50% 할인)"""
        # 1단계: 모든 요청 준비
        batch_requests = []
        request_id = 0
        
        for model_dir in sorted(Path("./model_outputs").iterdir()):
            if not model_dir.is_dir() or not model_dir.name.endswith('_output'):
                continue
            model_name = model_dir.name.replace('_output', '')
            
            for generated_file in sorted(model_dir.glob("*_Generated.txt")):
                with open(generated_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                if len(content) < 50:
                    continue
                    
                # 각 기준별로 요청 생성 (10개 × 64개 문서 = 640개)
                for criterion_key, criterion_info in self.evaluation_criteria.items():
                    request_id += 1
                    prompt = f"""{criterion_info['prompt']}

---

[Document to Evaluate]
{content}

---

[Instructions]
Please evaluate this document based on the criterion described above. 
Provide your reasoning first, then give a score from 1 to 5.

Format your response as:
Rationale: [Your detailed reasoning here]  
Score: [1-5]"""

                    batch_requests.append({
                        "custom_id": f"{model_name}_{generated_file.stem}_{criterion_key}_{request_id}",
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": self.model,
                            "messages": [
                                {"role": "system", "content": "You are an expert legal document evaluator."},
                                {"role": "user", "content": prompt}
                            ]
                        }
                    })
        
        # 2단계: JSONL 파일 생성 및 Batch 제출
        batch_file = Path("batch_requests.jsonl")
        with open(batch_file, 'w', encoding='utf-8') as f:
            for req in batch_requests:
                f.write(json.dumps(req, ensure_ascii=False) + '\n')
        
        # 파일 업로드 및 Batch 작업 제출
        with open(batch_file, 'rb') as f:
            file_obj = self.client.files.create(file=f, purpose="batch")
        
        batch_job = self.client.batches.create(
            input_file_id=file_obj.id,
            endpoint="/v1/chat/completions", 
            completion_window="24h"
        )
        
        # 실제 토큰 수 계산 (50% 할인 적용)
        total_input_tokens = 0
        estimated_output_tokens = 0
        
        logger.info("실제 토큰 수 계산 중...")
        
        for request in batch_requests:
            messages = request["body"]["messages"]
            input_tokens = self._count_tokens(messages)
            total_input_tokens += input_tokens
            
            # output 토큰은 보통 input의 15-25% 정도로 추정
            estimated_output_tokens += int(input_tokens * 0.2)
        
        # 실제 비용 계산 (50% 할인 적용)
        input_cost = (total_input_tokens / 1000.0) * self.token_prices["input"] * 0.5
        output_cost = (estimated_output_tokens / 1000.0) * self.token_prices["output"] * 0.5
        estimated_cost = input_cost + output_cost
        
        logger.info(f"Batch 제출 완료. ID: {batch_job.id}")
        logger.info(f"총 {len(batch_requests)}개 요청 (16개 모델 × 4개 문서 × 10개 기준)")
        logger.info(f"실제 입력 토큰: {total_input_tokens:,}개")
        logger.info(f"추정 출력 토큰: {estimated_output_tokens:,}개")
        logger.info(f"50% 할인 적용")
        logger.info(f"예상 비용: ${estimated_cost:.4f} (입력: ${input_cost:.4f}, 출력: ${output_cost:.4f})")
        logger.info(f"완료 예상 시간: 24시간 이내")
        logger.info(f"상태 확인: python llm_judge.py --check-batch")
        logger.info(f"완료 후 결과 다운로드: python llm_judge.py --download-batch")
        
        # batch ID 저장
        self._save_batch_id(batch_job.id, "model_outputs")
        
        return batch_job.id

    def _save_batch_id(self, batch_id: str, batch_type: str):
        """batch ID를 파일에 저장"""
        batch_info = {
            "batch_id": batch_id,
            "batch_type": batch_type,
            "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": self.model,
            "token_prices": self.token_prices
        }
        
        batch_info_file = Path("latest_batch.json")
        with open(batch_info_file, 'w', encoding='utf-8') as f:
            json.dump(batch_info, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Batch 정보 저장: {batch_info_file}")

    def _load_latest_batch_id(self) -> str:
        """최근 batch ID 불러오기"""
        batch_info_file = Path("latest_batch.json")
        
        if not batch_info_file.exists():
            raise FileNotFoundError("저장된 batch 정보가 없습니다. 먼저 batch를 제출하세요.")
        
        with open(batch_info_file, 'r', encoding='utf-8') as f:
            batch_info = json.load(f)
        
        return batch_info["batch_id"]

    def check_batch_status(self, batch_id: str = None):
        """Batch 작업 상태 및 진행도 확인"""
        try:
            # batch_id가 없으면 최근 ID 자동 불러오기
            if batch_id is None:
                batch_id = self._load_latest_batch_id()
                logger.info(f"최근 batch ID 사용: {batch_id}")
            
            batch_job = self.client.batches.retrieve(batch_id)
            
            print(f"Batch 작업 상태: {batch_id}")
            print(f"상태: {batch_job.status}")
            
            if batch_job.created_at:
                created_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(batch_job.created_at))
                print(f"생성 시간: {created_time}")
            
            if batch_job.completed_at:
                completed_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(batch_job.completed_at))
                print(f"완료 시간: {completed_time}")
            
            if batch_job.request_counts:
                counts = batch_job.request_counts
                total = counts.total
                completed = counts.completed
                failed = counts.failed
                
                print(f"요청 진행도:")
                print(f"  전체: {total}개")
                print(f"  완료: {completed}개 ({completed/total*100:.1f}%)")
                print(f"  실패: {failed}개")
                print(f"  대기: {total - completed - failed}개")
                
                if completed > 0:
                    progress = completed / total * 100
                    progress_bar = "█" * int(progress/5) + "░" * (20 - int(progress/5))
                    print(f"진행률: [{progress_bar}] {progress:.1f}%")
            
            if batch_job.status == "completed":
                print("작업이 완료되었습니다.")
                if batch_job.output_file_id:
                    print(f"결과 파일 ID: {batch_job.output_file_id}")
                    print(f"결과 다운로드: python llm_judge.py --download-batch")
            elif batch_job.status == "failed":
                print("작업이 실패했습니다.")
            elif batch_job.status in ["validating", "in_progress", "finalizing"]:
                print("작업이 진행 중입니다.")
            else:
                print(f"현재 상태: {batch_job.status}")
                
        except Exception as e:
            logger.error(f"Batch 상태 확인 실패: {e}")
            return False
        
        return True

    def download_and_process_batch_results(self, batch_id: str = None):
        """Batch 결과 다운로드 및 실제 비용 계산"""
        try:
            if batch_id is None:
                batch_id = self._load_latest_batch_id()
                logger.info(f"최근 batch ID 사용: {batch_id}")
            
            # batch 정보 로드하여 해당 모델과 가격 사용
            batch_info_file = Path("latest_batch.json")
            if batch_info_file.exists():
                with open(batch_info_file, 'r', encoding='utf-8') as f:
                    batch_info = json.load(f)
                if batch_info.get("batch_id") == batch_id:
                    original_model = batch_info.get("model", self.model)
                    original_prices = batch_info.get("token_prices", self.token_prices)
                    logger.info(f"원본 batch 모델: {original_model}")
                    # 원본 모델의 가격으로 계산하기 위해 임시 저장
                    self.original_token_prices = original_prices
                else:
                    self.original_token_prices = self.token_prices
            else:
                self.original_token_prices = self.token_prices
            
            batch_job = self.client.batches.retrieve(batch_id)
            
            if batch_job.status != "completed":
                print(f"Batch 상태: {batch_job.status}")
                print("완료되지 않은 작업입니다.")
                return False
            
            if not batch_job.output_file_id:
                print("출력 파일이 없습니다.")
                return False
                
            print(f"Batch 결과 다운로드 중: {batch_id}")
            
            # 결과 파일 다운로드
            result_file_response = self.client.files.content(batch_job.output_file_id)
            
            # 실제 비용 계산 및 evaluation 결과 파싱
            total_input_tokens = 0
            total_output_tokens = 0
            processed_count = 0
            
            # 문서별 evaluation 결과 저장
            document_evaluations = {}
            raw_results = []
            
            for line in result_file_response.content.decode('utf-8').strip().split('\n'):
                if line.strip():
                    try:
                        result_data = json.loads(line)
                        if result_data.get("response", {}).get("body"):
                            body = result_data["response"]["body"]
                            usage = body.get("usage", {})
                            
                            input_tokens = usage.get("prompt_tokens", 0)
                            output_tokens = usage.get("completion_tokens", 0)
                            
                            total_input_tokens += input_tokens
                            total_output_tokens += output_tokens
                            processed_count += 1
                            
                            # custom_id 파싱: document_criterion_requestid 형태
                            custom_id = result_data["custom_id"]
                            response_content = body["choices"][0]["message"]["content"]
                            
                            # custom_id에서 문서명과 기준 추출
                            parts = custom_id.split('_')
                            if len(parts) >= 3:
                                # 마지막 숫자 부분 제거하고 기준 추출
                                criterion_key = parts[-2]  # 끝에서 두번째가 criterion
                                document_name = '_'.join(parts[:-2])  # 앞부분들이 document name
                                
                                # 응답에서 점수와 근거 파싱
                                score, rationale = self._parse_evaluation_response(response_content)
                                
                                # EvaluationResult 생성
                                eval_result = EvaluationResult(
                                    criterion=criterion_key,
                                    score=score,
                                    rationale=rationale,
                                    raw_response=response_content
                                )
                                
                                # 문서별로 그룹화
                                if document_name not in document_evaluations:
                                    document_evaluations[document_name] = []
                                document_evaluations[document_name].append(eval_result)
                            
                            # raw 결과도 저장
                            raw_results.append({
                                "custom_id": custom_id,
                                "response": response_content,
                                "input_tokens": input_tokens,
                                "output_tokens": output_tokens
                            })
                            
                    except json.JSONDecodeError as e:
                        logger.warning(f"JSON 파싱 실패: {e}")
                        continue
            
            # 실제 비용 계산 (원본 batch 모델 가격으로 계산, 50% 할인 적용)
            input_cost = (total_input_tokens / 1000.0) * self.original_token_prices["input"]
            output_cost = (total_output_tokens / 1000.0) * self.original_token_prices["output"]
            original_total_cost = input_cost + output_cost
            
            batch_discounted_cost = CostInfo(
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                input_cost=input_cost * 0.5,
                output_cost=output_cost * 0.5,
                total_cost=original_total_cost * 0.5
            )
            
            # 할인 전 비용 정보
            actual_cost_info = CostInfo(
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                input_cost=input_cost,
                output_cost=output_cost,
                total_cost=original_total_cost
            )
            
            # 전체 비용에 누적
            self.total_cost_info.input_tokens += batch_discounted_cost.input_tokens
            self.total_cost_info.output_tokens += batch_discounted_cost.output_tokens
            self.total_cost_info.input_cost += batch_discounted_cost.input_cost
            self.total_cost_info.output_cost += batch_discounted_cost.output_cost
            self.total_cost_info.total_cost += batch_discounted_cost.total_cost
            
            # DocumentEvaluation 객체 생성 및 저장
            document_evals = []
            for document_name, evaluations in document_evaluations.items():
                # 10개 기준이 모두 있는지 확인하고 부족한 것은 기본값으로 채우기
                all_criteria = set(self.evaluation_criteria.keys())
                existing_criteria = set(e.criterion for e in evaluations)
                missing_criteria = all_criteria - existing_criteria
                
                for missing_criterion in missing_criteria:
                    logger.warning(f"누락된 기준 {missing_criterion} for {document_name}, 기본값으로 설정")
                    evaluations.append(EvaluationResult(
                        criterion=missing_criterion,
                        score=3,
                        rationale=f"Batch에서 누락된 기준 (기본값)",
                        raw_response=""
                    ))
                
                # 기준 순서 정렬
                evaluations.sort(key=lambda x: list(self.evaluation_criteria.keys()).index(x.criterion))
                
                # 문서별 비용 계산 (균등 분할)
                doc_cost = CostInfo(
                    input_tokens=batch_discounted_cost.input_tokens // len(document_evaluations),
                    output_tokens=batch_discounted_cost.output_tokens // len(document_evaluations),
                    input_cost=batch_discounted_cost.input_cost / len(document_evaluations),
                    output_cost=batch_discounted_cost.output_cost / len(document_evaluations),
                    total_cost=batch_discounted_cost.total_cost / len(document_evaluations)
                )
                
                total_score = sum(e.score for e in evaluations) / len(evaluations)
                
                # DocumentEvaluation 객체 생성
                document_eval = DocumentEvaluation(
                    document_name=document_name,
                    document_content="[Batch에서 다운로드된 결과]",
                    evaluations=evaluations,
                    total_score=total_score,
                    evaluation_time=0.0,  # batch는 시간 측정 불가
                    cost_info=doc_cost
                )
                
                document_evals.append(document_eval)
                
                # 기존 evaluation 저장 형식으로 저장
                self._save_single_evaluation(document_eval)
                
                logger.info(f"Batch 결과 저장 완료: {document_name} ({total_score:.2f}점)")
            
            # 결과 출력
            print(f"Batch 처리 완료:")
            print(f"  처리된 요청: {processed_count}개")
            print(f"  평가된 문서: {len(document_evaluations)}개")
            print(f"  총 입력 토큰: {total_input_tokens:,}개")
            print(f"  총 출력 토큰: {total_output_tokens:,}개")
            print(f"  할인 전 비용: ${actual_cost_info.total_cost:.4f}")
            print(f"  실제 비용 (50% 할인): ${batch_discounted_cost.total_cost:.4f}")
            print(f"  누적 총 비용: ${self.total_cost_info.total_cost:.4f}")
            
            # 문서별 평가 점수 출력
            print(f"\n문서별 평가 결과:")
            for doc_eval in document_evals:
                print(f"  {doc_eval.document_name}: {doc_eval.total_score:.2f}점")
                
            # batch 요약 저장 (전체 결과용)
            self._save_batch_summary(document_evals, batch_id, batch_discounted_cost)
            
            # 상세 raw 결과 저장
            raw_result_file = self.results_path / f"batch_raw_results_{batch_id}.json"
            detailed_results = {
                "batch_id": batch_id,
                "model": self.model,
                "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "summary": {
                    "processed_requests": processed_count,
                    "evaluated_documents": len(document_evaluations),
                    "total_input_tokens": total_input_tokens,
                    "total_output_tokens": total_output_tokens,
                    "original_cost": actual_cost_info.total_cost,
                    "discounted_cost": batch_discounted_cost.total_cost,
                    "discount_applied": "50%"
                },
                "raw_results": raw_results
            }
            
            with open(raw_result_file, 'w', encoding='utf-8') as f:
                json.dump(detailed_results, f, ensure_ascii=False, indent=2)
            
            print(f"\nEvaluation 결과 저장: ./evaluation_results/")
            print(f"Raw 결과 저장: {raw_result_file}")
            return True
            
        except Exception as e:
            logger.error(f"Batch 결과 처리 실패: {e}")
            return False

    def _save_batch_summary(self, document_evals: List[DocumentEvaluation], batch_id: str, batch_cost: CostInfo):
        """Batch 평가 요약 저장"""
        summary_file = self.results_path / f"batch_evaluation_summary_{batch_id}.json"
        
        summary_data = {
            "evaluation_metadata": {
                "batch_id": batch_id,
                "method": "batch_api",
                "model": self.model,
                "total_documents": len(document_evals),
                "evaluation_criteria": [
                    {
                        "key": key,
                        "name": info["name"]
                    }
                    for key, info in self.evaluation_criteria.items()
                ],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "batch_cost_info": {
                    "input_tokens": batch_cost.input_tokens,
                    "output_tokens": batch_cost.output_tokens,
                    "input_cost": batch_cost.input_cost,
                    "output_cost": batch_cost.output_cost,
                    "total_cost": batch_cost.total_cost,
                    "discount_applied": "50%"
                }
            },
            "results": [
                {
                    "document_name": eval.document_name,
                    "total_score": eval.total_score,
                    "scores_by_criterion": {
                        e.criterion: e.score for e in eval.evaluations
                    },
                    "cost_info": {
                        "input_tokens": eval.cost_info.input_tokens,
                        "output_tokens": eval.cost_info.output_tokens,
                        "total_cost": eval.cost_info.total_cost
                    }
                }
                for eval in document_evals
            ],
            "statistics": self._calculate_batch_statistics(document_evals)
        }
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Batch 요약 저장: {summary_file}")

    def _calculate_batch_statistics(self, document_evals: List[DocumentEvaluation]) -> Dict:
        """Batch 평가 통계 계산"""
        if not document_evals:
            return {}
        
        # 각 기준별 점수 수집
        criterion_scores = {}
        for eval in document_evals:
            for e in eval.evaluations:
                if e.criterion not in criterion_scores:
                    criterion_scores[e.criterion] = []
                criterion_scores[e.criterion].append(e.score)
        
        # 통계 계산
        stats = {
            "overall": {
                "mean_score": sum(e.total_score for e in document_evals) / len(document_evals),
                "min_score": min(e.total_score for e in document_evals),
                "max_score": max(e.total_score for e in document_evals)
            },
            "by_criterion": {}
        }
        
        for criterion, scores in criterion_scores.items():
            stats["by_criterion"][criterion] = {
                "name": self.evaluation_criteria[criterion]["name"],
                "mean": sum(scores) / len(scores),
                "min": min(scores),
                "max": max(scores)
            }
        
        return stats

    def evaluate_collected_decisions(self, collected_file: Path = None) -> List[DocumentEvaluation]:
        """모아진 4개 불송치결정서 한번에 평가"""
        if collected_file is None:
            collected_file = Path("./converted_texts/all_decisions.txt")
        
        if not collected_file.exists():
            # 4개 파일을 자동으로 모아서 생성
            self._collect_all_decisions(collected_file)
        
        logger.info(f"모아진 불송치결정서 평가: {collected_file.name}")
        
        with open(collected_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 개별 문서로 분리해서 평가
        sections = content.split("="*60)
        evaluations = []
        
        for i, section in enumerate(sections):
            if section.strip():
                section_name = f"collected_decision_{i+1}"
                evaluation = self.evaluate_document(section.strip(), section_name)
                evaluations.append(evaluation)
                self._save_single_evaluation(evaluation)
        
        return evaluations

    def _collect_all_decisions(self, output_file: Path):
        """4개 불송치결정서를 하나의 파일로 모음"""
        decisions_dir = Path("./converted_texts/decisions")
        decision_files = list(decisions_dir.glob("*_Label.txt"))
        
        if not decision_files:
            raise FileNotFoundError("불송치결정서 정답 파일을 찾을 수 없습니다.")
        
        logger.info(f" {len(decision_files)}개 불송치결정서를 모아서 저장: {output_file}")
        
        with open(output_file, 'w', encoding='utf-8') as out_f:
            out_f.write("=" * 80 + "\n")
            out_f.write("4개 불송치결정서 정답 데이터 모음\n")
            out_f.write("=" * 80 + "\n\n")
            
            for i, decision_file in enumerate(sorted(decision_files), 1):
                out_f.write(f"=" * 60 + "\n")
                out_f.write(f"문서 {i}: {decision_file.stem}\n")
                out_f.write(f"=" * 60 + "\n\n")
                
                with open(decision_file, 'r', encoding='utf-8') as in_f:
                    content = in_f.read().strip()
                    out_f.write(content)
                    out_f.write("\n\n")
        
        logger.info(f"모음 파일 생성 완료: {output_file}")

    def _save_single_evaluation(self, evaluation: DocumentEvaluation):
        """단일 평가 결과 저장"""
        result_file = self.results_path / f"{evaluation.document_name}_evaluation.json"
        
        # JSON 직렬화 가능한 형태로 변환
        result_data = {
            "document_name": evaluation.document_name,
            "total_score": evaluation.total_score,
            "evaluation_time": evaluation.evaluation_time,
            "cost_info": {
                "input_tokens": evaluation.cost_info.input_tokens,
                "output_tokens": evaluation.cost_info.output_tokens,
                "input_cost": evaluation.cost_info.input_cost,
                "output_cost": evaluation.cost_info.output_cost,
                "total_cost": evaluation.cost_info.total_cost
            },
            "evaluations": [
                {
                    "criterion": e.criterion,
                    "criterion_name": self.evaluation_criteria[e.criterion]["name"],
                    "score": e.score,
                    "rationale": e.rationale,
                    "raw_response": e.raw_response
                }
                for e in evaluation.evaluations
            ]
        }
        
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f" 평가 결과 저장: {result_file.name}")

    def _save_summary(self, evaluations: List[DocumentEvaluation]):
        """전체 결과 요약 저장"""
        summary_file = self.results_path / "evaluation_summary.json"
        
        summary_data = {
            "evaluation_metadata": {
                "model": self.model,
                "total_documents": len(evaluations),
                "evaluation_criteria": [
                    {
                        "key": key,
                        "name": info["name"]
                    }
                    for key, info in self.evaluation_criteria.items()
                ],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_cost_info": {
                    "input_tokens": self.total_cost_info.input_tokens,
                    "output_tokens": self.total_cost_info.output_tokens,
                    "input_cost": self.total_cost_info.input_cost,
                    "output_cost": self.total_cost_info.output_cost,
                    "total_cost": self.total_cost_info.total_cost
                }
            },
            "results": [
                {
                    "document_name": eval.document_name,
                    "total_score": eval.total_score,
                    "scores_by_criterion": {
                        e.criterion: e.score for e in eval.evaluations
                    },
                    "cost_info": {
                        "input_tokens": eval.cost_info.input_tokens,
                        "output_tokens": eval.cost_info.output_tokens,
                        "total_cost": eval.cost_info.total_cost
                    }
                }
                for eval in evaluations
            ],
            "statistics": self._calculate_statistics(evaluations)
        }
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f" 요약 결과 저장: {summary_file.name}")

    def _calculate_statistics(self, evaluations: List[DocumentEvaluation]) -> Dict:
        """통계 계산"""
        if not evaluations:
            return {}
        
        # 각 기준별 점수 수집
        criterion_scores = {}
        for eval in evaluations:
            for e in eval.evaluations:
                if e.criterion not in criterion_scores:
                    criterion_scores[e.criterion] = []
                criterion_scores[e.criterion].append(e.score)
        
        # 통계 계산
        stats = {
            "overall": {
                "mean_score": sum(e.total_score for e in evaluations) / len(evaluations),
                "min_score": min(e.total_score for e in evaluations),
                "max_score": max(e.total_score for e in evaluations)
            },
            "by_criterion": {}
        }
        
        for criterion, scores in criterion_scores.items():
            stats["by_criterion"][criterion] = {
                "name": self.evaluation_criteria[criterion]["name"],
                "mean": sum(scores) / len(scores),
                "min": min(scores),
                "max": max(scores)
            }
        
        return stats

    def _save_model_comparison(self, all_model_evaluations: Dict[str, List[DocumentEvaluation]]):
        """모델별 비교 결과 저장"""
        comparison_file = self.results_path / "model_comparison.json"
        
        model_stats = {}
        for model_name, evaluations in all_model_evaluations.items():
            if evaluations:
                total_scores = [e.total_score for e in evaluations]
                total_costs = [e.cost_info.total_cost for e in evaluations]
                
                # 각 기준별 점수 수집
                criterion_scores = {}
                for eval in evaluations:
                    for e in eval.evaluations:
                        if e.criterion not in criterion_scores:
                            criterion_scores[e.criterion] = []
                        criterion_scores[e.criterion].append(e.score)
                
                model_stats[model_name] = {
                    "document_count": len(evaluations),
                    "average_score": sum(total_scores) / len(total_scores),
                    "min_score": min(total_scores),
                    "max_score": max(total_scores),
                    "total_cost": sum(total_costs),
                    "average_cost_per_document": sum(total_costs) / len(total_costs),
                    "scores_by_criterion": {
                        criterion: {
                            "mean": sum(scores) / len(scores),
                            "min": min(scores),
                            "max": max(scores)
                        }
                        for criterion, scores in criterion_scores.items()
                    },
                    "documents": [
                        {
                            "document_name": eval.document_name,
                            "total_score": eval.total_score,
                            "cost": eval.cost_info.total_cost
                        }
                        for eval in evaluations
                    ]
                }
        
        # 모델 순위
        if model_stats:
            ranked_models = sorted(
                model_stats.items(), 
                key=lambda x: x[1]["average_score"], 
                reverse=True
            )
            
            comparison_data = {
                "evaluation_metadata": {
                    "model": self.model,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "total_models": len(model_stats),
                    "total_cost": self.total_cost_info.total_cost
                },
                "model_ranking": [
                    {
                        "rank": i + 1,
                        "model_name": model_name,
                        "average_score": stats["average_score"],
                        "document_count": stats["document_count"],
                        "total_cost": stats["total_cost"]
                    }
                    for i, (model_name, stats) in enumerate(ranked_models)
                ],
                "detailed_statistics": model_stats
            }
            
            with open(comparison_file, 'w', encoding='utf-8') as f:
                json.dump(comparison_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f" 모델 비교 결과 저장: {comparison_file.name}")
            
            # 순위 출력
            print(f"\n 모델 순위 (평균 점수 기준):")
            for i, (model_name, stats) in enumerate(ranked_models[:5], 1):
                print(f"  {i}. {model_name}: {stats['average_score']:.2f}점")

def main():
    """메인 실행 함수"""
    import argparse
    
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge 불송치결정서 품질 평가")
    parser.add_argument(
        "--model",
        default="gpt-5-nano",
        help="사용할 OpenAI 모델 (기본값: gpt-5-nano)"
    )
    parser.add_argument(
        "--decisions-dir",
        type=Path,
        default="./converted_texts/decisions",
        help="불송치결정서 디렉토리 경로"
    )
    parser.add_argument(
        "--single-file",
        type=Path,
        help="단일 파일만 평가"
    )
    parser.add_argument(
        "--model-outputs",
        action="store_true",
        help="모델 출력 결과들을 평가 (model_outputs/ 디렉토리)"
    )
    parser.add_argument(
        "--batch-api",
        action="store_true", 
        help="Batch API 사용 (50% 할인, 24시간 내 완료)"
    )
    parser.add_argument(
        "--collected-decisions",
        action="store_true",
        help="4개 불송치결정서를 모아서 한번에 평가"
    )
    parser.add_argument(
        "--model-outputs-dir",
        type=Path,
        default="./model_outputs",
        help="모델 출력 디렉토리 경로"
    )
    parser.add_argument(
        "--check-batch",
        nargs='?',
        const='',
        help="Batch 작업 상태 확인 (ID 생략 시 최근 batch 확인)"
    )
    parser.add_argument(
        "--download-batch",
        nargs='?',
        const='',
        help="Batch 결과 다운로드 및 실제 비용 계산 (ID 생략 시 최근 batch)"
    )
    
    args = parser.parse_args()
    
    try:
        # Batch 상태 확인만 하는 경우
        if args.check_batch is not None:
            # 저장된 batch 정보에서 원본 모델 가져오기
            batch_info_file = Path("latest_batch.json")
            original_model = args.model  # 기본값
            
            if batch_info_file.exists():
                with open(batch_info_file, 'r', encoding='utf-8') as f:
                    batch_info = json.load(f)
                original_model = batch_info.get("model", args.model)
                logger.info(f"저장된 batch 모델 정보 사용: {original_model}")
            
            judge = LLMJudge(model=original_model)
            batch_id = args.check_batch if args.check_batch else None
            judge.check_batch_status(batch_id)
            return 0
        
        # Batch 결과 다운로드만 하는 경우
        if args.download_batch is not None:
            # 저장된 batch 정보에서 원본 모델 가져오기
            batch_info_file = Path("latest_batch.json")
            original_model = args.model  # 기본값
            
            if batch_info_file.exists():
                with open(batch_info_file, 'r', encoding='utf-8') as f:
                    batch_info = json.load(f)
                original_model = batch_info.get("model", args.model)
                logger.info(f"저장된 batch 모델 정보 사용: {original_model}")
            
            judge = LLMJudge(model=original_model)
            batch_id = args.download_batch if args.download_batch else None
            success = judge.download_and_process_batch_results(batch_id)
            if success:
                print(f"\n총 비용 (다운로드 포함): ${judge.total_cost_info.total_cost:.4f}")
            return 0 if success else 1
        
        # LLM Judge 초기화
        judge = LLMJudge(model=args.model)
        
        if args.single_file:
            # 단일 파일 평가
            logger.info(f"단일 파일 평가: {args.single_file}")
            
            if not args.single_file.exists():
                logger.error(f"파일을 찾을 수 없습니다: {args.single_file}")
                return 1
            
            with open(args.single_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            evaluation = judge.evaluate_document(content, args.single_file.stem)
            judge._save_single_evaluation(evaluation)
            
        elif args.model_outputs:
            # 모델 출력 결과들 평가
            if args.batch_api:
                logger.info("Batch API로 모든 요청 제출")
                batch_id = judge.evaluate_model_outputs(args.model_outputs_dir, use_batch_api=True)
                print(f"\nBatch 제출 완료. ID: {batch_id}")
                print(f"50% 할인 적용")
                print(f"완료 예상 시간: 24시간 이내")
                print(f"상태 확인: python llm_judge.py --check-batch")
                print(f"완료 후 다운로드: python llm_judge.py --download-batch")
                return 0
            else:
                logger.info("모델 출력 결과 평가 시작")
                all_model_evaluations = judge.evaluate_model_outputs(args.model_outputs_dir)
            
            if not args.batch_api:
                # 결과 출력
                print(f"\n{'='*60}")
                print(" 모델별 평가 완료 결과")
                print(f"{'='*60}")
                
                for model_name, evaluations in all_model_evaluations.items():
                    if evaluations:
                        avg_score = sum(e.total_score for e in evaluations) / len(evaluations)
                        print(f"\n {model_name}: {avg_score:.2f}점 평균 ({len(evaluations)}개 문서)")
                
                # 총 비용 출력  
                print(f"\n총 비용: ${judge.total_cost_info.total_cost:.4f}")
                    
        elif args.collected_decisions:
            # 모아진 4개 불송치결정서 평가
            logger.info("모아진 불송치결정서 평가 시작")
            evaluations = judge.evaluate_collected_decisions()
            
            # 결과 출력
            print(f"\n{'='*60}")
            print(" 모아진 불송치결정서 평가 완료")
            print(f"{'='*60}")
            
            for evaluation in evaluations:
                print(f"\n {evaluation.document_name}: {evaluation.total_score:.2f}점")
            
            # 총 비용 출력
            print(f"\n총 비용: ${judge.total_cost_info.total_cost:.4f}")
                
        else:
            # 전체 디렉토리 평가 (기본)
            if args.batch_api:
                logger.info("4개 불송치결정서 Batch API로 제출")
                batch_id = judge.evaluate_all_decisions(args.decisions_dir, use_batch_api=True)
                print(f"\nBatch 제출 완료. ID: {batch_id}")
                print(f"50% 할인 적용")
                print(f"완료 예상 시간: 24시간 이내")
                print(f"상태 확인: python llm_judge.py --check-batch")
                print(f"완료 후 다운로드: python llm_judge.py --download-batch")
                return 0
            else:
                evaluations = judge.evaluate_all_decisions(args.decisions_dir)
                
                # 결과 출력
                print(f"\n{'='*60}")
                print(" 평가 완료 결과")
                print(f"{'='*60}")
                
                for evaluation in evaluations:
                    print(f"\n {evaluation.document_name}: {evaluation.total_score:.2f}점 (${evaluation.cost_info.total_cost:.4f})")
                    for e in evaluation.evaluations:
                        criterion_name = judge.evaluation_criteria[e.criterion]["name"]
                        print(f"  • {criterion_name}: {e.score}점")
                
                # 총 비용 출력
                print(f"\n총 비용: ${judge.total_cost_info.total_cost:.4f}")
        
        print(f"\n 결과가 저장되었습니다: ./evaluation_results/")
        
    except KeyboardInterrupt:
        logger.info("사용자에 의해 중단됨")
        return 1
    except Exception as e:
        logger.error(f"실행 중 오류: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main() or 0)
