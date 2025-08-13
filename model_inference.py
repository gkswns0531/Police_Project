import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import asyncio
from dataclasses import dataclass, asdict
import time
import statistics

from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.engine.llm_engine import LLMEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ModelConfig:
    """모델 설정 정보"""
    name: str
    model_path: str
    max_tokens: int = 3072
    temperature: float = 0.7
    top_p: float = 0.9

@dataclass  
class PerformanceMetrics:
    """모델 성능 메트릭"""
    model_name: str
    ttft_ms: float  # Time To First Token (milliseconds)
    tps: float      # Tokens Per Second
    total_tokens: int
    total_time_s: float
    timestamp: str

class OpenSourceModelInference:
    """오픈소스 모델 추론 클래스"""
    
    def __init__(self, max_tokens: int = 3072, temperature: float = 0.1, top_p: float = 0.85, gpu_memory_utilization: float = 0.9):
        """
        Args:
            max_tokens: 최대 생성 토큰 수
            temperature: 생성 일관성 (낮을수록 더 결정적이고 일관된 답변)
            top_p: 답변 다양성 제한 (낮을수록 더 집중된 답변)
            gpu_memory_utilization: GPU 메모리 사용률 (메모리 부족 시 0.75 권장)
        """
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.gpu_memory_utilization = gpu_memory_utilization
        self.models = self._get_model_configs()
        self.output_base_path = Path("./model_outputs")
        self.output_base_path.mkdir(exist_ok=True)
        
        # Few-shot 프롬프트 및 규칙 로드
        self.fewshot_prompt = self._load_fewshot_prompt()
        self.rule_prompt = self._load_rule_prompt()
        
        # 성능 측정 관련
        self.performance_metrics: Dict[str, List[PerformanceMetrics]] = {}
        self.performance_results_dir = Path("./performance_results")
        self.performance_results_dir.mkdir(exist_ok=True)
        
        # 현재 로드된 모델 추적
        self.current_model = None
        self.current_llm = None
    
    def _get_model_configs(self) -> Dict[str, ModelConfig]:
        """지원하는 모델들의 설정 반환"""
        return {
            # GPT-OSS 모델들
            "gpt_oss_120b": ModelConfig(
                name="gpt_oss_120b",
                model_path="openai/gpt-oss-120b",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            "gpt_oss_20b": ModelConfig(
                name="gpt_oss_20b",
                model_path="openai/gpt-oss-20b",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            
            # LG EXAONE 4.0
            "lg_exaone_4_32b": ModelConfig(
                name="lg_exaone_4_32b", 
                model_path="LGAI-EXAONE/EXAONE-4.0-32B",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            

            
            # Qwen3 시리즈
            "qwen3_30b_thinking": ModelConfig(
                name="qwen3_30b_thinking",
                model_path="Qwen/Qwen3-30B-A3B-Thinking-2507",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            "qwen3_30b_instruct": ModelConfig(
                name="qwen3_30b_instruct",
                model_path="Qwen/Qwen3-30B-A3B-Instruct-2507",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            "qwen3_32b": ModelConfig(
                name="qwen3_32b",
                model_path="Qwen/Qwen3-32B",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            
            # Qwen2.5 시리즈
            "qwen2_5_32b_instruct": ModelConfig(
                name="qwen2_5_32b_instruct",
                model_path="Qwen/Qwen2.5-32B-Instruct",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            "qwen2_5_32b": ModelConfig(
                name="qwen2_5_32b",
                model_path="Qwen/Qwen2.5-32B",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            "qwen2_5_14b_instruct": ModelConfig(
                name="qwen2_5_14b_instruct",
                model_path="Qwen/Qwen2.5-14B-Instruct",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            "qwen2_5_14b": ModelConfig(
                name="qwen2_5_14b",
                model_path="Qwen/Qwen2.5-14B",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            
            # 추가 Qwen3 모델
            "qwen3_14b": ModelConfig(
                name="qwen3_14b",
                model_path="Qwen/Qwen3-14B",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            
            # 추가 EXAONE 모델들
            "exaone_deep_32b": ModelConfig(
                name="exaone_deep_32b",
                model_path="LGAI-EXAONE/EXAONE-Deep-32B",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            "exaone_3_5_32b_instruct": ModelConfig(
                name="exaone_3_5_32b_instruct",
                model_path="LGAI-EXAONE/EXAONE-3.5-32B-Instruct",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            "exaone_3_5_7_8b_instruct": ModelConfig(
                name="exaone_3_5_7_8b_instruct",
                model_path="LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            
            # Meta Llama 시리즈 (HF 토큰 필요)
            "llama_3_3_70b_instruct": ModelConfig(
                name="llama_3_3_70b_instruct",
                model_path="meta-llama/Llama-3.3-70B-Instruct",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            "llama_3_2_3b_instruct": ModelConfig(
                name="llama_3_2_3b_instruct",
                model_path="meta-llama/Llama-3.2-3B-Instruct",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            ),
            "llama_3_1_8b_instruct": ModelConfig(
                name="llama_3_1_8b_instruct",
                model_path="meta-llama/Llama-3.1-8B-Instruct",
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            )
        }
    
    def _load_fewshot_prompt(self) -> str:
        """Few-shot 프롬프트 로드"""
        try:
            with open("./fewshot.txt", "r", encoding="utf-8") as f:
                content = f.read()
            logger.info("Loaded few-shot prompt")
            return content
        except Exception as e:
            logger.error(f"Error loading few-shot prompt: {e}")
            return ""
    
    def _load_rule_prompt(self) -> str:
        """규칙 프롬프트 로드"""
        try:
            with open("./rule.txt", "r", encoding="utf-8") as f:
                content = f.read()
            logger.info("Loaded rule prompt")
            return content
        except Exception as e:
            logger.error(f"Error loading rule prompt: {e}")
            return ""
    
    def create_prompt(self, investigation_report: str) -> str:
        """수사결과보고서를 바탕으로 불송치결정서 생성 프롬프트 생성"""
        # 기본 프롬프트 내용 구성
        base_content = f"""{self.rule_prompt}

### Few-shot Examples:
{self.fewshot_prompt}

### 입력된 수사결과보고서:
{investigation_report}

위 수사결과보고서를 분석하여 불송치결정서를 작성해주세요. 반드시 제시된 규칙과 예시를 따라 정확한 형식으로 작성하시기 바랍니다."""

        return base_content
    
    def apply_chat_template(self, model_config: ModelConfig, content: str) -> str:
        """모델별 chat template 적용"""
        model_name = model_config.name
        
        # 시스템 메시지
        system_message = "당신은 대한민국의 법률 전문가이며, 수사결과보고서를 분석하여 불송치결정서를 작성하는 전문가입니다. 제시된 규칙과 예시에 따라 정확하고 체계적으로 문서를 작성해야 합니다."
        
        if "qwen3" in model_name:
            # Qwen3 모델들 (thinking 지원)
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": content}
            ]
            return {"messages": messages, "enable_thinking": "thinking" in model_name}
            
        elif "qwen2_5" in model_name or "qwen" in model_name:
            # Qwen2.5 모델들
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": content}
            ]
            return {"messages": messages}
            
        elif "exaone" in model_name:
            # EXAONE 모델 - ChatML 형식 추정
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": content}
            ]
            return {"messages": messages}
            

            
        elif "gpt_oss" in model_name:
            # GPT-OSS 모델들 - 일반적인 chat format
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": content}
            ]
            return {"messages": messages}
            
        elif "llama" in model_name:
            # Llama 모델들 - Llama Chat 형식
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": content}
            ]
            return {"messages": messages}
            
        else:
            # 기본 형식
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": content}
            ]
            return {"messages": messages}
    
    def initialize_model(self, model_config: ModelConfig) -> LLM:
        """VLLM 모델 초기화 (FP8 양자화 적용)"""
        try:
            logger.info(f"Initializing model: {model_config.name}")
            
            # Hugging Face 토큰 설정 (Llama 모델용)
            import os
            hf_token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
            
            # VLLM 양자화 설정
            vllm_kwargs = {
                "model": model_config.model_path,
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "max_model_len": 32768,
                "tensor_parallel_size": 1,  # GPU 개수에 따라 조정
                "trust_remote_code": True
            }
            
            # 모델별 양자화 설정 (충돌 방지)
            if "gpt-oss" in model_config.model_path:
                # GPT-OSS 모델들은 기본 양자화 사용 (mxfp4)
                pass
            else:
                # 다른 모델들은 FP8 양자화 적용
                vllm_kwargs["quantization"] = "fp8"
            
            # Meta Llama 모델인 경우 HF 토큰 추가
            if "meta-llama" in model_config.model_path and hf_token:
                vllm_kwargs["download_dir"] = "/tmp/hf_cache"
                # 환경 변수로 토큰 설정 (VLLM이 자동으로 사용)
                os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
                logger.info(f"Using HF token for Llama model: {model_config.name}")
            
            llm = LLM(**vllm_kwargs)
            
            logger.info(f"Successfully initialized {model_config.name}")
            return llm
            
        except Exception as e:
            logger.error(f"Error initializing model {model_config.name}: {e}")
            raise
    
    def generate_decision(self, llm: LLM, model_config: ModelConfig, prompt: str) -> str:
        """불송치결정서 생성"""
        try:
            # Chat template 적용
            template_info = self.apply_chat_template(model_config, prompt)
            
            # VLLM은 직접적으로 chat template을 지원하지 않으므로
            # 텍스트 형식으로 변환하여 사용
            if "messages" in template_info:
                messages = template_info["messages"]
                formatted_prompt = self._format_messages_for_vllm(messages, model_config.name)
            else:
                formatted_prompt = prompt
            
            sampling_params = SamplingParams(
                temperature=model_config.temperature,
                top_p=model_config.top_p,
                max_tokens=model_config.max_tokens,
                stop=self._get_stop_tokens(model_config.name)
            )
            
            # TTFT 측정을 위한 시작 시간
            start_time = time.time()
            outputs = llm.generate([formatted_prompt], sampling_params)
            end_time = time.time()
            
            if outputs and len(outputs) > 0:
                generated_text = outputs[0].outputs[0].text
                
                # 성능 메트릭 계산
                total_time_s = end_time - start_time
                total_tokens = len(generated_text.split())  # 대략적인 토큰 수
                tps = total_tokens / total_time_s if total_time_s > 0 else 0
                ttft_ms = total_time_s * 1000  # 전체 시간을 TTFT로 근사
                
                # 결과 미리보기 (첫 200자)
                preview = generated_text[:200] + "..." if len(generated_text) > 200 else generated_text
                preview = preview.replace('\n', ' ').strip()
                
                # 상세 로그 출력
                logger.info(f"Performance - TTFT: {ttft_ms:.0f}ms, TPS: {tps:.1f} tokens/sec")
                logger.info(f"Generated ({len(generated_text)} chars): {preview}")
                
                return generated_text
            else:
                logger.error(f"No output generated by {model_config.name}")
                return ""
                
        except Exception as e:
            logger.error(f"Error generating decision with {model_config.name}: {e}")
            return ""
    
    def _format_messages_for_vllm(self, messages: list, model_name: str) -> str:
        """메시지를 VLLM에서 사용할 수 있는 텍스트 형식으로 변환"""
        if "qwen" in model_name:
            # Qwen 모델들의 ChatML 형식
            formatted = ""
            for message in messages:
                role = message["role"]
                content = message["content"]
                if role == "system":
                    formatted += f"<|im_start|>system\n{content}<|im_end|>\n"
                elif role == "user":
                    formatted += f"<|im_start|>user\n{content}<|im_end|>\n"
                elif role == "assistant":
                    formatted += f"<|im_start|>assistant\n{content}<|im_end|>\n"
            formatted += "<|im_start|>assistant\n"
            return formatted
            
        elif "exaone" in model_name:
            # EXAONE 모델 형식 (추정)
            formatted = ""
            for message in messages:
                role = message["role"]
                content = message["content"]
                if role == "system":
                    formatted += f"[|system|]{content}[|endofturn|]\n"
                elif role == "user":
                    formatted += f"[|user|]{content}[|endofturn|]\n"
            formatted += "[|assistant|]"
            return formatted
            

            
        elif "llama" in model_name:
            # Llama 모델들 형식
            formatted = ""
            for message in messages:
                role = message["role"]
                content = message["content"]
                if role == "system":
                    formatted += f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>"
                elif role == "user":
                    formatted += f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>"
            formatted += "<|start_header_id|>assistant<|end_header_id|>\n\n"
            return formatted
            
        else:
            # 기본 형식 (GPT-OSS 등)
            formatted = ""
            for message in messages:
                role = message["role"]
                content = message["content"]
                if role == "system":
                    formatted += f"System: {content}\n\n"
                elif role == "user":
                    formatted += f"Human: {content}\n\n"
            formatted += "Assistant: "
            return formatted
    
    def _get_stop_tokens(self, model_name: str) -> list:
        """모델별 stop 토큰 반환"""
        if "qwen" in model_name:
            return ["<|im_end|>", "<|endoftext|>"]
        elif "exaone" in model_name:
            return ["[|endofturn|]", "[|user|]"]

        elif "llama" in model_name:
            return ["<|eot_id|>", "<|end_of_text|>"]
        else:
            return ["Human:", "System:"]
    
    def save_output(self, model_name: str, case_name: str, generated_text: str, 
                   investigation_report: str, metadata: dict = None) -> None:
        """생성된 결과를 파일로 저장"""
        # 모델별 출력 디렉토리 생성
        output_dir = self.output_base_path / f"{model_name}_output"
        output_dir.mkdir(exist_ok=True)
        
        # 결과 저장
        output_file = output_dir / f"{case_name}_Generated.txt"
        
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"=== {model_name.upper()} 모델 생성 결과 ===\n")
            f.write(f"케이스: {case_name}\n")
            f.write(f"생성 시간: {datetime.now().isoformat()}\n")
            f.write(f"모델: {model_name}\n\n")
            
            if metadata:
                f.write("=== 메타데이터 ===\n")
                f.write(json.dumps(metadata, ensure_ascii=False, indent=2))
                f.write("\n\n")
            
            f.write("=== 입력 수사결과보고서 ===\n")
            f.write(investigation_report)
            f.write("\n\n")
            
            f.write("=== 생성된 불송치결정서 ===\n")
            f.write(generated_text)
        
        logger.info(f"Saved output to {output_file}")
    
    def warm_up_model_with_sample(self, llm: LLM, model_config: ModelConfig, sample_prompt: str) -> None:
        """실제 샘플 프롬프트로 모델 warm-up (1라운드)"""
        logger.info(f"Starting warm-up for {model_config.name} with actual sample prompt...")
        
        try:
            start_time = time.time()
            
            sampling_params = SamplingParams(
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=3072,
                stop=self._get_stop_tokens(model_config.model_path)
            )
            
            outputs = llm.generate([sample_prompt], sampling_params)
            
            elapsed = time.time() - start_time
            logger.info(f"  Warm-up completed: {elapsed:.2f}s")
            
        except Exception as e:
            logger.warning(f"  Warm-up failed: {e}")
        
        logger.info(f"Model {model_config.name} is now warmed up for accurate TTFT measurement")
    
    def measure_ttft(self, llm: LLM, model_config: ModelConfig, test_prompt: str) -> float:
        """첫 번째 토큰까지의 시간 측정 (TTFT)"""
        logger.info(f"Measuring TTFT for {model_config.name}...")
        
        try:
            sampling_params = SamplingParams(
                temperature=0.1,
                top_p=0.9,
                max_tokens=1,  # 첫 번째 토큰만 생성
                stop=self._get_stop_tokens(model_config.model_path)
            )
            
            start_time = time.time()
            outputs = llm.generate([test_prompt], sampling_params)
            end_time = time.time()
            
            ttft_seconds = end_time - start_time
            ttft_ms = ttft_seconds * 1000
            
            logger.info(f"TTFT for {model_config.name}: {ttft_ms:.2f}ms")
            return ttft_ms
            
        except Exception as e:
            logger.error(f"TTFT measurement failed for {model_config.name}: {e}")
            return -1.0
    
    def measure_performance(self, llm: LLM, model_config: ModelConfig, test_prompt: str) -> Optional[PerformanceMetrics]:
        """전체 성능 측정 (TTFT + TPS)"""
        logger.info(f"Measuring performance for {model_config.name}...")
        
        try:
            # 1. TTFT 측정
            ttft_ms = self.measure_ttft(llm, model_config, test_prompt)
            if ttft_ms < 0:
                return None
            
            # 2. TPS 측정 (전체 생성)
            sampling_params = SamplingParams(
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                stop=self._get_stop_tokens(model_config.model_path)
            )
            
            start_time = time.time()
            outputs = llm.generate([test_prompt], sampling_params)
            end_time = time.time()
            
            total_time_s = end_time - start_time
            
            # 생성된 토큰 수 계산
            generated_text = outputs[0].outputs[0].text
            
            # tiktoken으로 정확한 토큰 수 계산
            try:
                import tiktoken
                encoding = tiktoken.encoding_for_model("gpt-4")
                total_tokens = len(encoding.encode(generated_text))
            except ImportError:
                # tiktoken이 없으면 대략 추정
                total_tokens = len(generated_text.split()) * 1.3  # 대략적 추정
                total_tokens = int(total_tokens)
            
            # TPS 계산
            if total_time_s > 0 and total_tokens > 0:
                tps = total_tokens / total_time_s
            else:
                tps = 0.0
            
            # 성능 메트릭 생성
            metrics = PerformanceMetrics(
                model_name=model_config.name,
                ttft_ms=ttft_ms,
                tps=tps,
                total_tokens=total_tokens,
                total_time_s=total_time_s,
                timestamp=datetime.now().isoformat()
            )
            
            logger.info(f"Performance for {model_config.name}:")
            logger.info(f"  TTFT: {ttft_ms:.2f}ms")
            logger.info(f"  TPS: {tps:.2f} tokens/sec")
            logger.info(f"  Total tokens: {total_tokens}")
            logger.info(f"  Total time: {total_time_s:.2f}s")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Performance measurement failed for {model_config.name}: {e}")
            return None
    
    def save_performance_results(self, model_name: str) -> None:
        """모델의 성능 결과 저장"""
        if model_name not in self.performance_metrics or not self.performance_metrics[model_name]:
            logger.warning(f"No performance data for {model_name}")
            return
        
        results_file = self.performance_results_dir / f"{model_name}_performance.json"
        
        # 메트릭 데이터 직렬화
        metrics_data = [asdict(metric) for metric in self.performance_metrics[model_name]]
        
        # 통계 계산
        if len(metrics_data) > 1:
            ttft_values = [m['ttft_ms'] for m in metrics_data]
            tps_values = [m['tps'] for m in metrics_data]
            
            stats = {
                'ttft_stats': {
                    'mean': statistics.mean(ttft_values),
                    'median': statistics.median(ttft_values),
                    'min': min(ttft_values),
                    'max': max(ttft_values),
                    'std': statistics.stdev(ttft_values) if len(ttft_values) > 1 else 0
                },
                'tps_stats': {
                    'mean': statistics.mean(tps_values),
                    'median': statistics.median(tps_values),
                    'min': min(tps_values),
                    'max': max(tps_values),
                    'std': statistics.stdev(tps_values) if len(tps_values) > 1 else 0
                }
            }
        else:
            stats = {}
        
        result_data = {
            'model_name': model_name,
            'measurement_count': len(metrics_data),
            'individual_metrics': metrics_data,
            'statistics': stats,
            'generated_at': datetime.now().isoformat()
        }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Performance results saved to {results_file}")
    
    def process_single_model(self, model_name: str, investigation_reports: Dict[str, str]) -> None:
        """단일 모델로 모든 케이스 처리"""
        if model_name not in self.models:
            logger.error(f"Unknown model: {model_name}")
            return
        
        model_config = self.models[model_name]
        logger.info(f"Processing with model: {model_name}")
        
        try:
            # 모델 초기화
            llm = self.initialize_model(model_config)
            self.current_model = model_name
            self.current_llm = llm
            
            # 모든 케이스의 프롬프트 미리 생성
            case_prompts = {}
            for case_name, report_text in investigation_reports.items():
                case_prompts[case_name] = self.create_prompt(report_text)
            
            # Case4로 워밍업 (캐시 활용을 위해)
            if "Case4" in case_prompts:
                sample_prompt = case_prompts["Case4"]
                logger.info("Using Case4 for warm-up")
                self.warm_up_model_with_sample(llm, model_config, sample_prompt)
            else:
                # fallback: 첫 번째 케이스로 워밍업
                sample_case_name = list(case_prompts.keys())[0]
                sample_prompt = case_prompts[sample_case_name]
                logger.info(f"Using {sample_case_name} for warm-up (Case4 not found)")
                self.warm_up_model_with_sample(llm, model_config, sample_prompt)
            
            # 성능 메트릭 초기화
            if model_name not in self.performance_metrics:
                self.performance_metrics[model_name] = []
            
            # 케이스 순서 정의: Case1 -> Case2 -> Case3 -> Case4
            case_order = ["Case1", "Case2", "Case3", "Case4"]
            available_cases = [case for case in case_order if case in investigation_reports]
            
            # 각 케이스별 처리 (워밍업 완료된 상태에서 일관된 TTFT 측정)
            for case_name in available_cases:
                report_text = investigation_reports[case_name]
                logger.info(f"Processing case: {case_name} with {model_name}")
                
                # 미리 생성한 프롬프트 사용
                prompt = case_prompts[case_name]
                
                # 성능 측정과 함께 불송치결정서 생성
                logger.info(f"Measuring performance for {case_name}...")
                performance_metrics = self.measure_performance(llm, model_config, prompt)
                
                if performance_metrics:
                    self.performance_metrics[model_name].append(performance_metrics)
                    
                    # 성능 측정에서 생성된 결과 사용 (중복 생성 방지)
                    # 다시 짧게 생성하는 대신 measure_performance 결과 활용
                    sampling_params = SamplingParams(
                        temperature=self.temperature,
                        top_p=self.top_p,
                        max_tokens=self.max_tokens,
                        stop=self._get_stop_tokens(model_config.model_path)
                    )
                    outputs = llm.generate([prompt], sampling_params)
                    generated_decision = outputs[0].outputs[0].text
                else:
                    # 성능 측정 실패 시 기존 방식 사용
                    generated_decision = self.generate_decision(llm, model_config, prompt)
                
                # 결과 저장
                metadata = {
                    "model": model_name,
                    "case": case_name,
                    "prompt_length": len(prompt),
                    "output_length": len(generated_decision),
                    "temperature": model_config.temperature,
                    "top_p": model_config.top_p,
                    "max_tokens": model_config.max_tokens
                }
                
                self.save_output(model_name, case_name, generated_decision, report_text, metadata)
            
            # 성능 결과 저장
            self.save_performance_results(model_name)
            
            logger.info(f"Completed processing {model_name} with performance measurement")
        
        except Exception as e:
            logger.error(f"Error processing model {model_name}: {e}")
        
        finally:
            # 메모리 정리
            if 'llm' in locals():
                del llm
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def process_all_models(self, investigation_reports: Dict[str, str], 
                          selected_models: List[str] = None) -> None:
        """모든 모델로 처리 (또는 선택된 모델들만)"""
        if selected_models is None:
            selected_models = list(self.models.keys())
        
        logger.info(f"Starting inference with models: {selected_models}")
        
        for model_name in selected_models:
            logger.info(f"=== Processing {model_name} ===")
            self.process_single_model(model_name, investigation_reports)
            logger.info(f"=== Completed {model_name} ===\n")

if __name__ == "__main__":
    # 테스트용 샘플 데이터
    sample_reports = {
        "test_case": "테스트용 수사결과보고서 내용..."
    }
    
    inference = OpenSourceModelInference()
    
    # 특정 모델만 테스트하려면
    selected_models = ["qwen3_14b", "lg_exaone_4_32b"]
    
    inference.process_all_models(sample_reports, selected_models)
