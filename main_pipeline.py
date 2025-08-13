#!/usr/bin/env python3
"""
수사결과보고서 기반 불송치결정서 생성 파이프라인

이 스크립트는 다음 작업들을 수행합니다:
1. PDF 파일들을 텍스트로 변환
2. 각 오픈소스 모델로 불송치결정서 생성
3. 결과를 각 모델별 디렉토리에 저장
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List, Dict
import time

# 모듈 import
from pdf_converter import PDFConverter
from model_inference import OpenSourceModelInference

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class DecisionGenerationPipeline:
    """불송치결정서 생성 파이프라인 관리 클래스"""
    
    def __init__(self, eval_data_path: str = "./eval_data", max_tokens: int = 3072, 
                 temperature: float = 0.1, top_p: float = 0.85, 
                 gpu_memory_utilization: float = 0.9):
        self.eval_data_path = Path(eval_data_path)
        self.pdf_converter = PDFConverter(eval_data_path)
        self.model_inference = OpenSourceModelInference(max_tokens, temperature, top_p, gpu_memory_utilization)
        
        # 지원 모델 목록
        self.available_models = list(self.model_inference.models.keys())
        
        # 모델 그룹 정의 (디스크 효율적인 배치 처리용)
        self.model_groups = self._define_model_groups()
        
        logger.info(f"Initialized pipeline with eval data path: {eval_data_path}")
        logger.info(f"Deterministic parameters: max_tokens={max_tokens}, temperature={temperature} (일관성 우선), top_p={top_p} (집중된 답변)")
        logger.info(f"Available models: {self.available_models}")
        logger.info(f"Model groups: {list(self.model_groups.keys())}")
    
    def _define_model_groups(self) -> Dict[str, List[str]]:
        """디스크 효율적인 배치 처리를 위한 모델 그룹 정의"""
        return {
            "gpt_oss": [
                "gpt_oss_120b", "gpt_oss_20b"
            ],
            "exaone": [
                "lg_exaone_4_32b", "exaone_deep_32b", 
                "exaone_3_5_32b_instruct", "exaone_3_5_7_8b_instruct"
            ],
            "qwen3": [
                "qwen3_30b_thinking", "qwen3_30b_instruct", 
                "qwen3_32b", "qwen3_14b"
            ],
            "qwen2_5": [
                "qwen2_5_32b_instruct", "qwen2_5_32b",
                "qwen2_5_14b_instruct", "qwen2_5_14b"
            ],
            "llama": [
                "llama_3_3_70b_instruct", "llama_3_2_3b_instruct",
                "llama_3_1_8b_instruct"
            ]
        }
    
    def check_prerequisites(self) -> bool:
        """실행 전 필수 요건 확인"""
        logger.info("Checking prerequisites...")
        
        # eval_data 폴더 확인
        if not self.eval_data_path.exists():
            logger.error(f"Eval data path not found: {self.eval_data_path}")
            return False
        
        # PDF 파일들 확인
        pairs = self.pdf_converter.get_case_pairs()
        if not pairs:
            logger.error("No valid case pairs found")
            return False
        
        logger.info(f"Found {len(pairs)} case pairs")
        for case_name, report_path, decision_path in pairs:
            logger.info(f"  - {case_name}: {report_path.name} -> {decision_path.name}")
        
        # LibreOffice 설치 확인
        try:
            import subprocess
            result = subprocess.run(['libreoffice', '--version'], 
                                 capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                logger.warning("LibreOffice not available, will use alternative conversion")
        except Exception:
            logger.warning("LibreOffice not found, will use alternative conversion")
        
        # CUDA 확인 (선택사항)
        try:
            import torch
            if torch.cuda.is_available():
                logger.info(f"CUDA available with {torch.cuda.device_count()} GPU(s)")
            else:
                logger.warning("CUDA not available, inference will be slower")
        except ImportError:
            logger.warning("PyTorch not available")
        
        return True
    
    def convert_pdf_files(self) -> Dict[str, str]:
        """PDF 파일들을 텍스트로 변환"""
        logger.info("=== Starting PDF to Text Conversion ===")
        
        try:
            converted_reports = self.pdf_converter.convert_all_pdfs()
            
            # 수사결과보고서만 추출
            investigation_reports = {}
            for case_name, data in converted_reports.items():
                investigation_reports[case_name] = data['report']
                logger.info(f"Converted {case_name}: {len(data['report'])} characters")
            
            logger.info("=== PDF Conversion Completed ===")
            return investigation_reports
            
        except Exception as e:
            logger.error(f"Error during PDF conversion: {e}")
            raise
    
    def run_model_inference(self, investigation_reports: Dict[str, str], 
                          selected_models: List[str] = None) -> None:
        """모델 추론 실행"""
        if selected_models is None:
            selected_models = self.available_models
        
        # 선택된 모델들이 유효한지 확인
        invalid_models = [m for m in selected_models if m not in self.available_models]
        if invalid_models:
            logger.error(f"Invalid models specified: {invalid_models}")
            logger.error(f"Available models: {self.available_models}")
            return
        
        logger.info("=== Starting Model Inference ===")
        logger.info(f"Selected models: {selected_models}")
        logger.info(f"Cases to process: {list(investigation_reports.keys())}")
        
        try:
            self.model_inference.process_all_models(investigation_reports, selected_models)
            logger.info("=== Model Inference Completed ===")
            
        except Exception as e:
            logger.error(f"Error during model inference: {e}")
            raise
    
    def generate_summary_report(self) -> None:
        """실행 결과 요약 보고서 생성"""
        logger.info("Generating summary report...")
        
        output_base = Path("./model_outputs")
        summary_file = Path("./execution_summary.txt")
        
        try:
            with open(summary_file, "w", encoding="utf-8") as f:
                f.write("=== 불송치결정서 생성 파이프라인 실행 결과 요약 ===\n")
                f.write(f"실행 시간: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                # 각 모델별 결과 확인
                for model_name in self.available_models:
                    model_output_dir = output_base / f"{model_name}_output"
                    
                    if model_output_dir.exists():
                        output_files = list(model_output_dir.glob("*.txt"))
                        f.write(f"## {model_name.upper()}\n")
                        f.write(f"  - 출력 파일 수: {len(output_files)}\n")
                        
                        for output_file in output_files:
                            file_size = output_file.stat().st_size
                            f.write(f"  - {output_file.name}: {file_size:,} bytes\n")
                        f.write("\n")
                    else:
                        f.write(f"## {model_name.upper()}\n")
                        f.write("  - 결과 없음\n\n")
                
                f.write("=== 실행 완료 ===\n")
            
            logger.info(f"Summary report saved to: {summary_file}")
            
        except Exception as e:
            logger.error(f"Error generating summary report: {e}")
    
    def run_full_pipeline(self, selected_models: List[str] = None) -> None:
        """전체 파이프라인 실행"""
        start_time = time.time()
        
        try:
            logger.info("=== Starting Full Pipeline ===")
            
            # 1. 사전 요구사항 확인
            if not self.check_prerequisites():
                logger.error("Prerequisites check failed")
                return
            
            # 2. PDF 파일 변환
            investigation_reports = self.convert_pdf_files()
            
            if not investigation_reports:
                logger.error("No investigation reports converted")
                return
            
            # 3. 모델 추론 실행
            self.run_model_inference(investigation_reports, selected_models)
            
            # 4. 요약 보고서 생성
            self.generate_summary_report()
            
            # 실행 시간 계산
            execution_time = time.time() - start_time
            logger.info(f"=== Pipeline Completed Successfully ===")
            logger.info(f"Total execution time: {execution_time:.2f} seconds")
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise

    def run_grouped_pipeline(self, target_groups: List[str] = None, target_models: List[str] = None) -> None:
        """디스크 효율적인 그룹별 배치 처리로 파이프라인 실행"""
        try:
            # 전제 조건 확인
            if not self.check_prerequisites():
                raise RuntimeError("Prerequisites not met")
            
            # PDF 파일 변환
            logger.info("Converting PDF files to text...")
            case_pairs = self.pdf_converter.get_case_pairs()
            
            # 실행할 그룹 결정
            if target_models:
                # 특정 모델들이 지정된 경우, 해당 모델들이 속한 그룹 찾기
                groups_to_run = {}
                for model in target_models:
                    for group_name, group_models in self.model_groups.items():
                        if model in group_models:
                            if group_name not in groups_to_run:
                                groups_to_run[group_name] = []
                            groups_to_run[group_name].append(model)
            elif target_groups:
                # 특정 그룹들이 지정된 경우
                groups_to_run = {group: self.model_groups[group] for group in target_groups if group in self.model_groups}
            else:
                # 모든 그룹 실행
                groups_to_run = self.model_groups
            
            total_groups = len(groups_to_run)
            logger.info(f"Running {total_groups} model groups with batch processing...")
            
            for group_idx, (group_name, models) in enumerate(groups_to_run.items(), 1):
                logger.info(f"\n{'='*60}")
                logger.info(f"Processing Group {group_idx}/{total_groups}: {group_name}")
                logger.info(f"Models: {models}")
                logger.info(f"{'='*60}")
                
                # 해당 그룹의 모델들로 추론 실행
                available_models = [model for model in models if model in self.available_models]
                if available_models:
                    self._process_model_group(available_models, case_pairs, group_name)
                    
                    # 그룹 처리 완료 후 메모리 및 캐시 정리
                    self._cleanup_after_group(group_name)
                else:
                    logger.warning(f"No available models found for group: {group_name}")
            
            logger.info(f"\n🎉 All {total_groups} groups processed successfully!")
            self._generate_execution_summary()
            
        except Exception as e:
            logger.error(f"Grouped pipeline failed: {e}")
            raise
    
    def _process_model_group(self, models: List[str], case_pairs: List, group_name: str) -> None:
        """단일 그룹의 모델들 처리 (TTFT/TPS 성능 측정 포함)"""
        group_start_time = time.time()
        
        for model_idx, model_name in enumerate(models, 1):
            logger.info(f"\n--- Processing Model {model_idx}/{len(models)}: {model_name} ---")
            
            try:
                # PDF 변환하여 investigation_reports 딕셔너리 생성
                investigation_reports = {}
                for case_name, report_file, decision_file in case_pairs:
                    investigation_report = self.pdf_converter.convert_pdf_to_text(report_file)
                    investigation_reports[case_name] = investigation_report
                
                # process_single_model 사용 (TTFT/TPS 성능 측정 포함)
                self.model_inference.process_single_model(model_name, investigation_reports)
                
                logger.info(f"Completed model: {model_name}")
                
                # 개별 모델 처리 후 강력한 메모리 정리
                logger.info(f"Cleaning up after model: {model_name}")
                
                # 파이썬 가비지 컬렉션
                import gc
                gc.collect()
                
                # GPU 메모리 완전 정리
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                        torch.cuda.ipc_collect()
                        logger.info("GPU memory cleared")
                except Exception as e:
                    logger.warning(f"GPU memory cleanup error: {e}")
                
                # 메모리 안정화를 위한 대기
                logger.info("Waiting 20 seconds for memory stabilization...")
                time.sleep(20)
                    
            except Exception as e:
                logger.error(f"Failed to process model {model_name}: {e}")
                continue
        
        group_end_time = time.time()
        group_duration = group_end_time - group_start_time
        logger.info(f"Group {group_name} completed in {group_duration:.2f} seconds")
    
    def _cleanup_after_group(self, group_name: str) -> None:
        """그룹 처리 완료 후 정리 작업"""
        logger.info(f"Cleaning up after group: {group_name}")
        
        # HuggingFace 캐시 정리
        import shutil
        hf_cache_dirs = [
            "/tmp/hf_cache", 
            "~/.cache/huggingface",
            "/root/.cache/huggingface"
        ]
        
        for cache_dir in hf_cache_dirs:
            cache_path = Path(cache_dir).expanduser()
            if cache_path.exists():
                try:
                    shutil.rmtree(cache_path)
                    logger.info(f"Cleaned cache directory: {cache_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean {cache_path}: {e}")
        
        # 파이썬 가비지 컬렉션
        import gc
        gc.collect()
        
        # GPU 메모리 정리
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                logger.info("GPU memory cleared")
        except:
            pass
        
        logger.info(f"Cleanup completed for group: {group_name}")
        
        # 추가 메모리 안정화 작업
        logger.info("Performing additional memory cleanup...")
        
        # 시스템 레벨 메모리 정리
        try:
            import subprocess
            subprocess.run(['sync'], check=False, timeout=10)
        except:
            pass
        
        # 최종 메모리 안정화 대기
        logger.info("Waiting 30 seconds for complete memory stabilization...")
        time.sleep(30)
        
        # 메모리 상태 확인
        try:
            import torch
            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated() / (1024**3)
                memory_reserved = torch.cuda.memory_reserved() / (1024**3)
                logger.info(f"GPU Memory - Allocated: {memory_allocated:.2f}GB, Reserved: {memory_reserved:.2f}GB")
        except:
            pass

def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(
        description="수사결과보고서 기반 불송치결정서 생성 파이프라인"
    )
    parser.add_argument(
        "--eval-data-path", 
        default="./eval_data",
        help="PDF 파일들이 있는 eval_data 폴더 경로"
    )
    parser.add_argument(
        "--models", 
        nargs="+",
        help="사용할 모델들 (기본값: 모든 모델)"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="사용 가능한 모델 목록 출력"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=3072,
        help="최대 생성 토큰 수 (기본값: 3072)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="생성 일관성 - 낮을수록 더 결정적이고 일관된 답변 (기본값: 0.1)"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.85,
        help="답변 다양성 제한 - 낮을수록 더 집중된 답변 (기본값: 0.85)"
    )
    parser.add_argument(
        "--grouped",
        action="store_true",
        help="디스크 효율적인 그룹별 배치 처리 모드 (2TB 제한 환경에 최적화)"
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=["gpt_oss", "exaone", "qwen3", "qwen2_5", "llama"],
        help="실행할 모델 그룹 선택"
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="GPU 메모리 사용률 (기본값: 0.9, 메모리 부족 시 0.75 권장)"
    )
    
    args = parser.parse_args()
    
    # 파이프라인 초기화
    pipeline = DecisionGenerationPipeline(
        args.eval_data_path, 
        args.max_tokens, 
        args.temperature, 
        args.top_p,
        args.gpu_memory_utilization
    )
    
    # 모델 목록 출력
    if args.list_models:
        print("Available models:")
        for model in pipeline.available_models:
            print(f"  - {model}")
        return
    
    # 파이프라인 실행
    if args.grouped:
        # 그룹별 배치 처리 모드
        logger.info("Running in grouped batch processing mode (disk-efficient)")
        if args.groups:
            logger.info(f"Running selected groups: {args.groups}")
            pipeline.run_grouped_pipeline(target_groups=args.groups)
        elif args.models:
            logger.info(f"Running with selected models in grouped mode: {args.models}")
            selected_models = [model for model in args.models if model in pipeline.available_models]
            if not selected_models:
                logger.error("No valid models selected")
                return
            pipeline.run_grouped_pipeline(target_models=selected_models)
        else:
            logger.info("Running all model groups with batch processing")
            pipeline.run_grouped_pipeline()
    else:
        # 기존 모드
        pipeline.run_full_pipeline(args.models)

if __name__ == "__main__":
    main()
