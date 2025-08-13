#!/usr/bin/env python3

"""
20개 테스트 모델 자동 다운로드 스크립트
체계적이고 안전한 배치 다운로드
"""

import os
import sys
import time
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import subprocess

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('model_download.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def check_hf_token():
    """HuggingFace 토큰 확인"""
    token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
    if not token:
        logger.warning("HuggingFace 토큰이 설정되지 않았습니다.")
        logger.info("Llama 모델 다운로드를 위해 토큰을 설정하세요:")
        logger.info("./setup_hf_token.sh 실행 또는")
        logger.info("export HUGGINGFACE_TOKEN='your_token_here'")
        return False
    return True

def get_model_groups() -> Dict[str, List[Tuple[str, str, float]]]:
    """모델 그룹별 정보 반환 (이름, 경로, 예상크기GB)"""
    return {

        "gpt_oss": [
            ("gpt_oss_20b", "openai/gpt-oss-20b", 50.0),
            ("gpt_oss_120b", "openai/gpt-oss-120b", 300.0),
        ],
        "exaone": [
            ("exaone_3_5_7_8b_instruct", "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct", 19.5),
            ("lg_exaone_4_32b", "LGAI-EXAONE/EXAONE-4.0-32B", 80.0),
            ("exaone_deep_32b", "LGAI-EXAONE/EXAONE-Deep-32B", 80.0),
            ("exaone_3_5_32b_instruct", "LGAI-EXAONE/EXAONE-3.5-32B-Instruct", 80.0),
        ],
        "qwen2_5": [
            ("qwen2_5_14b", "Qwen/Qwen2.5-14B", 35.0),
            ("qwen2_5_14b_instruct", "Qwen/Qwen2.5-14B-Instruct", 35.0),
            ("qwen2_5_32b", "Qwen/Qwen2.5-32B", 80.0),
            ("qwen2_5_32b_instruct", "Qwen/Qwen2.5-32B-Instruct", 80.0),
        ],
        "qwen3": [
            ("qwen3_14b", "Qwen/Qwen3-14B", 35.0),
            ("qwen3_32b", "Qwen/Qwen3-32B", 80.0),
            ("qwen3_30b_instruct", "Qwen/Qwen3-30B-A3B-Instruct-2507", 75.0),
            ("qwen3_30b_thinking", "Qwen/Qwen3-30B-A3B-Thinking-2507", 75.0),
        ],
        "llama": [
            ("llama_3_2_3b_instruct", "meta-llama/Llama-3.2-3B-Instruct", 7.5),
            ("llama_3_1_8b_instruct", "meta-llama/Llama-3.1-8B-Instruct", 20.0),
            ("llama_4_scout_17b", "meta-llama/Llama-4-Scout-17B-16E-Instruct", 42.5),
            ("llama_3_3_70b_instruct", "meta-llama/Llama-3.3-70B-Instruct", 175.0),
        ]
    }

def parse_args():
    """명령행 인수 파싱"""
    parser = argparse.ArgumentParser(
        description="모델 그룹별 자동 다운로드 스크립트",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예제:
  python download_all_models.py --group llama    # llama 모델만 다운로드
  python download_all_models.py --group qwen3    # qwen3 모델만 다운로드  
  python download_all_models.py --group all      # 모든 모델 다운로드 (기본값)
  python download_all_models.py                  # 모든 모델 다운로드

사용 가능한 그룹:
  gpt_oss, exaone, qwen2_5, qwen3, llama
        """
    )
    
    parser.add_argument(
        '--group', '-g',
        type=str,
        default='all',
        help='다운로드할 모델 그룹 선택 (기본값: all)'
    )
    
    return parser.parse_args()

def check_disk_space():
    """디스크 공간 확인"""
    try:
        result = subprocess.run(['df', '-h', '.'], capture_output=True, text=True)
        logger.info("현재 디스크 사용량:")
        logger.info(result.stdout)
        
        # 사용 가능한 공간 추출 (단순화)
        lines = result.stdout.strip().split('\n')
        if len(lines) > 1:
            fields = lines[1].split()
            available = fields[3]  # Available column
            logger.info(f"사용 가능한 공간: {available}")
            
    except Exception as e:
        logger.warning(f"디스크 공간 확인 실패: {e}")

def download_model(model_name: str, model_path: str, expected_size: float) -> bool:
    """단일 모델 다운로드"""
    logger.info(f"\n{'='*60}")
    logger.info(f"다운로드 시작: {model_name}")
    logger.info(f"모델 경로: {model_path}")
    logger.info(f"예상 크기: {expected_size:.1f} GB")
    logger.info(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # huggingface-cli를 사용한 다운로드
        cmd = [
            "huggingface-cli", "download", 
            model_path,
            "--local-dir", f"./models/{model_name}",
            "--local-dir-use-symlinks", "False"
        ]
        
        # Llama 모델의 경우 토큰 필요
        if "meta-llama" in model_path:
            token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
            if token:
                cmd.extend(["--token", token])
            else:
                logger.error(f"Llama 모델 {model_name} 다운로드에 토큰이 필요합니다.")
                return False
        
        logger.info(f"실행 명령: {' '.join(cmd)}")
        
        # 실제 다운로드 실행
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)  # 1시간 타임아웃
        
        if result.returncode == 0:
            duration = time.time() - start_time
            logger.info(f"{model_name} 다운로드 완료! ({duration:.1f}초)")
            
            # 다운로드된 크기 확인
            model_dir = Path(f"./models/{model_name}")
            if model_dir.exists():
                try:
                    result_size = subprocess.run(['du', '-sh', str(model_dir)], capture_output=True, text=True)
                    if result_size.returncode == 0:
                        actual_size = result_size.stdout.split()[0]
                        logger.info(f"실제 크기: {actual_size}")
                except:
                    pass
            
            return True
        else:
            logger.error(f"{model_name} 다운로드 실패:")
            logger.error(f"Return code: {result.returncode}")
            logger.error(f"Error: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        logger.error(f"{model_name} 다운로드 타임아웃 (1시간 초과)")
        return False
    except Exception as e:
        logger.error(f"{model_name} 다운로드 중 오류: {e}")
        return False

def download_group(group_name: str, models: List[Tuple[str, str, float]], 
                  start_from: int = 0) -> Dict[str, bool]:
    """그룹별 모델 다운로드"""
    logger.info(f"\n{group_name.upper()} 그룹 다운로드 시작")
    logger.info(f"모델 수: {len(models)}")
    
    group_size = sum(model[2] for model in models)
    logger.info(f"그룹 총 크기: {group_size:.1f} GB")
    
    results = {}
    
    for i, (model_name, model_path, expected_size) in enumerate(models[start_from:], start_from):
        logger.info(f"\n진행률: {i+1}/{len(models)} - {group_name} 그룹")
        
        success = download_model(model_name, model_path, expected_size)
        results[model_name] = success
        
        if success:
            logger.info(f"{model_name} 완료")
        else:
            logger.error(f"{model_name} 실패")
            
            # 실패 시 사용자에게 계속할지 묻기
            try:
                response = input(f"\n{model_name} 다운로드 실패. 계속하시겠습니까? [y/N]: ").strip().lower()
                if response not in ['y', 'yes']:
                    logger.info("사용자에 의해 다운로드 중단됨")
                    break
            except KeyboardInterrupt:
                logger.info("사용자에 의해 다운로드 중단됨")
                break
        
        # 모델 간 잠시 휴식 (시스템 안정성)
        if i < len(models) - 1:
            logger.info("⏳ 5초 대기 중...")
            time.sleep(5)
    
    return results

def print_summary(all_results: Dict[str, Dict[str, bool]]):
    """다운로드 결과 요약"""
    logger.info(f"\n{'='*60}")
    logger.info("다운로드 결과 요약")
    logger.info(f"{'='*60}")
    
    total_models = 0
    successful_models = 0
    
    for group_name, group_results in all_results.items():
        success_count = sum(1 for success in group_results.values() if success)
        total_count = len(group_results)
        
        logger.info(f"\n{group_name.upper()} 그룹: {success_count}/{total_count}")
        
        for model_name, success in group_results.items():
            status = "성공" if success else "실패"
            logger.info(f"  {status} {model_name}")
        
        total_models += total_count
        successful_models += success_count
    
    logger.info(f"\n전체 결과: {successful_models}/{total_models} 모델 다운로드 완료")
    
    if successful_models == total_models:
        logger.info("모든 모델 다운로드 성공!")
        logger.info("이제 다음 명령으로 파이프라인을 실행할 수 있습니다:")
        logger.info("./run_pipeline.sh --grouped")
    else:
        failed_models = total_models - successful_models
        logger.warning(f"{failed_models}개 모델 다운로드 실패")
        logger.info("실패한 모델들을 개별적으로 재시도하거나 성공한 모델들로만 실행 가능합니다.")

def main():
    """메인 실행 함수"""
    # 명령행 인수 파싱
    args = parse_args()
    
    logger.info("모델 자동 다운로드 시작")
    logger.info("=" * 60)
    
    # 사전 체크
    logger.info("사전 체크 중...")
    
    # HF 토큰 확인
    if not check_hf_token():
        logger.warning("일부 Llama 모델 다운로드가 제한될 수 있습니다.")
    
    # 디스크 공간 확인
    check_disk_space()
    
    # 모델 디렉토리 생성
    models_dir = Path("./models")
    models_dir.mkdir(exist_ok=True)
    logger.info(f"모델 저장 경로: {models_dir.absolute()}")
    
    # 모델 그룹 가져오기 및 필터링
    all_model_groups = get_model_groups()
    
    # 그룹 검증 및 필터링
    if args.group != 'all':
        if args.group not in all_model_groups:
            logger.error(f"알 수 없는 그룹: {args.group}")
            logger.info(f"사용 가능한 그룹: {', '.join(all_model_groups.keys())}")
            return
        
        # 선택된 그룹만 포함
        model_groups = {args.group: all_model_groups[args.group]}
        logger.info(f"선택된 그룹: {args.group}")
    else:
        model_groups = all_model_groups
        logger.info("모든 그룹 다운로드")
    
    # 사용자 확인
    print("\n" + "="*60)
    print("🚀 다운로드 예정 모델:")
    
    total_size = 0
    total_count = 0
    for group_name, models in model_groups.items():
        group_size = sum(model[2] for model in models)
        total_size += group_size
        total_count += len(models)
        print(f"  {group_name.upper()}: {len(models)}개 모델, {group_size:.1f} GB")
    
    print(f"\n총 {total_count}개 모델, 약 {total_size:.1f} GB")
    print("="*60)
    
    response = input("\n다운로드를 시작하시겠습니까? [y/N]: ").strip().lower()
    if response not in ['y', 'yes']:
        logger.info("사용자에 의해 다운로드 취소됨")
        return
    
    # 그룹별 다운로드 실행
    all_results = {}
    
    # 크기 순으로 정렬 (작은 것부터)
    sorted_groups = sorted(model_groups.items(), key=lambda x: sum(m[2] for m in x[1]))
    
    for group_name, models in sorted_groups:
        group_results = download_group(group_name, models)
        all_results[group_name] = group_results
        
        # 그룹 완료 후 디스크 공간 확인
        check_disk_space()
    
    # 최종 요약
    print_summary(all_results)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n사용자에 의해 다운로드 중단됨")
    except Exception as e:
        logger.error(f"예상치 못한 오류: {e}")
        import traceback
        traceback.print_exc()
