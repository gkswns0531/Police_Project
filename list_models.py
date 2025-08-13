#!/usr/bin/env python3
"""
사용 가능한 모델 목록 출력 스크립트
"""

from model_inference import OpenSourceModelInference

def main():
    """모델 목록과 그룹 정보 출력"""
    inference = OpenSourceModelInference()
    
    print("=== 사용 가능한 모델들 ===")
    print()
    
    # 모델 그룹별 정리 (main_pipeline.py와 동일)
    groups = {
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
    
    total_models = 0
    for group_name, model_list in groups.items():
        print(f" {group_name.upper()} 그룹:")
        for model in model_list:
            if model in inference.models:
                model_config = inference.models[model] 
                print(f"   {model}")
                print(f"      Path: {model_config.model_path}")
                total_models += 1
            else:
                print(f"   {model} (설정 없음)")
        print()
    
    print(f"총 {total_models}개 모델 사용 가능")
    print()
    
    # 사용 예시
    print("=== 사용 예시 ===")
    print()
    print("1. 단일 모델 실행:")
    print("   ./run_single_model.sh qwen2_5_14b_instruct")
    print()
    print("2. 그룹별 실행:")
    print("   ./run_pipeline.sh --grouped --groups exaone")
    print()
    print("3. 여러 그룹 실행:")
    print("   ./run_pipeline.sh --grouped --groups exaone qwen2_5")
    print()
    print("4. 메모리 최적화 모드:")
    print("   ./run_single_model.sh qwen2_5_32b")
    print("   # 내부적으로 --gpu-memory-utilization 0.9 사용")
    print()

if __name__ == "__main__":
    main()
