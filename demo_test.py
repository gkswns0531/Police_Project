#!/usr/bin/env python3
"""
간단한 데모 테스트 스크립트

실제 모델을 로드하지 않고 프롬프트 생성과 chat template만 테스트합니다.
"""

from model_inference import OpenSourceModelInference
from pathlib import Path

def test_prompt_generation():
    """프롬프트 생성 테스트"""
    print("=== 프롬프트 생성 테스트 ===\n")
    
    # 모델 추론 객체 생성 (기본값 3072 토큰 사용)
    inference = OpenSourceModelInference()
    
    # 샘플 수사결과보고서 로드
    txt_file = Path("./converted_texts/1-1_증거불충분,각하_수사결과보고서_비식별화.txt")
    
    if not txt_file.exists():
        print("샘플 텍스트 파일을 찾을 수 없습니다.")
        return
    
    with open(txt_file, 'r', encoding='utf-8') as f:
        investigation_report = f.read()
    
    print(f"수사결과보고서 로드 완료 ({len(investigation_report)} 문자)")
    
    # 기본 프롬프트 생성
    base_prompt = inference.create_prompt(investigation_report)
    print(f"기본 프롬프트 생성 완료 ({len(base_prompt)} 문자)")
    
    # 각 모델별 chat template 테스트
    print("\n=== 모델별 Chat Template 테스트 ===\n")
    
    test_models = [
        "qwen2_5_32b_instruct",
        "qwen3_30b_thinking", 
        "qwen3_14b",
        "lg_exaone_4_32b",
        "exaone_deep_32b",
        "exaone_3_5_32b_instruct",

        "gpt_oss_20b",
        "llama_3_3_70b_instruct",
        "llama_3_2_3b_instruct"
    ]
    
    for model_name in test_models:
        if model_name in inference.models:
            model_config = inference.models[model_name]
            template_info = inference.apply_chat_template(model_config, base_prompt)
            
            if "messages" in template_info:
                formatted_prompt = inference._format_messages_for_vllm(
                    template_info["messages"], 
                    model_config.name
                )
                
                print(f"{model_name}:")
                print(f"  - Template 길이: {len(formatted_prompt)} 문자")
                print(f"  - Stop tokens: {inference._get_stop_tokens(model_config.name)}")
                print(f"  - 첫 150자 미리보기:")
                preview = formatted_prompt[:150].replace('\n', '\\n')
                print(f"    {preview}...\n")
    
    return True

if __name__ == "__main__":
    print("🧪 간단한 데모 테스트 시작\n")
    
    try:
        success = test_prompt_generation()
        
        if success:
            print("모든 테스트가 성공적으로 완료되었습니다!")
            print("\n다음 단계:")
            print("1. 실제 모델 다운로드 및 설정")  
            print("2. VLLM 환경 설정")
            print("3. ./run_pipeline.sh 실행")
        else:
            print("테스트 중 문제가 발생했습니다.")
            
    except Exception as e:
        print(f"테스트 실행 중 오류: {e}")
        import traceback
        traceback.print_exc()
