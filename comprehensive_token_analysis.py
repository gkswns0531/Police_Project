#!/usr/bin/env python3
"""
Label 문서 + 실제 생성 결과를 종합한 토큰 분석
"""
import tiktoken
from pathlib import Path
import statistics
import json

def count_tokens(text: str, model: str = "gpt-4") -> int:
    """텍스트의 토큰 수 계산"""
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

def analyze_comprehensive_tokens():
    """Label + 실제 생성 결과 종합 분석"""
    
    print("🔍 종합 토큰 수 분석 (Label + 실제 생성)")
    print("=" * 70)
    
    # 1. Label 문서 분석
    decisions_dir = Path("converted_texts/decisions")
    label_files = list(decisions_dir.glob("*_Label.txt"))
    
    label_tokens = []
    
    print("📋 Label 문서 (목표 길이)")
    print("-" * 40)
    
    for file_path in sorted(label_files):
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        
        token_count = count_tokens(content)
        label_tokens.append(token_count)
        
        print(f"{file_path.stem}: {token_count:,} 토큰")
    
    # 2. 실제 생성 결과 확인 (방금 전 GPT-5 nano 결과)
    actual_generation = 5982  # 방금 전 실제 출력 토큰 수
    
    print(f"\n🤖 실제 생성 결과")
    print("-" * 40)
    print(f"GPT-5 nano 실제 출력: {actual_generation:,} 토큰")
    
    # 3. 통계 분석
    min_label = min(label_tokens)
    max_label = max(label_tokens)
    avg_label = statistics.mean(label_tokens)
    
    print(f"\n📊 통계 분석")
    print("=" * 70)
    print(f"Label 최소: {min_label:,} 토큰")
    print(f"Label 최대: {max_label:,} 토큰") 
    print(f"Label 평균: {avg_label:.0f} 토큰")
    print(f"실제 생성: {actual_generation:,} 토큰")
    print(f"생성/Label 비율: {actual_generation/max_label:.1f}배")
    
    # 4. 권장 설정 계산
    print(f"\n💡 Max Tokens 권장 설정")
    print("=" * 70)
    
    scenarios = {
        "Label 기준 (최대 + 여유)": max_label + 500,
        "Label 기준 (평균 * 2)": int(avg_label * 2),
        "실제 생성 기준": actual_generation + 1000,
        "실제 생성 기준 (1.5배)": int(actual_generation * 1.5),
        "안전한 설정 (8K)": 8000,
        "매우 안전한 설정 (12K)": 12000,
    }
    
    current_setting = 3072
    
    for desc, tokens in scenarios.items():
        if tokens >= actual_generation:
            status = "✅"
        elif tokens >= max_label:
            status = "⚠️"
        else:
            status = "❌"
        
        print(f"{status} {desc}: {tokens:,} 토큰")
    
    print(f"\n현재 설정: {current_setting:,} 토큰 {'❌' if current_setting < actual_generation else '✅'}")
    
    # 5. 최종 권장안
    print(f"\n🎯 최종 권장안")
    print("=" * 70)
    
    # 실제 생성 결과를 고려한 권장값
    if actual_generation > 8000:
        recommendation = 12000
        reason = "실제 생성이 8K 초과하므로 12K 권장"
    elif actual_generation > 4000:
        recommendation = 8000  
        reason = "실제 생성이 4K 초과하므로 8K 권장"
    else:
        recommendation = int(actual_generation * 1.2)
        reason = f"실제 생성({actual_generation}) * 1.2 여유분"
    
    print(f"권장값: {recommendation:,} 토큰")
    print(f"근거: {reason}")
    print(f"현재 대비: {recommendation - current_setting:+,} 토큰")
    
    # 6. 모델별 고려사항
    print(f"\n🔧 구현 고려사항")
    print("=" * 70)
    print("1. 평가용 (GPT-5 nano): 실제 6K 토큰 생성")
    print("2. 생성용 (오픈소스): Label 길이(1-2K) 기준으로 충분할 수 있음")
    print("3. 용도별 분리 권장:")
    print(f"   - 오픈소스 생성: {max_label + 1000:,} 토큰")  
    print(f"   - LLM Judge 평가: {recommendation:,} 토큰")
    
    return {
        'label_stats': {
            'min': min_label,
            'max': max_label, 
            'avg': avg_label,
            'data': label_tokens
        },
        'actual_generation': actual_generation,
        'current_setting': current_setting,
        'recommendations': scenarios,
        'final_recommendation': recommendation
    }

def main():
    """메인 실행"""
    try:
        result = analyze_comprehensive_tokens()
        
        # 결과 저장
        with open("comprehensive_token_analysis.json", 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"\n📁 종합 분석 결과가 'comprehensive_token_analysis.json'에 저장되었습니다.")
        
    except Exception as e:
        print(f"❌ 분석 중 오류: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
