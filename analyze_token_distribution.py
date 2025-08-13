#!/usr/bin/env python3
"""
Label 문서들의 토큰 수 분포 분석 스크립트
"""
import tiktoken
from pathlib import Path
import statistics
import json

def count_tokens(text: str, model: str = "gpt-4") -> int:
    """텍스트의 토큰 수 계산"""
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

def analyze_label_documents():
    """Label 문서들의 토큰 수 분포 분석"""
    
    decisions_dir = Path("converted_texts/decisions")
    
    if not decisions_dir.exists():
        print(f"❌ 디렉토리를 찾을 수 없습니다: {decisions_dir}")
        return
    
    label_files = list(decisions_dir.glob("*_Label.txt"))
    
    if not label_files:
        print(f"❌ Label 파일을 찾을 수 없습니다: {decisions_dir}")
        return
    
    print("🔍 Label 문서 토큰 수 분석")
    print("=" * 60)
    
    token_data = []
    char_data = []
    
    for file_path in sorted(label_files):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            char_count = len(content)
            token_count = count_tokens(content)
            
            token_data.append(token_count)
            char_data.append(char_count)
            
            print(f"📄 {file_path.name}")
            print(f"   문자 수: {char_count:,}")
            print(f"   토큰 수: {token_count:,}")
            print(f"   문자/토큰 비율: {char_count/token_count:.2f}")
            print()
            
        except Exception as e:
            print(f"❌ 파일 읽기 실패 ({file_path.name}): {e}")
    
    if not token_data:
        print("❌ 분석할 데이터가 없습니다.")
        return
    
    # 통계 계산
    min_tokens = min(token_data)
    max_tokens = max(token_data)
    avg_tokens = statistics.mean(token_data)
    median_tokens = statistics.median(token_data)
    
    print("📊 토큰 수 통계")
    print("=" * 60)
    print(f"최소 토큰: {min_tokens:,}")
    print(f"최대 토큰: {max_tokens:,}")
    print(f"평균 토큰: {avg_tokens:.0f}")
    print(f"중간값: {median_tokens:.0f}")
    
    # 현재 설정 확인
    current_max_tokens = 3072
    print(f"\n현재 설정: {current_max_tokens:,} 토큰")
    
    if max_tokens > current_max_tokens:
        print(f"⚠️  최대 토큰({max_tokens:,})이 현재 설정({current_max_tokens:,})보다 큽니다!")
        coverage_rate = sum(1 for t in token_data if t <= current_max_tokens) / len(token_data)
        print(f"   현재 설정으로 커버되는 문서: {coverage_rate:.1%}")
    else:
        print("✅ 현재 설정으로 모든 문서를 커버할 수 있습니다.")
    
    # 권장 설정
    print(f"\n💡 권장 max_tokens 설정")
    print("=" * 60)
    
    # 여러 권장값 계산
    recommendations = {
        "안전한 설정 (최대값 + 여유분)": max_tokens + 500,
        "넉넉한 설정 (최대값 * 1.5)": int(max_tokens * 1.5),
        "보수적 설정 (평균 + 2*표준편차)": int(avg_tokens + 2 * statistics.stdev(token_data)) if len(token_data) > 1 else int(avg_tokens * 1.5),
    }
    
    for desc, value in recommendations.items():
        print(f"{desc}: {value:,} 토큰")
    
    # 최종 권장값
    final_recommendation = recommendations["안전한 설정 (최대값 + 여유분)"]
    print(f"\n🎯 최종 권장값: {final_recommendation:,} 토큰")
    
    # 비교 분석
    print(f"\n🔄 변경 필요성")
    print("=" * 60)
    if final_recommendation != current_max_tokens:
        print(f"현재: {current_max_tokens:,} → 권장: {final_recommendation:,}")
        print(f"변화: {final_recommendation - current_max_tokens:+,} 토큰")
        if final_recommendation > current_max_tokens:
            print("📈 토큰 수 증가 필요")
        else:
            print("📉 토큰 수 감소 가능")
    else:
        print("✅ 현재 설정이 적절합니다.")
    
    return {
        'token_data': token_data,
        'statistics': {
            'min': min_tokens,
            'max': max_tokens,
            'mean': avg_tokens,
            'median': median_tokens
        },
        'current_setting': current_max_tokens,
        'recommendation': final_recommendation
    }

def main():
    """메인 실행 함수"""
    try:
        result = analyze_label_documents()
        
        # JSON 결과 저장
        if result:
            with open("token_analysis_result.json", 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"\n📁 분석 결과가 'token_analysis_result.json'에 저장되었습니다.")
            
    except Exception as e:
        print(f"❌ 분석 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
