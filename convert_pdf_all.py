#!/usr/bin/env python3

"""
PDF 파일 일괄 변환 스크립트
수사결과보고서 + 불송치결정서를 모두 텍스트로 변환
"""

import sys
from pathlib import Path
from pdf_converter import PDFConverter
import logging

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """메인 실행 함수"""
    print("PDF 파일 일괄 변환 도구")
    print("=" * 50)
    print("수사결과보고서 + 불송치결정서 → 텍스트 파일")
    print("=" * 50)
    
    try:
        # PDF 변환기 초기화
        converter = PDFConverter()
        
        # 케이스 쌍 확인
        case_pairs = converter.get_case_pairs()
        if not case_pairs:
            print("변환할 PDF 파일을 찾을 수 없습니다.")
            print("eval_data/ 폴더에 PDF 파일이 있는지 확인해주세요.")
            return
        
        print(f"발견된 케이스: {len(case_pairs)}개")
        for case_name, report_file, decision_file in case_pairs:
            print(f"  • {case_name}")
            print(f"    - 보고서: {report_file.name}")
            print(f"    - 결정서: {decision_file.name}")
        
        print("\n변환 시작...")
        
        # 모든 파일 변환 및 저장
        converter.save_converted_texts_to_files()
        
        print("\n변환 완료!")
        print("\n생성된 파일 위치:")
        print("  • 수사결과보고서: converted_texts/reports/")
        print("  • 불송치결정서: converted_texts/decisions/")
        
        # 다음 단계 안내
        print("\n다음 단계:")
        print("1. 변환된 텍스트 파일 확인:")
        print("   ls -la converted_texts/reports/")
        print("   ls -la converted_texts/decisions/")
        print("\n2. 모델 추론 실행:")
        print("   ./run_pipeline.sh --grouped")
        print("   또는")
        print("   python main_pipeline.py --grouped")
        
    except Exception as e:
        logger.error(f"변환 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main() or 0)
