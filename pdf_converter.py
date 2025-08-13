#!/usr/bin/env python3
"""
PDF to Text Converter for Legal Documents
Converts PDF files to text format for LLM processing
"""
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import pdfplumber
import PyPDF2

# 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)

class PDFConverter:
    def __init__(self, eval_data_path: str = "eval_data", converted_texts_path: str = "converted_texts"):
        self.eval_data_path = Path(eval_data_path)
        self.converted_texts_path = Path(converted_texts_path)
        
        # 디렉토리 생성
        self.converted_texts_path.mkdir(exist_ok=True)
        
    def convert_pdf_to_text(self, pdf_file_path: Path) -> str:
        """PDF 파일을 텍스트로 변환"""
        try:
            # pdfplumber로 먼저 시도 (더 정확한 텍스트 추출)
            with pdfplumber.open(pdf_file_path) as pdf:
                full_text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        full_text += page_text + "\n"
                
                if full_text.strip():
                    logger.info(f"Successfully converted {pdf_file_path.name} using pdfplumber")
                    return full_text.strip()
                
        except Exception as e:
            logger.warning(f"pdfplumber failed for {pdf_file_path.name}: {str(e)}")
            
        # pdfplumber 실패 시 PyPDF2로 시도
        try:
            with open(pdf_file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                full_text = ""
                
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        full_text += page_text + "\n"
                
                if full_text.strip():
                    logger.info(f"Successfully converted {pdf_file_path.name} using PyPDF2")
                    return full_text.strip()
                    
        except Exception as e:
            logger.error(f"PyPDF2 also failed for {pdf_file_path.name}: {str(e)}")
            
        # 두 방법 모두 실패 시 에러 메시지 반환
        error_msg = f"[PDF 변환 실패: {pdf_file_path.name}]"
        logger.error(f"All conversion methods failed for {pdf_file_path.name}")
        return error_msg
    
    def get_case_pairs(self) -> List[Tuple[str, Path, Path]]:
        """수사결과보고서와 불송치결정서 PDF 쌍을 반환"""
        pairs = []
        
        if not self.eval_data_path.exists():
            logger.error(f"eval_data path does not exist: {self.eval_data_path}")
            return pairs
        
        # PDF 파일들을 찾기
        all_files = list(self.eval_data_path.glob("*.pdf"))
        logger.info(f"Found {len(all_files)} PDF files")
        
        # Case별로 Input과 Label 파일 매칭
        cases = {}
        for file_path in all_files:
            name = file_path.name
            if "_Input.pdf" in name:
                case_name = name.replace("_Input.pdf", "")
                if case_name not in cases:
                    cases[case_name] = {}
                cases[case_name]['input'] = file_path
            elif "_Label.pdf" in name:
                case_name = name.replace("_Label.pdf", "")
                if case_name not in cases:
                    cases[case_name] = {}
                cases[case_name]['label'] = file_path
        
        # 완성된 케이스 쌍만 추가
        for case_name, files in cases.items():
            if 'input' in files and 'label' in files:
                pairs.append((case_name, files['input'], files['label']))
                logger.info(f"Added case {case_name}: {files['input'].name} -> {files['label'].name}")
            else:
                logger.warning(f"Incomplete case {case_name}: missing input or label")
        
        logger.info(f"Found {len(pairs)} complete case pairs")
        return pairs
    
    def convert_all_pdfs(self) -> Dict[str, Dict[str, str]]:
        """모든 PDF 파일을 변환하여 딕셔너리로 반환"""
        logger.info("Converting all PDF files...")
        converted_reports = {}
        
        pairs = self.get_case_pairs()
        
        for case_name, report_path, decision_path in pairs:
            logger.info(f"Processing case: {case_name}")
            
            # 수사결과보고서 변환
            report_text = self.convert_pdf_to_text(report_path)
            
            # 불송치결정서 변환
            decision_text = self.convert_pdf_to_text(decision_path)
            
            converted_reports[case_name] = {
                'report': report_text,
                'decision': decision_text,
                'report_path': report_path,
                'decision_path': decision_path
            }
        
        return converted_reports

    def save_converted_texts_to_files(self) -> None:
        """변환된 텍스트를 개별 파일로 저장"""
        logger.info("Converting and saving all PDF files to separate text files...")
        
        # 하위 디렉토리 생성
        reports_dir = self.converted_texts_path / "reports"
        decisions_dir = self.converted_texts_path / "decisions"
        reports_dir.mkdir(exist_ok=True)
        decisions_dir.mkdir(exist_ok=True)
        
        pairs = self.get_case_pairs()
        
        for case_name, report_path, decision_path in pairs:
            logger.info(f"Processing case: {case_name}")
            
            # 수사결과보고서 변환 및 저장
            try:
                report_text = self.convert_pdf_to_text(report_path)
                report_file = reports_dir / f"{case_name}_Input.txt"
                with open(report_file, 'w', encoding='utf-8') as f:
                    f.write(report_text)
                logger.info(f"Saved report: {report_file.name}")
            except Exception as e:
                logger.error(f"Failed to save report for {case_name}: {str(e)}")
            
            # 불송치결정서 변환 및 저장
            try:
                decision_text = self.convert_pdf_to_text(decision_path)
                decision_file = decisions_dir / f"{case_name}_Label.txt"
                with open(decision_file, 'w', encoding='utf-8') as f:
                    f.write(decision_text)
                logger.info(f"Saved decision: {decision_file.name}")
            except Exception as e:
                logger.error(f"Failed to save decision for {case_name}: {str(e)}")
        
        self._print_conversion_summary(reports_dir, decisions_dir)
    
    def _print_conversion_summary(self, reports_dir: Path, decisions_dir: Path) -> None:
        """변환 결과 요약 출력"""
        logger.info("All files saved to:")
        logger.info(f"  - Reports: {reports_dir}")
        logger.info(f"  - Decisions: {decisions_dir}")
        
        # 파일 목록 및 크기 출력
        report_files = list(reports_dir.glob("*_Input.txt"))
        decision_files = list(decisions_dir.glob("*_Label.txt"))
        
        print("\n변환 완료 파일 목록:")
        logger.info("")
        logger.info(f"수사결과보고서 ({len(report_files)}개):")
        for file in sorted(report_files):
            size = file.stat().st_size
            logger.info(f"  • {file.name} ({size} bytes)")
        
        logger.info("")
        logger.info(f"불송치결정서 정답 ({len(decision_files)}개):")
        for file in sorted(decision_files):
            size = file.stat().st_size
            logger.info(f"  • {file.name} ({size} bytes)")
        
        logger.info("")
        logger.info(f"총 {len(report_files) + len(decision_files)}개 텍스트 파일 생성 완료!")

def main():
    parser = argparse.ArgumentParser(description='PDF to Text Converter for Legal Documents')
    parser.add_argument('--test-only', action='store_true', 
                       help='Test conversion only (print to console)')
    parser.add_argument('--save-files', action='store_true',
                       help='Convert and save to files')
    
    args = parser.parse_args()
    
    converter = PDFConverter()
    
    if args.test_only:
        # 테스트 모드: 콘솔에 출력
        print("PDF 변환 테스트 모드...")
        converted = converter.convert_all_pdfs()
        
        for case_name, data in converted.items():
            print(f"\n=== {case_name} ===")
            print(f"Report length: {len(data['report'])} characters")
            print(f"Decision length: {len(data['decision'])} characters")
            print(f"Report preview: {data['report'][:200]}...")
            print(f"Decision preview: {data['decision'][:200]}...")
    
    elif args.save_files:
        # 파일 저장 모드
        print("PDF 파일들을 텍스트로 변환하고 저장합니다...")
        converter.save_converted_texts_to_files()
    
    else:
        # 기본: 파일 저장
        print("PDF 파일들을 텍스트로 변환하고 저장합니다...")
        print("옵션: --test-only (테스트만), --save-files (파일 저장)")
        converter.save_converted_texts_to_files()

if __name__ == "__main__":
    main()

