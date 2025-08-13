#!/usr/bin/env python3
"""
논문용 결과 테이블 및 시각화 생성 스크립트
모델별 10가지 평가 기준 점수 + TTFT + TPS + 종합 분석
"""

import json
import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from datetime import datetime

def load_model_evaluations():
    """모든 모델의 evaluation 결과 로드"""
    results_dir = Path("evaluation_results")
    performance_dir = Path("performance_results")
    
    # 모델 이름 추출
    model_names = set()
    for file in results_dir.glob("*_evaluation.json"):
        if not file.name.startswith("Case") and not file.name.startswith("batch_"):
            # 파일명에서 모델명 추출: {model_name}_Case{N}_Generated_evaluation.json
            parts = file.stem.split("_Case")
            if len(parts) > 1:
                model_names.add(parts[0])
    
    print(f"발견된 모델: {len(model_names)}개")
    
    # 10개 평가 기준
    criteria = [
        "accurate", "clarity", "coherence", "completeness", "consistency",
        "neutrality", "persuasiveness", "validity", "fluency", "correctness"
    ]
    
    # 결과 저장할 리스트
    table_data = []
    
    # 각 모델별 처리
    for model_name in sorted(model_names):
        print(f"처리 중: {model_name}")
        
        # 4개 케이스의 평가 결과 수집
        model_scores = {criterion: [] for criterion in criteria}
        
        for case_num in range(1, 5):
            eval_file = results_dir / f"{model_name}_Case{case_num}_Generated_evaluation.json"
            
            if eval_file.exists():
                with open(eval_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 각 기준별 점수 수집
                for eval_item in data.get("evaluations", []):
                    criterion = eval_item.get("criterion")
                    score = eval_item.get("score", 0)
                    if criterion in model_scores:
                        model_scores[criterion].append(score)
        
        # 평균 점수 계산 (소수 둘째자리)
        avg_scores = {}
        for criterion in criteria:
            if model_scores[criterion]:
                avg_scores[criterion] = round(np.mean(model_scores[criterion]), 2)
            else:
                avg_scores[criterion] = 0.0
        
        # Performance 데이터 로드
        perf_file = performance_dir / f"{model_name}_performance.json"
        ttft, tps = 0.0, 0.0
        
        if perf_file.exists():
            with open(perf_file, 'r', encoding='utf-8') as f:
                perf_data = json.load(f)
            
            # 평균 TTFT, TPS 계산
            ttft_values = [item.get("ttft_ms", 0) for item in perf_data.get("individual_metrics", [])]
            tps_values = [item.get("tps", 0) for item in perf_data.get("individual_metrics", [])]
            
            if ttft_values:
                ttft = round(np.mean(ttft_values), 2)
            if tps_values:
                tps = round(np.mean(tps_values), 2)
        
        # 평균 점수 계산 (10개 기준)
        criteria_scores = [avg_scores[criterion] for criterion in criteria]
        overall_avg = round(np.mean(criteria_scores), 2)
        
        # 행 데이터 구성
        row_data = {"Model": model_name, "Avg": overall_avg}
        row_data.update(avg_scores)
        row_data.update({"TTFT(ms)": ttft, "TPS": tps})
        
        table_data.append(row_data)
    
    # Human evaluation 추가
    print("Human evaluation 처리 중...")
    human_scores = {criterion: [] for criterion in criteria}
    
    for case_num in range(1, 5):
        eval_file = results_dir / f"Case{case_num}_Label_evaluation.json"
        
        if eval_file.exists():
            with open(eval_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 각 기준별 점수 수집
            for eval_item in data.get("evaluations", []):
                criterion = eval_item.get("criterion")
                score = eval_item.get("score", 0)
                if criterion in human_scores:
                    human_scores[criterion].append(score)
    
    # Human 평균 점수 계산
    human_avg_scores = {}
    for criterion in criteria:
        if human_scores[criterion]:
            human_avg_scores[criterion] = round(np.mean(human_scores[criterion]), 2)
        else:
            human_avg_scores[criterion] = 0.0
    
    # Human 평균 점수 계산
    human_criteria_scores = [human_avg_scores[criterion] for criterion in criteria]
    human_overall_avg = round(np.mean(human_criteria_scores), 2)
    
    # Human 행 추가
    human_row = {"Model": "Human", "Avg": human_overall_avg}
    human_row.update(human_avg_scores)
    human_row.update({"TTFT(ms)": "-", "TPS": "-"})
    
    table_data.append(human_row)
    
    return table_data

def generate_table():
    """논문용 테이블 생성 및 출력"""
    print("="*80)
    print("논문용 결과 테이블 생성")
    print("="*80)
    
    # 데이터 로드
    data = load_model_evaluations()
    
    if not data:
        print("데이터가 없습니다.")
        return
    
    # DataFrame 생성
    df = pd.DataFrame(data)
    
    # 컬럼 순서 정리
    criteria_cols = [
        "accurate", "clarity", "coherence", "completeness", "consistency",
        "neutrality", "persuasiveness", "validity", "fluency", "correctness"
    ]
    
    column_order = ["Model", "Avg"] + criteria_cols + ["TTFT(ms)", "TPS"]
    df = df.reindex(columns=column_order)
    
    # 테이블 출력
    print("\n" + "="*120)
    print("결과 테이블 (4 Case 평균)")
    print("="*120)
    
    # pandas 출력 옵션 설정
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', 20)
    
    print(df.to_string(index=False))
    
    # CSV로도 저장
    output_file = "paper_results_table.csv"
    df.to_csv(output_file, index=False)
    print(f"\nCSV 파일로 저장됨: {output_file}")
    
    # 기본 통계
    print(f"\n통계:")
    print(f"평가된 모델 수: {len(df) - 1}")  # Human 제외
    print(f"평가 기준 수: {len(criteria_cols)}")
    
    return df

def create_visualizations(df):
    """논문용 시각화 생성"""
    print("\n" + "="*80)
    print("시각화 생성 중...")
    print("="*80)
    
    # 스타일 설정
    plt.rcParams['figure.figsize'] = (15, 10)
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Human 제외한 모델들만
    model_df = df[df['Model'] != 'Human'].copy()
    human_avg = df[df['Model'] == 'Human']['Avg'].iloc[0]
    
    # 1. 전체 평균 점수 비교 (Bar Chart)
    plt.figure(figsize=(16, 8))
    
    # 모델들을 평균 점수 기준으로 정렬
    sorted_models = model_df.sort_values('Avg', ascending=True)
    
    bars = plt.barh(range(len(sorted_models)), sorted_models['Avg'], alpha=0.8)
    plt.axvline(x=human_avg, color='red', linestyle='--', linewidth=2, label=f'Human Baseline ({human_avg})')
    
    # 색상 구분 (Human baseline 기준)
    for i, bar in enumerate(bars):
        if sorted_models.iloc[i]['Avg'] >= human_avg:
            bar.set_color('green')
        else:
            bar.set_color('orange')
    
    plt.yticks(range(len(sorted_models)), sorted_models['Model'])
    plt.xlabel('Average Score across 10 Criteria')
    plt.title('Model Performance: Overall Average Score Comparison', fontsize=16, fontweight='bold')
    plt.legend()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('model_performance_overall.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. 히트맵 (모든 기준별 점수)
    plt.figure(figsize=(14, 10))
    
    criteria_cols = [
        "accurate", "clarity", "coherence", "completeness", "consistency",
        "neutrality", "persuasiveness", "validity", "fluency", "correctness"
    ]
    
    # 히트맵용 데이터 준비 (Human 포함)
    heatmap_data = df[['Model'] + criteria_cols].set_index('Model')
    
    # 평균 점수로 정렬
    avg_scores = df.set_index('Model')['Avg']
    heatmap_data = heatmap_data.loc[avg_scores.sort_values(ascending=False).index]
    
    sns.heatmap(heatmap_data, annot=True, cmap='RdYlGn', center=2.5, 
                fmt='.2f', cbar_kws={'label': 'Score'})
    plt.title('Detailed Performance Heatmap: All Evaluation Criteria', fontsize=16, fontweight='bold')
    plt.xlabel('Evaluation Criteria')
    plt.ylabel('Models')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('model_performance_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. 성능 vs 속도 산점도
    plt.figure(figsize=(12, 8))
    
    # TTFT와 TPS가 숫자인 모델들만
    perf_models = model_df[model_df['TTFT(ms)'].apply(lambda x: isinstance(x, (int, float)))]
    
    scatter = plt.scatter(perf_models['TTFT(ms)'], perf_models['TPS'], 
                         c=perf_models['Avg'], cmap='viridis', s=100, alpha=0.7)
    
    # 모델명 표시
    for idx, row in perf_models.iterrows():
        plt.annotate(row['Model'].replace('_', '\n'), 
                    (row['TTFT(ms)'], row['TPS']), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    plt.colorbar(scatter, label='Average Score')
    plt.xlabel('Time to First Token (ms)')
    plt.ylabel('Tokens Per Second')
    plt.title('Performance vs Speed Trade-off', fontsize=16, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('performance_speed_tradeoff.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. Top 5 모델 레이더 차트
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), subplot_kw=dict(projection='polar'))
    
    # Top 5 모델 선택
    top5_models = model_df.nlargest(5, 'Avg')
    
    # 기준들
    criteria_labels = ['Accurate', 'Clarity', 'Coherence', 'Complete', 'Consistent',
                      'Neutral', 'Persuasive', 'Valid', 'Fluent', 'Correct']
    
    angles = np.linspace(0, 2*np.pi, len(criteria_cols), endpoint=False).tolist()
    angles += angles[:1]  # 원형으로 만들기
    
    # Top 5 모델 레이더 차트
    for idx, (_, model) in enumerate(top5_models.iterrows()):
        values = [model[col] for col in criteria_cols] + [model[criteria_cols[0]]]
        axes[0].plot(angles, values, 'o-', linewidth=2, label=model['Model'][:15])
        axes[0].fill(angles, values, alpha=0.15)
    
    axes[0].set_xticks(angles[:-1])
    axes[0].set_xticklabels(criteria_labels)
    axes[0].set_ylim(0, 5)
    axes[0].set_title('Top 5 Models - Detailed Comparison', fontweight='bold')
    axes[0].legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
    
    # Human vs Best Model 비교
    best_model = top5_models.iloc[0]
    human_data = df[df['Model'] == 'Human'].iloc[0]
    
    human_values = [human_data[col] for col in criteria_cols] + [human_data[criteria_cols[0]]]
    best_values = [best_model[col] for col in criteria_cols] + [best_model[criteria_cols[0]]]
    
    axes[1].plot(angles, human_values, 'o-', linewidth=3, label='Human', color='red')
    axes[1].fill(angles, human_values, alpha=0.2, color='red')
    axes[1].plot(angles, best_values, 'o-', linewidth=3, label=f'Best: {best_model["Model"][:15]}', color='blue')
    axes[1].fill(angles, best_values, alpha=0.2, color='blue')
    
    axes[1].set_xticks(angles[:-1])
    axes[1].set_xticklabels(criteria_labels)
    axes[1].set_ylim(0, 5)
    axes[1].set_title('Human vs Best Model', fontweight='bold')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('top_models_radar.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("시각화 파일 저장 완료:")
    print("- model_performance_overall.png")
    print("- model_performance_heatmap.png") 
    print("- performance_speed_tradeoff.png")
    print("- top_models_radar.png")

def generate_paper_analysis(df):
    """논문 스타일 분석 보고서 생성"""
    
    analysis_text = f"""
# LLM Judge 평가 결과 분석 보고서
*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*

## 1. 실험 개요

본 연구는 16개의 대규모 언어모델(Large Language Model, LLM)을 대상으로 법률 문서 품질 평가 성능을 분석하였다. 
평가는 10가지 기준(정확성, 명확성, 일관성, 완전성, 일치성, 중립성, 설득력, 타당성, 유창성, 정확성)에 따라 
4개의 테스트 케이스를 대상으로 수행되었다.

## 2. 주요 결과 분석

### 2.1 전체 성능 순위

"""
    
    # 전체 순위 테이블 생성
    model_df = df[df['Model'] != 'Human'].copy()
    human_avg = df[df['Model'] == 'Human']['Avg'].iloc[0]
    
    ranked_models = model_df.sort_values('Avg', ascending=False)
    
    analysis_text += f"**Human Baseline: {human_avg}점**\n\n"
    analysis_text += "| 순위 | 모델명 | 평균 점수 | Human 대비 |\n"
    analysis_text += "|------|---------|-----------|-------------|\n"
    
    for i, (_, model) in enumerate(ranked_models.iterrows(), 1):
        diff = model['Avg'] - human_avg
        diff_str = f"+{diff:.2f}" if diff >= 0 else f"{diff:.2f}"
        analysis_text += f"| {i:2d} | {model['Model']:25s} | {model['Avg']:6.2f} | {diff_str:8s} |\n"
    
    # 통계 분석
    above_human = len(ranked_models[ranked_models['Avg'] >= human_avg])
    below_human = len(ranked_models[ranked_models['Avg'] < human_avg])
    
    analysis_text += f"""

### 2.2 Human Baseline 비교 분석

- **Human 수준 이상**: {above_human}개 모델 ({above_human/len(ranked_models)*100:.1f}%)
- **Human 수준 미만**: {below_human}개 모델 ({below_human/len(ranked_models)*100:.1f}%)
- **최고 성능 모델**: {ranked_models.iloc[0]['Model']} ({ranked_models.iloc[0]['Avg']:.2f}점)
- **최저 성능 모델**: {ranked_models.iloc[-1]['Model']} ({ranked_models.iloc[-1]['Avg']:.2f}점)

### 2.3 평가 기준별 상세 분석

"""
    
    # 기준별 최고/최저 성능 모델
    criteria_cols = [
        "accurate", "clarity", "coherence", "completeness", "consistency",
        "neutrality", "persuasiveness", "validity", "fluency", "correctness"
    ]
    
    criteria_names = {
        "accurate": "정확성", "clarity": "명확성", "coherence": "일관성", 
        "completeness": "완전성", "consistency": "일치성", "neutrality": "중립성",
        "persuasiveness": "설득력", "validity": "타당성", "fluency": "유창성", 
        "correctness": "정확성"
    }
    
    for criterion in criteria_cols:
        best_model = model_df.loc[model_df[criterion].idxmax()]
        worst_model = model_df.loc[model_df[criterion].idxmin()]
        human_score = df[df['Model'] == 'Human'][criterion].iloc[0]
        
        analysis_text += f"**{criteria_names[criterion]} ({criterion})**\n"
        analysis_text += f"- 최고: {best_model['Model']} ({best_model[criterion]:.2f}점)\n"
        analysis_text += f"- 최저: {worst_model['Model']} ({worst_model[criterion]:.2f}점)\n"
        analysis_text += f"- Human: {human_score:.2f}점\n\n"
    
    # 성능-속도 분석
    perf_models = model_df[model_df['TTFT(ms)'].apply(lambda x: isinstance(x, (int, float)))]
    if not perf_models.empty:
        fastest_ttft = perf_models.loc[perf_models['TTFT(ms)'].idxmin()]
        fastest_tps = perf_models.loc[perf_models['TPS'].idxmax()]
        
        analysis_text += f"""### 2.4 성능-속도 Trade-off 분석

**속도 성능**:
- **최단 TTFT**: {fastest_ttft['Model']} ({fastest_ttft['TTFT(ms)']:.2f}ms)
- **최고 TPS**: {fastest_tps['Model']} ({fastest_tps['TPS']:.2f} tokens/sec)

**종합 성능-속도 균형**:
효율적인 모델 선택을 위해서는 평가 점수와 추론 속도의 균형을 고려해야 한다.
"""

        # 효율성 지수 계산 (점수/시간)
        perf_models = perf_models.copy()
        perf_models['efficiency'] = perf_models['Avg'] / (perf_models['TTFT(ms)'] / 1000)
        best_efficiency = perf_models.loc[perf_models['efficiency'].idxmax()]
        
        analysis_text += f"- **최고 효율성**: {best_efficiency['Model']} (효율성 지수: {best_efficiency['efficiency']:.2f})\n\n"
    
    analysis_text += f"""### 2.5 모델 그룹별 성능 분석

"""
    
    # 모델 패밀리별 분석
    model_families = {}
    for _, row in model_df.iterrows():
        family = row['Model'].split('_')[0]
        if family not in model_families:
            model_families[family] = []
        model_families[family].append(row['Avg'])
    
    for family, scores in model_families.items():
        avg_score = np.mean(scores)
        analysis_text += f"- **{family.upper()} 계열**: 평균 {avg_score:.2f}점 ({len(scores)}개 모델)\n"
    
    analysis_text += f"""

### 2.6 결론 및 시사점

1. **성능 분포**: 전체 모델의 평균 성능은 {model_df['Avg'].mean():.2f}점으로, 
   Human baseline({human_avg:.2f}점)과 {'유사한' if abs(model_df['Avg'].mean() - human_avg) < 0.3 else '차이가 있는'} 수준을 보였다.

2. **기준별 특성**: 
   - 높은 점수: {model_df[criteria_cols].mean().idxmax()} (평균 {model_df[criteria_cols].mean().max():.2f}점)
   - 낮은 점수: {model_df[criteria_cols].mean().idxmin()} (평균 {model_df[criteria_cols].mean().min():.2f}점)

3. **실용적 고려사항**: 법률 문서 품질 평가 시스템 구축 시, 단순히 최고 성능 모델이 아닌 
   목적에 맞는 특정 기준에서의 성능과 추론 속도를 종합적으로 고려해야 한다.

---
*본 분석은 {len(model_df)}개 모델에 대한 {len(criteria_cols)}개 기준 평가 결과를 기반으로 작성되었습니다.*
"""
    
    # 분석 보고서 저장
    with open('llm_evaluation_analysis_report.md', 'w', encoding='utf-8') as f:
        f.write(analysis_text)
    
    print("\n" + "="*80)
    print("논문 스타일 분석 보고서")
    print("="*80)
    print(analysis_text)
    print("="*80)
    print("분석 보고서 저장: llm_evaluation_analysis_report.md")
    
    return analysis_text

if __name__ == "__main__":
    # 전체 분석 수행
    df = generate_table()
    create_visualizations(df)
    generate_paper_analysis(df)
