import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.utils.logger import get_logger
from src.utils.config import load_config, get_project_root

logger = get_logger("diagnostics")

def calculate_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    return acc, macro_f1, weighted_f1

def generate_diagnostics():
    root = get_project_root()
    config = load_config()
    
    features_path = root / "data" / "processed" / "all_features.csv"
    if not features_path.exists():
        logger.error("all_features.csv 不存在")
        return
        
    df = pd.read_csv(features_path)
    df['date'] = pd.to_datetime(df['date'])
    
    figures_dir = root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 标签分布分析
    logger.info("正在分析标签分布...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    sns.countplot(x='label', data=df, ax=axes[0])
    axes[0].set_title("All Data Label Distribution")
    sns.countplot(x='label', data=df[df['split']=='train'], ax=axes[1])
    axes[1].set_title("Train Label Distribution")
    sns.countplot(x='label', data=df[df['split']=='test'], ax=axes[2])
    axes[2].set_title("Test Label Distribution")
    plt.tight_layout()
    plt.savefig(figures_dir / "label_distribution.png")
    plt.close()
    
    # 2. 基准模型计算 (Majority & Prev Direction)
    logger.info("计算 Baseline 指标...")
    train_df = df[df['split'] == 'train']
    test_df = df[df['split'] == 'test']
    
    # LSTM 使用了基于序列的测试集，直接取 lstm_predictions 里的 true_label 是最准的，但为了公平，我们使用 all_features 的 test_df。
    y_test = test_df['label'].values
    majority_class = train_df['label'].mode()[0]
    
    maj_preds = np.full_like(y_test, fill_value=majority_class)
    maj_acc, maj_mf1, maj_wf1 = calculate_metrics(y_test, maj_preds)
    
    t_down = config.get('label', {}).get('threshold_down', -0.005)
    t_up = config.get('label', {}).get('threshold_up', 0.005)
    
    def get_class(ret):
        if pd.isna(ret): return 1
        if ret < t_down: return 0
        elif ret > t_up: return 2
        else: return 1
        
    # 近似当天的涨跌代表对明天的预测 (Previous direction)
    prev_preds = test_df['daily_return'].apply(get_class).values
    prev_acc, prev_mf1, prev_wf1 = calculate_metrics(y_test, prev_preds)
    
    metrics_records = [
        {"Model": "Majority Baseline", "Accuracy": maj_acc, "Macro F1": maj_mf1, "Weighted F1": maj_wf1},
        {"Model": "Prev Direction Baseline", "Accuracy": prev_acc, "Macro F1": prev_mf1, "Weighted F1": prev_wf1}
    ]
    
    lgb_pred_path = root / "data" / "processed" / "lightgbm_predictions.csv"
    lstm_pred_path = root / "data" / "processed" / "lstm_predictions.csv"
    lstm_tuned_pred_path = root / "data" / "processed" / "lstm_tuned_predictions.csv"
    transformer_pred_path = root / "data" / "processed" / "transformer_predictions.csv"
    
    lgb_df, lstm_df, lstm_tuned_df, transformer_df = None, None, None, None
    
    if lgb_pred_path.exists():
        lgb_df = pd.read_csv(lgb_pred_path)
        a, m, w = calculate_metrics(lgb_df['true_label'], lgb_df['pred_label'])
        metrics_records.append({"Model": "LightGBM", "Accuracy": a, "Macro F1": m, "Weighted F1": w})
        
    if lstm_pred_path.exists():
        lstm_df = pd.read_csv(lstm_pred_path)
        a, m, w = calculate_metrics(lstm_df['true_label'], lstm_df['pred_label'])
        metrics_records.append({"Model": "LSTM", "Accuracy": a, "Macro F1": m, "Weighted F1": w})
        
    if lstm_tuned_pred_path.exists():
        lstm_tuned_df = pd.read_csv(lstm_tuned_pred_path)
        a, m, w = calculate_metrics(lstm_tuned_df['true_label'], lstm_tuned_df['pred_label'])
        metrics_records.append({"Model": "LSTM Tuned", "Accuracy": a, "Macro F1": m, "Weighted F1": w})
        
    if transformer_pred_path.exists():
        transformer_df = pd.read_csv(transformer_pred_path)
        a, m, w = calculate_metrics(transformer_df['true_label'], transformer_df['pred_label'])
        metrics_records.append({"Model": "Transformer", "Accuracy": a, "Macro F1": m, "Weighted F1": w})
        
    comp_df = pd.DataFrame(metrics_records)
    comp_df.to_csv(root / "data" / "processed" / "model_comparison.csv", index=False)
    
    plt.figure(figsize=(10, 6))
    comp_df_melt = comp_df.melt(id_vars=["Model"], var_name="Metric", value_name="Score")
    sns.barplot(x="Model", y="Score", hue="Metric", data=comp_df_melt)
    plt.title("Model Comparison")
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig(figures_dir / "model_comparison.png")
    plt.close()
    
    # 3. 按股票评估
    logger.info("分析单股表现...")
    per_stock = []
    
    for name, m_df in [("LightGBM", lgb_df), ("LSTM", lstm_df), ("LSTM Tuned", lstm_tuned_df), ("Transformer", transformer_df)]:
        if m_df is not None:
            for stock, group in m_df.groupby('stock_code'):
                a, m, _ = calculate_metrics(group['true_label'], group['pred_label'])
                per_stock.append({"Stock": stock, "Model": name, "Accuracy": a, "Macro F1": m, "Samples": len(group)})
                
    if per_stock:
        pd.DataFrame(per_stock).to_csv(root / "data" / "processed" / "per_stock_metrics.csv", index=False)
        
    # 4 & 5. 置信度与分类指标详情
    logger.info("分析概率置信度与分类细节...")
    diag_json = {}
    
    for name, m_df in [("LightGBM", lgb_df), ("LSTM", lstm_df), ("LSTM_Tuned", lstm_tuned_df), ("Transformer", transformer_df)]:
        if m_df is None: continue
        
        m_df['max_prob'] = m_df[['pred_prob_down', 'pred_prob_flat', 'pred_prob_up']].max(axis=1)
        
        conf_analysis = {
            "mean_max_prob": float(m_df['max_prob'].mean()), 
            "median_max_prob": float(m_df['max_prob'].median()), 
            "thresholds": {}
        }
        
        for th in [0.4, 0.5, 0.6, 0.7]:
            high_conf = m_df[m_df['max_prob'] >= th]
            coverage = len(high_conf) / len(m_df) if len(m_df) > 0 else 0
            acc = accuracy_score(high_conf['true_label'], high_conf['pred_label']) if len(high_conf) > 0 else 0
            conf_analysis["thresholds"][str(th)] = {"coverage": float(coverage), "accuracy": float(acc)}
            
        cls_rep = classification_report(m_df['true_label'], m_df['pred_label'], output_dict=True, zero_division=0)
        
        diag_json[name] = {
            "confidence_analysis": conf_analysis,
            "class_0_down": cls_rep.get("0", {}),
            "class_1_flat": cls_rep.get("1", {}),
            "class_2_up": cls_rep.get("2", {})
        }
        
    with open(root / "models" / "model_diagnosis.json", "w", encoding="utf-8") as f:
        json.dump(diag_json, f, indent=4, ensure_ascii=False)
        
    logger.info("诊断流程完成，结果已保存至 models/model_diagnosis.json 及 figures/")

if __name__ == "__main__":
    generate_diagnostics()
