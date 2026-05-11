import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
import os

# 配置页面
st.set_page_config(page_title="A股涨幅预测系统", page_icon="📈", layout="wide")

# 获取项目根目录
project_root = Path(__file__).resolve().parent.parent

# 标签映射
LABEL_MAP = {0: "下跌", 1: "震荡", 2: "上涨"}
MODEL_FILES = {
    "LightGBM": {
        "pred": "data/processed/lightgbm_predictions.csv",
        "metrics": "models/lightgbm_metrics.json",
        "cm": "figures/lightgbm_confusion_matrix.png",
        "fi": "figures/lightgbm_feature_importance.png"
    },
    "LSTM": {
        "pred": "data/processed/lstm_predictions.csv",
        "metrics": "models/lstm_metrics.json",
        "cm": "figures/lstm_confusion_matrix.png",
        "fi": None
    },
    "LSTM Tuned": {
        "pred": "data/processed/lstm_tuned_predictions.csv",
        "metrics": "models/lstm_tuned_metrics.json",
        "cm": "figures/lstm_tuned_confusion_matrix.png",
        "fi": None
    },
    "Transformer": {
        "pred": "data/processed/transformer_predictions.csv",
        "metrics": "models/transformer_metrics.json",
        "cm": "figures/transformer_confusion_matrix.png",
        "fi": None
    }
}

@st.cache_data
def load_features():
    path = project_root / "data" / "processed" / "all_features.csv"
    if path.exists():
        df = pd.read_csv(path)
        df['date'] = pd.to_datetime(df['date'])
        return df
    return None

@st.cache_data
def load_csv(rel_path):
    path = project_root / rel_path
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_data
def load_json(rel_path):
    path = project_root / rel_path
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def main():
    st.title("基于机器学习的 A 股下一交易日涨幅区间预测系统")
    st.markdown("""
    **简介说明：**
    - 使用 A 股历史日线数据，构造技术指标特征。
    - 使用 LightGBM、LSTM、Transformer Encoder 等模型进行三分类预测。
    - 预测目标是下一交易日的涨幅区间：
      - **下跌**：next_return < -0.5%
      - **震荡**：-0.5% <= next_return <= 0.5%
      - **上涨**：next_return > 0.5%
    
    > ⚠️ **重要提示**：本预测结果仅用于课程机器学习实验展示，不构成任何形式的投资建议。
    """)

    features_df = load_features()
    if features_df is None:
        st.error("找不到特征文件，请先运行 `python scripts/build_features.py` 等处理脚本。")
        return

    stock_codes = sorted(features_df['stock_code'].unique().tolist())
    if not stock_codes:
        st.error("特征文件中没有找到股票数据。")
        return

    st.sidebar.header("参数配置")
    selected_stock = st.sidebar.selectbox("选择股票代码", stock_codes)
    selected_model = st.sidebar.selectbox("选择预测模型", list(MODEL_FILES.keys()))
    show_raw_data = st.sidebar.checkbox("显示原始数据表", value=True)
    show_diagnostics = st.sidebar.checkbox("显示模型诊断详情", value=True)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    **实验免责声明**：
    此页面展示的是测试集历史回测预测结果，用于评估模型效果。
    不包含实时交易接口，请勿依此进行实盘交易。
    """)

    # 1. 股票行情展示模块
    st.header(f"📈 股票行情分析: {selected_stock}")
    stock_df = features_df[features_df['stock_code'] == selected_stock].copy()
    stock_df.sort_values('date', inplace=True)
    
    if not stock_df.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(stock_df['date'], stock_df['close'], label='Close', alpha=0.8)
        for ma in ['MA5', 'MA10', 'MA20']:
            if ma in stock_df.columns:
                ax.plot(stock_df['date'], stock_df[ma], label=ma, alpha=0.8)
        ax.set_title(f"{selected_stock} 价格趋势")
        ax.legend()
        st.pyplot(fig)
        
        col1, col2 = st.columns([2, 1])
        with col1:
            if show_raw_data:
                st.subheader("最近若干天数据表")
                disp_cols = ['date', 'open', 'high', 'low', 'close', 'volume', 'pct_change', 'daily_return', 'label', 'split']
                disp_df = stock_df[[c for c in disp_cols if c in stock_df.columns]].tail(10)
                st.dataframe(disp_df)
        with col2:
            st.subheader("标签分布 (全时段)")
            label_counts = stock_df['label'].map(LABEL_MAP).value_counts()
            st.bar_chart(label_counts)
            
    # 2. 模型预测展示模块
    st.header(f"🔮 模型回测预测: {selected_model}")
    st.info("当前展示的是测试集历史回测预测结果，用于评估模型效果；后续如需预测最新交易日，需要扩展实时数据获取与在线推理模块。")
    
    pred_path = MODEL_FILES[selected_model]["pred"]
    preds_df = load_csv(pred_path)
    
    if preds_df is not None:
        stock_preds = preds_df[preds_df['stock_code'] == selected_stock].copy()
        if not stock_preds.empty:
            stock_preds.sort_values('date', inplace=True)
            latest_pred = stock_preds.iloc[-1]
            
            pred_class = LABEL_MAP.get(latest_pred['pred_label'], "未知")
            true_class = LABEL_MAP.get(latest_pred['true_label'], "未知")
            probs = [latest_pred['pred_prob_down'], latest_pred['pred_prob_flat'], latest_pred['pred_prob_up']]
            max_prob = max(probs)
            
            st.subheader("最近一条测试集预测记录")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("日期", latest_pred['date'])
            c2.metric("预测涨跌", pred_class)
            c3.metric("真实涨跌", true_class)
            c4.metric("最大置信度", f"{max_prob:.2%}")
            
            if max_prob < 0.45:
                st.warning("⚠️ 模型置信度较低，预测结果仅供实验分析")
                
            st.markdown(f"**概率详情**：下跌: {probs[0]:.2%} | 震荡: {probs[1]:.2%} | 上涨: {probs[2]:.2%}")
            if 'next_return' in latest_pred:
                st.markdown(f"**实际次日收益率**: {latest_pred['next_return']:.2%}")
                
            with st.expander("展开查看最近的预测明细列表"):
                st.dataframe(stock_preds.tail(15))
        else:
            st.warning(f"没有找到 {selected_stock} 在该模型下的测试集预测记录。")
    else:
        st.error(f"找不到 {selected_model} 的预测文件，请先运行相应的训练脚本。")
        
    # 3. 模型评估展示模块
    st.header("📊 模型评估详情")
    
    metrics = load_json(MODEL_FILES[selected_model]["metrics"])
    if metrics:
        st.subheader("整体评估指标")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
        m2.metric("Macro F1", f"{metrics.get('macro_f1', 0):.4f}")
        m3.metric("Weighted F1", f"{metrics.get('weighted_f1', 0):.4f}")
        m4.metric("Precision Mac", f"{metrics.get('precision_macro', 0):.4f}")
        m5.metric("Recall Mac", f"{metrics.get('recall_macro', 0):.4f}")
        
    if show_diagnostics:
        st.subheader("模型对比")
        comp_df = load_csv("data/processed/model_comparison.csv")
        if comp_df is not None:
            st.dataframe(comp_df)
            comp_img_path = project_root / "figures/model_comparison.png"
            if comp_img_path.exists():
                st.image(str(comp_img_path), caption="不同模型与Baseline表现对比")
            st.markdown("💡 **提示**：LightGBM 通常作为默认推荐模型，因为训练快、表现稳定、可解释性强。")
            
        c1, c2 = st.columns(2)
        cm_path = project_root / MODEL_FILES[selected_model]["cm"]
        if cm_path.exists():
            with c1:
                st.image(str(cm_path), caption=f"{selected_model} 混淆矩阵")
                
        fi_path_rel = MODEL_FILES[selected_model]["fi"]
        if fi_path_rel:
            fi_path = project_root / fi_path_rel
            if fi_path.exists():
                with c2:
                    st.image(str(fi_path), caption=f"{selected_model} 特征重要性")
                    
        per_stock_df = load_csv("data/processed/per_stock_metrics.csv")
        if per_stock_df is not None:
            st.subheader(f"按股票评估表现 ({selected_model})")
            m_df = per_stock_df[per_stock_df['Model'] == selected_model]
            if not m_df.empty:
                s_code = int(selected_stock) if str(selected_stock).isdigit() else selected_stock
                s_df = m_df[m_df['Stock'] == s_code]
                if not s_df.empty:
                    st.write(f"当前选择股票 {selected_stock} 的评估：")
                    st.dataframe(s_df)
                else:
                    st.write("未找到当前所选股票的独立评估数据。")

    # 4. 项目结论
    st.markdown("---")
    st.header("💡 实验结论")
    st.markdown("""
    1. 三分类股票涨幅区间预测难度较高。
    2. 模型准确率略高于多数派基线和随机水平，说明技术指标包含一定的趋势信息。
    3. **LightGBM 综合表现较稳定**，训练迅速、可解释性强，适合作为本系统默认模型。
    4. LSTM 和 Transformer 虽能建模时序关系，但在当前数据规模和特征条件下，没有显著超越 LightGBM。
    5. 后续可加入大盘指数、行业指数、资金流向、新闻情绪等外部特征改进效果。
    
    > **免责声明**：本系统仅用于课程实验，不构成任何实盘投资建议！
    """)

if __name__ == "__main__":
    main()
