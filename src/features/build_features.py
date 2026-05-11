import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from src.utils.logger import get_logger
from src.utils.config import load_config, get_project_root
from src.utils.plot_style import setup_chinese_font

logger = get_logger("build_features")

def calculate_technical_indicators(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    features_cfg = config.get('features', {})
    
    # Basic returns and ranges
    df['daily_return'] = df['close'].pct_change()
    df['open_close_return'] = (df['close'] - df['open']) / df['open']
    df['high_low_range'] = (df['high'] - df['low']) / df['low']
    df['volume_change'] = df['volume'].pct_change()
    df['amount_change'] = df['amount'].pct_change()
    
    # MAs
    for w in features_cfg.get('ma_windows', [5, 10, 20]):
        df[f'MA{w}'] = df['close'].rolling(window=w).mean()
        df[f'close_ma{w}_ratio'] = df['close'] / df[f'MA{w}']
        
    # N-day returns
    for w in features_cfg.get('return_windows', [3, 5, 10]):
        df[f'return_{w}d'] = df['close'].pct_change(periods=w)
        
    # Volatility
    for w in features_cfg.get('volatility_windows', [5, 10, 20]):
        df[f'volatility_{w}d'] = df['daily_return'].rolling(window=w).std()
        
    # RSI (EWMA approach)
    rsi_window = features_cfg.get('rsi_window', 14)
    delta = df['close'].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/rsi_window, adjust=False).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1/rsi_window, adjust=False).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    fast = features_cfg.get('macd_fast', 12)
    slow = features_cfg.get('macd_slow', 26)
    signal = features_cfg.get('macd_signal', 9)
    exp1 = df['close'].ewm(span=fast, adjust=False).mean()
    exp2 = df['close'].ewm(span=slow, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
    df['MACD_hist'] = df['MACD'] - df['MACD_signal']
    
    return df

def generate_labels(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    label_cfg = config.get('label', {})
    t_down = label_cfg.get('threshold_down', -0.005)
    t_up = label_cfg.get('threshold_up', 0.005)
    
    df['next_return'] = df['close'].shift(-1) / df['close'] - 1
    
    def get_class(ret):
        if pd.isna(ret):
            return np.nan
        if ret < t_down:
            return 0
        elif ret > t_up:
            return 2
        else:
            return 1
            
    df['label'] = df['next_return'].apply(get_class)
    return df

def plot_close_and_ma(df: pd.DataFrame, stock_code: str, save_path: Path, config: dict):
    setup_chinese_font()
    plt.figure(figsize=(12, 6))
    plt.plot(df['date'], df['close'], label='Close', alpha=0.8)
    
    for w in config.get('features', {}).get('ma_windows', [5, 10, 20]):
        col = f'MA{w}'
        if col in df.columns:
            plt.plot(df['date'], df[col], label=col, alpha=0.8)
            
    plt.title(f"{stock_code} Close Price and Moving Averages")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def process_single_stock(stock_code: str, config: dict, root: Path) -> dict:
    raw_path = root / "data" / "raw" / f"{stock_code}.csv"
    if not raw_path.exists():
        logger.warning(f"原始文件不存在: {raw_path}")
        return None
        
    df = pd.read_csv(raw_path)
    if df.empty:
        logger.warning(f"数据为空: {stock_code}")
        return None
        
    # 重命名字段
    rename_map = {
        '日期': 'date', '开盘': 'open', '收盘': 'close', 
        '最高': 'high', '最低': 'low', '成交量': 'volume', 
        '成交额': 'amount', '振幅': 'amplitude', '涨跌幅': 'pct_change', 
        '涨跌额': 'change_amount', '换手率': 'turnover'
    }
    df.rename(columns=rename_map, inplace=True)
    
    # 必须包含 date 列
    if 'date' not in df.columns:
        logger.error(f"缺少 date 列: {stock_code}")
        return None
        
    # 基础清洗
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values('date', inplace=True)
    df.drop_duplicates(subset=['date'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    # 强制转换数值列
    num_cols = ['open', 'close', 'high', 'low', 'volume', 'amount']
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    # 特征与标签
    df = calculate_technical_indicators(df, config)
    df = generate_labels(df, config)
    
    # 增加 stock_code
    df.insert(0, 'stock_code', stock_code)
    
    # 统计缺失值总数（清理前）
    missing_count = int(df.isna().sum().sum())
    
    # 清理因指标或 next_return 产生的 NaN
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    if df.empty:
        logger.warning(f"清理 NaN 后数据为空: {stock_code}")
        return None
        
    # 训练/测试划分
    train_ratio = config.get('data', {}).get('train_ratio', 0.8)
    train_size = int(len(df) * train_ratio)
    df['split'] = 'train'
    if train_size < len(df):
        df.loc[train_size:, 'split'] = 'test'
        
    # 保存结果
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    save_path = processed_dir / f"{stock_code}_features.csv"
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    
    # 绘图
    figures_dir = root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_path = figures_dir / f"{stock_code}_close_and_ma.png"
    plot_close_and_ma(df, stock_code, plot_path, config)
    
    # 统计信息
    total_rows = len(df)
    train_rows = train_size
    test_rows = total_rows - train_rows
    down_count = int((df['label'] == 0).sum())
    flat_count = int((df['label'] == 1).sum())
    up_count = int((df['label'] == 2).sum())
    start_d = df['date'].min().strftime('%Y-%m-%d')
    end_d = df['date'].max().strftime('%Y-%m-%d')
    
    logger.info(f"✔ {stock_code} 处理完成: 总 {total_rows} 行 | 训练集 {train_rows} 行 | 测试集 {test_rows} 行")
    
    return {
        'stock_code': stock_code,
        'start_date': start_d,
        'end_date': end_d,
        'total_rows': total_rows,
        'train_rows': train_rows,
        'test_rows': test_rows,
        'down_count': down_count,
        'flat_count': flat_count,
        'up_count': up_count,
        'missing_values_count': missing_count,
        'output_file': str(save_path.relative_to(root)),
        'df': df
    }

def main(code: str = None):
    config = load_config()
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    
    if code:
        codes = [code]
    else:
        # 优先读取 raw 目录下已有的 csv，避免因部分下载失败而报错
        csv_files = list(raw_dir.glob("*.csv"))
        codes = [f.stem for f in csv_files if f.stem.isdigit()]
        if not codes:
            logger.warning("data/raw/ 目录下没有找到有效的股票 CSV，将使用 config 中的 stock_codes")
            codes = config['data']['stock_codes']
            
    logger.info(f"开始进行特征工程。共需处理 {len(codes)} 只股票。")
    
    summaries = []
    all_dfs = []
    
    for c in codes:
        logger.info(f"正在处理: {c}")
        res = process_single_stock(c, config, root)
        if res:
            all_dfs.append(res.pop('df'))
            summaries.append(res)
            
    if summaries:
        processed_dir = root / "data" / "processed"
        
        # 保存汇总报告
        summary_df = pd.DataFrame(summaries)
        summary_path = processed_dir / "feature_summary.csv"
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
        logger.info(f"特征工程汇总报告已保存至: {summary_path.relative_to(root)}")
        
        # 保存合并的 all_features.csv
        merged_df = pd.concat(all_dfs, ignore_index=True)
        merged_df.sort_values(['stock_code', 'date'], inplace=True)
        merged_path = processed_dir / "all_features.csv"
        merged_df.to_csv(merged_path, index=False, encoding="utf-8-sig")
        logger.info(f"所有股票特征数据已合并保存至: {merged_path.relative_to(root)} (共 {len(merged_df)} 行)")
    else:
        logger.warning("没有任何股票处理成功。")

if __name__ == "__main__":
    main()
