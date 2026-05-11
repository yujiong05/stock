import pandas as pd
import akshare as ak
import time
import random
from datetime import datetime
from src.utils.logger import get_logger
from src.utils.config import load_config, get_project_root

logger = get_logger("fetch_data")

def validate_data(df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
    """
    基础数据校验：
    - 检查空数据
    - 检查必须的列
    - 日期排序与去重
    """
    if df.empty:
        logger.warning(f"{stock_code}: 获取到的数据为空。")
        return pd.DataFrame()
        
    # ak.stock_zh_a_hist 预期返回字段
    essential_cols = ['日期', '开盘', '收盘', '最高', '最低', '成交量']
    missing_cols = [col for col in essential_cols if col not in df.columns]
    
    if missing_cols:
        logger.error(f"{stock_code}: 缺少关键字段 {missing_cols}，跳过保存。")
        return pd.DataFrame()
        
    try:
        # 日期转换为 datetime 类型用于排序和去重
        df['日期'] = pd.to_datetime(df['日期'])
        # 去重并按日期升序排列
        df = df.sort_values('日期').drop_duplicates(subset=['日期'], keep='last')
        return df
    except Exception as e:
        logger.error(f"{stock_code}: 日期列解析或排序失败 - {e}")
        return pd.DataFrame()

def fetch_all_data(code: str = None):
    """
    批量获取配置中指定的 A 股历史日线数据。
    支持重试、间隔、跳过已有数据等容错机制。
    """
    config = load_config()
    if code:
        stock_codes = [code]
    else:
        stock_codes = config['data']['stock_codes']
        
    start_date = config['data']['start_date']
    end_date = config['data'].get('end_date', '')
    adjust_config = config['data'].get('adjust', 'qfq')
    skip_existing = config['data'].get('skip_existing', False)
    
    # 获取重试参数，提供默认值以防万一
    fetch_config = config.get('fetch', {})
    retry_times = fetch_config.get('retry_times', 3)
    sleep_min = fetch_config.get('sleep_min', 2)
    sleep_max = fetch_config.get('sleep_max', 5)
    
    # 转换 AKShare 的 adjust 参数
    adjust_param = "" if adjust_config.lower() == "none" else adjust_config.lower()
    
    # 若配置为空，则默认取当前日期
    if not end_date:
        end_date = datetime.now().strftime("%Y%m%d")
        
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"开始获取 A 股数据，共计 {len(stock_codes)} 只股票。")
    logger.info(f"日期范围: {start_date} 至 {end_date} | 复权: {adjust_config}")
    
    success_count = 0
    failed_list = []
    ssl_error_count = 0
    
    for idx, current_code in enumerate(stock_codes):
        save_path = raw_dir / f"{current_code}.csv"
        
        # 检查跳过机制
        if skip_existing and save_path.exists() and save_path.stat().st_size > 0:
            logger.info(f"⏭ {current_code} 本地已存在非空文件，跳过下载。")
            success_count += 1
            continue
            
        # 股票间的请求间隔，除了第一只外
        if idx > 0:
            sleep_time = random.uniform(1, 3)
            time.sleep(sleep_time)
            
        success = False
        last_error = ""
        
        for attempt in range(1, retry_times + 1):
            try:
                if attempt == 1:
                    logger.info(f"正在获取: {current_code}")
                else:
                    logger.info(f"🔄 正在重试获取 {current_code} (第 {attempt}/{retry_times} 次尝试)...")
                
                df = ak.stock_zh_a_hist(symbol=current_code, period="daily", start_date=start_date, end_date=end_date, adjust=adjust_param)
                
                df = validate_data(df, current_code)
                if df.empty:
                    last_error = "获取的数据为空或校验不通过"
                    break # 数据本身为空不需要重试网络请求
                    
                # 以 utf-8-sig 保存，防止 Windows Excel 打开乱码
                df.to_csv(save_path, index=False, encoding="utf-8-sig")
                
                row_count = len(df)
                min_date = df['日期'].min().strftime('%Y-%m-%d')
                max_date = df['日期'].max().strftime('%Y-%m-%d')
                
                logger.info(f"✔ {current_code} 获取成功: 共 {row_count} 行 | 范围: {min_date} 至 {max_date} | 保存至: {save_path.relative_to(root)}")
                success = True
                ssl_error_count = 0 # 成功后重置连续错误计数
                break
                
            except Exception as e:
                error_msg = str(e)
                last_error = error_msg
                logger.warning(f"⚠️ {current_code} 获取异常 (第 {attempt} 次): {type(e).__name__} - {error_msg}")
                
                if "SSL" in error_msg or "SSLError" in type(e).__name__ or "Max retries" in error_msg:
                    ssl_error_count += 1
                    
                if attempt < retry_times:
                    sleep_time = random.uniform(sleep_min, sleep_max)
                    logger.info(f"⏳ 等待 {sleep_time:.2f} 秒后重试...")
                    time.sleep(sleep_time)
                    
        if success:
            success_count += 1
        else:
            logger.error(f"❌ {current_code} 获取彻底失败。")
            failed_list.append({
                "stock_code": current_code,
                "error": last_error,
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            
        # 网络诊断提示
        if ssl_error_count >= 3:
            logger.warning("="*50)
            logger.warning("💡 网络诊断提示：检测到连续多次 SSL/网络请求错误。")
            logger.warning("可能是本地网络、代理设置、证书问题或 AKShare 接口临时受到限制。")
            logger.warning("建议：1. 稍后重试； 2. 切换网络或关闭/开启代理 VPN； 3. 执行 pip install -U akshare requests certifi urllib3 更新依赖。")
            logger.warning("="*50)
            ssl_error_count = 0 # 提示后清零重新计算
            
    # 输出结果与失败清单
    logger.info("="*50)
    logger.info(f"数据获取任务结束。成功: {success_count} / 失败: {len(failed_list)} / 总计: {len(stock_codes)}")
    
    if failed_list:
        logger.error(f"失败股票列表: {[item['stock_code'] for item in failed_list]}")
        logs_dir = root / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        failed_df = pd.DataFrame(failed_list)
        failed_csv_path = logs_dir / f"fetch_failed_{datetime.now().strftime('%Y%m%d')}.csv"
        failed_df.to_csv(failed_csv_path, index=False, encoding="utf-8-sig")
        logger.info(f"已将失败清单保存至: {failed_csv_path.relative_to(root)}")

if __name__ == "__main__":
    fetch_all_data()
