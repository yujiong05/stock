import yaml
from pathlib import Path
import logging

# 配置日志格式
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    # 获取项目根目录 (跨平台兼容的 pathlib 操作)
    project_root = Path(__file__).resolve().parent
    config_path = project_root / "config" / "config.yaml"
    
    if not config_path.exists():
        logging.error(f"Config file not found at: {config_path}")
        return

    # 读取配置
    config = load_config(config_path)
    
    logging.info("="*50)
    logging.info(f"Project Initialized: {config['project']['name']} (v{config['project']['version']})")
    logging.info(f"Using Random Seed: {config['project']['random_seed']}")
    logging.info(f"Stock Codes: {', '.join(config['data']['stock_codes'])}")
    logging.info(f"Data Period: {config['data']['start_date']} to {config['data']['end_date']}")
    logging.info(f"Train Ratio: {config['data']['train_ratio']}")
    logging.info(f"Feature Window Length: {config['features']['window_length']}")
    logging.info(f"Sequence Length (LSTM/Transformer): {config['model']['sequence_length']}")
    logging.info(f"Classification Thresholds: Down < {config['model']['threshold_down']}, Up > {config['model']['threshold_up']}")
    
    # 确保模型保存目录存在
    models_dir = project_root / config['model']['save_dir']
    models_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Model Save Directory: {models_dir}")
    
    logging.info("Environment is ready!")
    logging.info("="*50)

if __name__ == "__main__":
    main()
