import sys
from pathlib import Path

# 将项目根目录加入 sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.train_lightgbm import train_lightgbm
from src.utils.logger import get_logger

logger = get_logger("scripts.train_lightgbm")

def main():
    logger.info("="*50)
    logger.info("启动 LightGBM 训练脚本...")
    train_lightgbm()
    logger.info("="*50)

if __name__ == "__main__":
    main()
