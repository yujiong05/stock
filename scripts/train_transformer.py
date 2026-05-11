import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.train_transformer import train_transformer
from src.utils.logger import get_logger

logger = get_logger("scripts.train_transformer")

def main():
    logger.info("="*50)
    logger.info("启动 Transformer 训练脚本...")
    train_transformer()
    logger.info("="*50)

if __name__ == "__main__":
    main()
