import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.train_lstm_tuned import train_lstm_tuned
from src.utils.logger import get_logger

logger = get_logger("scripts.train_lstm_tuned")

def main():
    logger.info("="*50)
    logger.info("启动优化版 LSTM_Tuned 训练脚本...")
    train_lstm_tuned()
    logger.info("="*50)

if __name__ == "__main__":
    main()
