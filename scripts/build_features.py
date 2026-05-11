import sys
import argparse
from pathlib import Path

# 将项目根目录加入 sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.features.build_features import main as build_features_main
from src.utils.logger import get_logger

logger = get_logger("scripts.build_features")

def main():
    parser = argparse.ArgumentParser(description="特征工程与数据清洗脚本")
    parser.add_argument("--code", type=str, help="指定处理单只股票的代码，例如 600519")
    args = parser.parse_args()

    logger.info("="*50)
    logger.info("启动特征工程脚本...")
    build_features_main(code=args.code)
    logger.info("="*50)

if __name__ == "__main__":
    main()
