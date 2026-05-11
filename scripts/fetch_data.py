import sys
import argparse
from pathlib import Path

# 将项目根目录加入 sys.path，以便以 script 方式运行时能正确引入 src 模块
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.fetch_data import fetch_all_data
from src.utils.logger import get_logger

logger = get_logger("scripts.fetch_data")

def main():
    parser = argparse.ArgumentParser(description="A股数据获取脚本")
    parser.add_argument("--code", type=str, help="指定下载单只股票的代码，例如 600519")
    args = parser.parse_args()

    logger.info("="*50)
    logger.info("启动数据获取脚本...")
    fetch_all_data(code=args.code)
    logger.info("="*50)

if __name__ == "__main__":
    main()
