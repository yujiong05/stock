import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.evaluate.diagnostics import generate_diagnostics
from src.utils.logger import get_logger

logger = get_logger("scripts.diagnose_models")

def main():
    logger.info("="*50)
    logger.info("启动模型效果诊断...")
    generate_diagnostics()
    logger.info("="*50)

if __name__ == "__main__":
    main()
