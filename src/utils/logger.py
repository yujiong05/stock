import logging
from pathlib import Path
from datetime import datetime
from src.utils.config import get_project_root

def get_logger(name: str) -> logging.Logger:
    """
    获取配置好的 logger 实例，同时输出到控制台和文件。
    """
    logger = logging.getLogger(name)
    
    # 避免重复添加 Handler
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - [%(name)s] - %(message)s'
        )

        # 控制台输出
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # 文件输出
        root = get_project_root()
        log_dir = root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        
        current_date = datetime.now().strftime("%Y%m%d")
        log_file = log_dir / f"app_{current_date}.log"
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
    return logger
