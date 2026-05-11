import yaml
from pathlib import Path

def get_project_root() -> Path:
    """
    返回项目根目录路径。
    当前文件位于 src/utils/config.py，因此向上一层为 utils，再上一层为 src，再上一层为项目根目录。
    """
    return Path(__file__).resolve().parent.parent.parent

def load_config() -> dict:
    """
    读取并返回 config/config.yaml 中的配置
    """
    root = get_project_root()
    config_path = root / "config" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
