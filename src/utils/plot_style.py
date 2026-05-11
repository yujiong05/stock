import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from src.utils.logger import get_logger

logger = get_logger("plot_style")

def setup_chinese_font():
    """
    配置 matplotlib 中文字体
    自动检测可用中文字体并设置
    """
    preferred_fonts = [
        "Microsoft YaHei", "SimHei", "SimSun", 
        "Noto Sans CJK SC", "Source Han Sans SC", "Arial Unicode MS"
    ]
    
    available_fonts = set(f.name for f in fm.fontManager.ttflist)
    selected_font = None
    
    for font in preferred_fonts:
        if font in available_fonts:
            selected_font = font
            break
            
    if selected_font:
        plt.rcParams['font.sans-serif'] = [selected_font] + plt.rcParams['font.sans-serif']
        plt.rcParams['axes.unicode_minus'] = False
        logger.info(f"已成功设置 matplotlib 中文字体: {selected_font}")
    else:
        logger.warning("未检测到常用中文字体，中文可能会显示为方框，建议检查系统字体配置。")
        selected_font = "Default"
        
    return selected_font
