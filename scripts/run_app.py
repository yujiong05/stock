import sys
import subprocess
from pathlib import Path

def main():
    root_dir = Path(__file__).resolve().parent.parent
    app_path = root_dir / "app" / "streamlit_app.py"
    
    print("="*50)
    print(f"Starting Streamlit app at: {app_path}")
    print("="*50)
    
    # Run the streamlit application
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], cwd=str(root_dir))

if __name__ == "__main__":
    main()
