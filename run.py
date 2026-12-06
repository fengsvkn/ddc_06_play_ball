"""Portable entry point. Resource paths are rooted at this project, not cwd."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from kendama.cli import main

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    try:main(Path(__file__).resolve().parent)
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f'运行失败：{error}',file=sys.stderr)
        sys.exit(1)
