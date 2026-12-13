"""Run only the selected r396 model, using local weights."""
from pathlib import Path
import runpy,sys
if __name__=="__main__":
 folder=Path(__file__).resolve().parent/"challenge2"
 sys.path.insert(0,str(folder))
 runpy.run_path(str(folder/"denoise_383904.py"),run_name="__main__")
