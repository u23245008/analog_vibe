"""Run the selected 3.8005 speech-enhancement pipeline on new WAV inputs."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "challenge2"
    sys.path.insert(0, str(folder))
    runpy.run_path(str(folder / "denoise_38005.py"), run_name="__main__")
