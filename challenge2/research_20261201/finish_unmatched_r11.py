import sys
from pathlib import Path
import subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable);subprocess.run([str(C),'unmatched_detail_r11.py'],check=True);subprocess.run([str(S),'score_round.py','r11_unmatched_detail_a3','r11_unmatched_detail_a10','r11_unmatched_detail_a25','--workers','2'],check=True)
