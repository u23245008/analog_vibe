import sys
from pathlib import Path
import subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable);subprocess.run([str(C),'noisy_phase_r12.py'],check=True);subprocess.run([str(S),'score_round.py','r12_noisyphase_a25','r12_noisyphase_a50','r12_noisyphase_a100','--workers','2'],check=True)
