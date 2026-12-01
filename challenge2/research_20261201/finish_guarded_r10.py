import sys
from pathlib import Path
import subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable)
subprocess.run([str(C),'guarded_student_r10.py'],check=True)
subprocess.run([str(S),'score_round.py',*['r10_guarded_'+m for m in ['coherence','phasebound','both']],'--workers','2'],check=True)
