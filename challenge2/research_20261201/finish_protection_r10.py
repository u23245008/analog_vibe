import sys
from pathlib import Path
import subprocess
R=Path(__file__).resolve().parent;S=Path(sys.executable);names=['r10_learned_decoupled_a10_p100','r10_student_direct_wave10','r10_student_consensus_suppress25']
subprocess.run([str(S),'protect_unmatched_r10.py',*names],check=True);subprocess.run([str(S),'score_round.py',*[n+'_matched_only' for n in names],'--workers','2'],check=True)
