import sys
from pathlib import Path
import subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable)
for tag in ['r11_common_original_public','r11_common_u1_public']:
 label=tag+'_blend';subprocess.run([str(C),'r4_decoupled_fusion.py','--base','r9_consensus_decoupled_a25_p100','--expert',tag,'--tag',label,'--magnitudes','.1','.25','--phases','.5','1','--preserve-rms'],check=True);names=[label+'_a'+str(a)+'_p'+str(b) for a in [10,25] for b in [50,100]];subprocess.run([str(S),'score_round.py',*names,'--workers','2'],check=True)
