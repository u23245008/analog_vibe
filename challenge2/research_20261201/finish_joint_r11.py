import sys
from pathlib import Path
import subprocess
R=Path(__file__).resolve().parent;S=Path(sys.executable)
for kind in ['r10','r11']:subprocess.run([str(S),'combine_routes_r11.py','--matched','r11_common_u1_public_blend_a10_p100','--unmatched',kind+'_learned_decoupled_a10_p100','--tag','r11_joint_'+kind],check=True)
subprocess.run([str(S),'score_round.py','r11_joint_r10','r11_joint_r11','--workers','2'],check=True)
