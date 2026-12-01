import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable)
for exe,args in [(C,['guard_joint_r11.py']),(S,['score_round.py','r11_joint_guarded','--workers','1']),(C,['evaluate_fidelity.py','--dataset',json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'],'--output',str(R/'runs/r11_joint_guarded')]),(S,['group_scores_r10.py','r11_joint_guarded'])]:subprocess.run([str(exe),*args],check=True)
