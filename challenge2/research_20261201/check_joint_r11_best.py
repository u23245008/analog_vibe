import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);G=Path(sys.executable);S=Path(sys.executable);name='r11_joint_r11'
while not (R/'runs'/name/'evaluation.json').exists():time.sleep(1)
d=json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']
for exe,args in [(C,['evaluate_fidelity.py','--dataset',d,'--output',str(R/'runs'/name)]),(S,['group_scores_r10.py',name]),(S,['category_scores_r11.py',name]),(C,['make_listening_r5.py','--base','r9_consensus_decoupled_a25_p100','--candidate',name,'--tag','listening_20261129_joint3690_r11']),(G,['quality_proxy.py',name,'--stride','1'])]:subprocess.run([str(exe),*args],check=True)
