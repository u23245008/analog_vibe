import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;S=Path(sys.executable);deadline=time.time()+7200
for name in ['r11_common_original_public','r11_common_u1_public','r11_common_u3_public','r11_common_u1_student']:
 while not (R/'runs'/name/'inference_complete.json').exists():
  assert time.time()<deadline
  time.sleep(2)
 subprocess.run([str(S),'score_round.py',name,'--workers','1'],check=True)
