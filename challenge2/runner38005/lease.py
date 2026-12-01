"""Cross-platform advisory lock for a single model inference stage."""
from contextlib import contextmanager
from pathlib import Path
import os,time
@contextmanager
def exclusive_xpu():
 p=Path(__file__).resolve().parent/'noisy_only_cache/device.lock';p.parent.mkdir(exist_ok=True)
 with p.open('a+b') as f:
  if f.tell()==0:f.write(b'0');f.flush()
  while True:
   try:
    f.seek(0)
    if os.name=='nt':
     import msvcrt
     msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    else:
     import fcntl
     fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    break
   except OSError:time.sleep(1)
  try:yield
  finally:
   f.seek(0)
   if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
   else:fcntl.flock(f,fcntl.LOCK_UN)
