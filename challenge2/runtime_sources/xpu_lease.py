"""One inference process owns XPU at a time; OS releases lease on exit."""
import sys
from pathlib import Path
from contextlib import contextmanager
import os,time
@contextmanager
def exclusive_xpu():
 path=Path(__file__).resolve().parent/'noisy_only_cache/xpu_query.lock';path.parent.mkdir(exist_ok=True);handle=path.open('a+b');handle.seek(0,2)
 if handle.tell()==0:handle.write(b'0');handle.flush()
 import msvcrt
 started=time.time();last=started
 while True:
  try:handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1);break
  except OSError:
   if time.time()-last>30:print(f'Waiting for XPU inference lease ({os.getpid()})',flush=True);last=time.time()
   time.sleep(1)
 try:yield
 finally:handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1);handle.close()
