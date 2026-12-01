"""Prevent concurrent writes and mixed-version resumes of inference jobs."""
import atexit,hashlib,json,os
from pathlib import Path
from .port import SOURCE,STAGES
from .precision import supports_bf16

def acquire(job):
    handle=(job/'runner.lock').open('a+b')
    if handle.tell()==0:handle.write(b'0');handle.flush()
    handle.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        handle.close();raise RuntimeError('Another inference process is using this work directory')
    atexit.register(handle.close)
    return handle

def configuration(device):
    import torch,numpy,scipy,soundfile
    root=Path(__file__).resolve().parents[1]
    paths=[root.parent/'main.py',root/'denoise_38005.py',*sorted((root/'runner38005').glob('*.py')),
           *[SOURCE/(n+'.py') for n in STAGES],root/'assets38005/manifest.json',root/'artifacts/runner38005_bank.json']
    hashes={p.relative_to(root.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    versions={'torch':torch.__version__,'numpy':numpy.__version__,'scipy':scipy.__version__,'soundfile':soundfile.__version__}
    value={'recipe':'r99_native_ceiling150','device':device,'precision_policy':'bf16' if supports_bf16(device) else 'fp32','source_hashes':hashes,'versions':versions}
    value['fingerprint']=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    return value

def check_configuration(job,device,resume):
    current=configuration(device);path=job/'runner_configuration.json'
    if resume:
        if not path.exists() or json.loads(path.read_text())['fingerprint']!=current['fingerprint']:
            raise RuntimeError('Code, assets, device or package versions differ; use a new work directory')
    else:path.write_text(json.dumps(current,indent=2))
    return current
