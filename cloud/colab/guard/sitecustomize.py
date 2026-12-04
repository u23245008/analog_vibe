"""Inference subprocess guard. The separate numerical scorer does not load this."""
import atexit, importlib.abc, json, os, sys
from pathlib import Path
counts={"audio_opens":0,"denied":0}
def check(path):
    if not isinstance(path,(str,bytes,os.PathLike)): return
    value=os.fsdecode(path).replace("\\","/").lower()
    if "clean" in value.split("/") or (value.endswith((".wav",".flac")) and Path(value).stem.endswith("_clean")):
        counts["denied"]+=1
        raise PermissionError("Clean/reference audio is forbidden during inference.")
def audit(event,args):
    if event=="open": check(args[0])
sys.addaudithook(audit)
class NoReferenceMetrics(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split(".")[0] in {"pesq","pypesq"}:
            counts["denied"]+=1
            raise PermissionError("Reference metrics belong in the separate scorer.")
sys.meta_path.insert(0,NoReferenceMetrics())
import soundfile as sf
original=sf.SoundFile
class GuardedSoundFile(original):
    def __init__(self,file,*args,**kwargs):
        check(file);counts["audio_opens"]+=1
        super().__init__(file,*args,**kwargs)
sf.SoundFile=GuardedSoundFile
os.environ["ANALOG_NOISY_ONLY_GUARD"]="1"
@atexit.register
def report():
    if folder:=os.environ.get("ANALOG_GUARD_LOG"):
        dest=Path(folder);dest.mkdir(parents=True,exist_ok=True)
        (dest/(str(os.getpid())+".json")).write_text(json.dumps({"pid":os.getpid(),**counts}))
