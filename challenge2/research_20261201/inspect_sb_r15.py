import sys
from pathlib import Path
import json,hashlib,torch,types,sys
R=Path(__file__).resolve().parent
p=R/'external/checkpoints/SGMSE_SB/SB_VB-DMD_EARS-WHAM_900k.pt'
if not p.exists():
 q=p.with_suffix('.pt.partial');assert q.stat().st_size==1312970335;q.rename(p)
digest=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
unsafe=torch.serialization.get_unsafe_globals_in_checkpoint(p)
print('unsafe',unsafe,flush=True)
assert set(unsafe)=={'sgmse.data_module.SpecsDataModule'}
class SpecsDataModule:pass
SpecsDataModule.__module__='sgmse.data_module'
with torch.serialization.safe_globals([SpecsDataModule]):d=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
h={k:v for k,v in d['hyper_parameters'].items() if isinstance(v,(str,int,float,list,tuple,bool,type(None)))}
print(json.dumps({'keys':list(d),'hparams':h,'state_first':list(d['state_dict'])[:8],'ema_keys':list(d.get('ema',{}))},default=str),flush=True)
(p.parent/'source.json').write_text(json.dumps({'url':'https://www2.informatik.uni-hamburg.de/sp/audio/publications/lipdiffuser/checkpoints/SB_VB-DMD_EARS-WHAM_900k.pt','sha256':digest,'bytes':p.stat().st_size,'public_code_revision':'1961cf4483e37df1bb92ccf0eb8b28bf6f44cb0e','provided_clean_used':False,'external_audio_downloaded':False,'load':'weights_only=True; data class allowlisted as inert placeholder, never instantiated'},indent=2))
(p.parent/'loaded_metadata.json').write_text(json.dumps({'keys':list(d),'hparams':h,'ema_keys':list(d.get('ema',{})),'unsafe_globals':unsafe},indent=2,default=str))
