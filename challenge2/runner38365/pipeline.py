"""The selected 3.8365 path only, always deriving estimates from current Noisy."""
from pathlib import Path
import json,shutil,os,zipfile,gc
import numpy as np,soundfile as sf,torch
from runner38005.pipeline import Pipeline as Base
from runner38005.port import policy
from .io import sha,atomic
ROOT=Path(__file__).resolve().parents[1];ASSETS=ROOT/'assets38365'
def prepare_assets():
 m=json.loads((ASSETS/'manifest.json').read_text())
 for q in m['weights'].values():
  p=ASSETS/q['path']
  if not p.is_file() or sha(p)!=q['sha256']:raise RuntimeError('Missing/incomplete selected model weight; run git lfs pull: '+str(p))
 q=m['noisy_teacher_archive'];archive=ASSETS/q['path'];assert sha(archive)==q['sha256'];dest=ROOT/'.runtime38365/teacher'
 marker=dest/'archive_complete.json'
 if not marker.exists() or json.loads(marker.read_text()).get('sha256')!=q['sha256']:
  dest.mkdir(parents=True,exist_ok=True)
  with zipfile.ZipFile(archive) as z:
   for name in z.namelist():assert (dest/name).resolve().is_relative_to(dest.resolve())
   z.extractall(dest)
  teacher=json.loads((dest/'teacher_manifest.json').read_text());assert all((dest/'pseudo_speech'/n).is_file() for n in teacher['selected_files']);atomic(marker,{'complete':True,'sha256':q['sha256']})
 return m
def snapshot(source,dest):
 marker=dest/'prefix_complete.json'
 if marker.exists():return
 if dest.exists():raise RuntimeError('Interrupted prefix snapshot; select a new work directory: '+str(dest))
 dest.mkdir(parents=True)
 for p in source.rglob('*'):
  rel=p.relative_to(source)
  if not p.is_file() or any(x in {'__pycache__','.git','selected38365'} for x in rel.parts) or p.suffix in {'.log','.lock','.pyc','.nbc','.nbi'}:continue
  target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True)
  if p.suffix.lower() in {'.wav','.pt','.pth','.ckpt','.onnx'}:
   try:os.link(p,target)
   except OSError:shutil.copyfile(p,target)
  else:shutil.copyfile(p,target)
 policy(dest);atomic(marker,{'complete':True,'fresh_current_input_prefix_only':True})
class Pipeline(Base):
 def __init__(self,job,device):
  super().__init__(job,device);self.late=job.parent/(job.name+'_late38365')
 def stage(self,script,*args,**kwargs):
  result=super().stage(script,*args,**kwargs)
  if script=='conditioned_grid_r73':snapshot(self.job,self.late)
  return result
 def run(self):
  manifest=prepare_assets();base=super().run();late=self.late;ck=ASSETS/manifest['weights']['r114']['path'];candidate=late/'selected_late_weights.pt';target=late/'external/checkpoints/gap-urgenet/Predictor.pt';public=ASSETS/manifest['weights']['public']['path']
  if not candidate.exists():
   q=torch.load(public,map_location='cpu',weights_only=True,mmap=True);n=torch.load(ck,map_location='cpu',weights_only=True);assert not n['provided_course_clean_used'];torch.save({'cfg':q['cfg'],'model':n['model'],'provided_course_clean_used':False},candidate);del q,n;gc.collect()
  class Late(Base):
   def stage(self,script,*args,**kwargs):
    selected=script=='infer_blue_r17' and bool(set(map(str,args))&{'r82_diverse_public','r94_ggvoice_public'})
    if not selected:return super().stage(script,*args,**kwargs)
    temp=target.with_suffix('.selected.tmp');shutil.copyfile(candidate,temp);temp.replace(target)
    try:return super().stage(script,*args,**kwargs)
    finally:shutil.copyfile(public,temp);temp.replace(target)
  late_result=Late(late,self.device).run()
  from . import chain,models
  models.DEVICE=chain.DEVICE=self.device;chain.J=self.job;chain.P=self.job/'selected38365';chain.I=chain.P/'intermediate';chain.P.mkdir(exist_ok=True);chain.I.mkdir(exist_ok=True)
  for source,label in [(base,'frozen_main_fresh'),(late_result,'late_fresh')]:
   folder=chain.P/label;folder.mkdir(exist_ok=True)
   for name in self.names:
    if not (folder/name).exists():shutil.copyfile(source/name,folder/name)
  chain.run()
  result=chain.P/'final38365'
  if chain.done(result):return result
  native=chain.P/'native177';native.mkdir(exist_ok=True)
  if not (native/'complete.json').exists():
   model=models.load_reference_model(chain.weight('native177'),device=self.device);torch.set_num_threads(2)
   with torch.inference_mode():
    for i,name in enumerate(self.names):
     path=native/(Path(name).stem+'.npy')
     if not path.exists():np.save(path,model(torch.tensor(chain.read(self.noisy/name,'float32'))[None].to(self.device),None)[0].cpu().numpy(),allow_pickle=False)
     if (i+1)%16==0:print(json.dumps({'selected_native177_outputs':i+1,'total':len(self.names)}),flush=True)
   del model;models.empty_cache();atomic(native/'complete.json',{'complete':True,'input_files':self.names,'provided_Clean_used':False})
  general=chain.P/'general_parent'
  if not chain.done(general):
   for name in self.names:
    b=chain.read(chain.P/'B_38331'/name);old=np.load(chain.P/'fresh_native_arrays'/('new_native_'+Path(name).stem+'.npy'),allow_pickle=False).astype(float);n=np.load(native/(Path(name).stem+'.npy'),allow_pickle=False).astype(float);chain.write(general,name,np.clip(chain.variants(b,old,n,['ratio50'])['ratio50'],-.999969,.999969))
   chain.meta(general,self.names,global_recipe='ratio50')
  # This final corrector originally ran on CPU, retained for reproducibility.
  model=chain.NativeGuidedCorrector().eval();q=torch.load(chain.weight('guide183'),map_location='cpu',weights_only=True);assert not q['provided_course_Clean_used'];model.load_state_dict(q['model']);torch.set_num_threads(2)
  with torch.inference_mode():
   for name in self.names:
    x=chain.read(self.noisy/name,'float32');b=chain.read(general/name,'float32');n=np.load(native/(Path(name).stem+'.npy'),allow_pickle=False).astype('float32');y=model(*[torch.tensor(v)[None] for v in [x,b,n]],.25)[0].numpy();chain.write(result,name,np.clip(y,-.999969,.999969))
  chain.meta(result,self.names,candidate='r185_step08192_native_general_s25',global_strength=.25);return result
