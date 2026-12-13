"""Selected r396 inference only; all estimates come from the current Noisy job."""
from pathlib import Path
import json,hashlib,io,gc
import numpy as np,soundfile as sf,torch
from runner38365.pipeline import Pipeline as Base
from runner38365.correctors import NativeGuidedCorrector
from runner38365.models import load_reference_model
from runner38365.io import atomic
from .math import native_exact,transfer
from .protected import features,signed_render,head_mix
from .ridge import apply as ridge_apply
from .pcm import nearest
ROOT=Path(__file__).resolve().parents[1];ASSETS=ROOT/'assets383904'
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest():
 q=json.loads((ASSETS/'manifest.json').read_text());assert q['candidate']=='r396_src1_t10'
 for a in list(q['weights'].values())+[q['calibrator']]:
  p=ASSETS/a['path']
  if not p.is_file() or digest(p)!=a['sha256']:raise RuntimeError('Missing/incomplete selected asset; run git lfs pull: '+str(p))
 return q
def pcm(y):
 stream=io.BytesIO();sf.write(stream,np.clip(y,-.999969,.999969),16000,format='WAV',subtype='PCM_16');stream.seek(0);return sf.read(stream)[0]
def enhance_job(job,device='cpu',destination=None):
 job=Path(job);cfg=manifest();torch.set_num_threads(2);rows=json.loads((job/'input_manifest.json').read_text());names=[c['name'] for r in rows for c in r['chunks'] if not c.get('silent',False)];assert len(set(names))==len(names)
 parent=job/'selected38365';assert (parent/'final38365/inference_complete.json').exists() or not names
 root=Path(destination) if destination else job/'selected383904';root.mkdir(parents=True,exist_ok=True);out=root/'final383904';out.mkdir(exist_ok=True)
 sources=[Path(__file__),*[Path(__file__).with_name(s) for s in ['math.py','protected.py','ridge.py','confidence.py','pcm.py']],ASSETS/'manifest.json'];signature={'sources':{p.name:digest(p) for p in sources},'inputs':{n:digest(job/'dataset/validation/noisy'/n) for n in names},'device':device};state=root/'configuration.json'
 if state.exists():
  if json.loads(state.read_text())!=signature:raise RuntimeError('Selected recipe, input or backend changed; use a fresh work directory')
 else:atomic(state,signature)
 marker=out/'inference_complete.json'
 if marker.exists():
  assert {p.name for p in out.glob('*.wav')}==set(names);return out
 weight=lambda k:ASSETS/cfg['weights'][k]['path']
 native=root/'native';native.mkdir(exist_ok=True)
 for key in ['native_209','native_241','native_301']:
  needed=[n for n in names if not (native/(key+'_'+Path(n).stem+'.npy')).exists()]
  if not needed:continue
  model=load_reference_model(weight(key),device=device)
  with torch.inference_mode():
   for i,n in enumerate(needed):
    x,s=sf.read(job/'dataset/validation/noisy'/n,dtype='float32');assert s==16000 and x.shape==(48000,);y=native_exact(model,torch.from_numpy(x)[None].to(device))[0].cpu().numpy().astype(float);assert np.isfinite(y).all();p=native/(key+'_'+Path(n).stem+'.npy');tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:np.save(f,y,allow_pickle=False)
    tmp.replace(p)
    if (i+1)%4==0:print(json.dumps({'selected_native':key,'files':i+1,'total':len(needed)}),flush=True)
  del model;gc.collect()
  if device=='xpu':torch.xpu.empty_cache()
  elif device=='cuda':torch.cuda.empty_cache()
 heads={}
 for k in ['head_a','head_b','head_h']:
  w=torch.load(weight(k),map_location='cpu',weights_only=True);assert not w['provided_course_Clean_used'];head=NativeGuidedCorrector().eval().requires_grad_(False);head.load_state_dict(w['model']);heads[k]=head
 cal=json.loads((ASSETS/cfg['calibrator']['path']).read_text());assert not cal['provided_Clean_used'];rule=cfg['transfer'];fingerprints={}
 with torch.inference_mode():
  for i,n in enumerate(names):
   x,s=sf.read(job/'dataset/validation/noisy'/n,dtype='float32');g,t=sf.read(parent/'general_parent'/n,dtype='float32');old=np.load(parent/'native177'/(Path(n).stem+'.npy'),allow_pickle=False).astype('float32');assert s==t==16000 and x.shape==g.shape==old.shape==(48000,)
   tensor=lambda a:torch.from_numpy(a)[None];raw={k:pcm(v(tensor(x),tensor(g),tensor(old),.25)[0].numpy()) for k,v in heads.items()};ns={k:np.load(native/(k+'_'+Path(n).stem+'.npy'),allow_pickle=False) for k in ['native_209','native_241','native_301']}
   def update(b,new):return pcm(transfer(x.astype(float),b,ns['native_209'],ns[new],rule['native_strength'],rule['whole_strength'],mode=rule['mode'],native_gate=rule['native_gate']))
   a=update(raw['head_a'],'native_241');b=update(raw['head_b'],'native_241');h=update(raw['head_h'],'native_241');c=update(raw['head_a'],'native_301');signed=pcm(signed_render(features(x.astype(float),a,c),cfg['interpolation']['signed_choice']));whole=pcm(head_mix(a,b,h,signed,cfg['interpolation']));y=nearest(ridge_apply(x.astype(float),whole,old.astype(float),cal));assert y.shape==(48000,) and np.isfinite(y).all();sf.write(out/n,y,16000,subtype='PCM_16');fingerprints[n]=digest(job/'dataset/validation/noisy'/n);print(json.dumps({'selected383904_outputs':i+1,'total':len(names)}),flush=True)
 atomic(marker,{'complete':True,'candidate':cfg['candidate'],'files':len(names),'input_files':names,'input_sha256':fingerprints,'reference_audio_read':False,'course_Clean_used':False,'additional_downloads':False});return out
class Pipeline(Base):
 def run(self):
  manifest();super().run();return enhance_job(self.job,self.device)
