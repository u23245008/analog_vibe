"""Public speaker-conditioned G-MaP-SE, original Noisy and denoised-cue modes.
The external pretrained GMM tensor is not supplied ground-truth audio.
No provided Clean, course answers or metric functions are accessed here.
"""
import sys
from pathlib import Path
import sys,ast,types,json,time,hashlib,subprocess,argparse
R=Path(__file__).resolve().parent;E=R/'external/G-MaP-SE';sys.path.insert(0,str(R/'model_env/Lib/site-packages'));sys.path.insert(0,str(E))
import torch,numpy as np,soundfile as sf
from torch import nn
from external.zipenhancer.core import mag_pha_stft,mag_pha_istft
class AttrDict(dict):
 __getattr__=dict.__getitem__
 __setattr__=dict.__setitem__
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
 torch.set_num_threads(4);torch.manual_seed(0)
 # Import only the inference utility; do not import plotting/training helpers.
 utree=ast.parse((E/'utils.py').read_text());ufn=next(n for n in utree.body if isinstance(n,ast.ClassDef) and n.name=='LearnableSigmoid2d')
 utils=types.ModuleType('utils');utils.torch=torch;utils.nn=nn;exec(compile(ast.Module(body=[ufn],type_ignores=[]),str(E/'utils.py'),'exec'),utils.__dict__);sys.modules['utils']=utils
 path=E/'models/model_g_map_se.py';tree=ast.parse(path.read_text())
 tree.body=[n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.module in ['pesq','joblib'])]
 core=types.ModuleType('gmap_core');exec(compile(tree,str(path),'exec'),core.__dict__)
 cfg=json.loads((E/'ckpt/config.json').read_text());cfg.update({'ecapa_model_path':str(E/'ecapa_models/voxceleb_ECAPA512.onnx'),'gmm_embed_dir':str(E/'ckpt')});h=AttrDict(cfg)
 ecapa=E/'ecapa_models/voxceleb_ECAPA512.onnx';assert hashlib.sha256(ecapa.read_bytes()).hexdigest()=='f901ae3571912bad4e11e157744cb8b7d77a0b46923b83c410bdbb6c77d69736'
 weight=E/'ckpt/g_best';model=core.MPNet(h);ck=torch.load(weight,map_location='cpu',weights_only=True);model.load_state_dict(ck['generator'],strict=True);del ck;model.to('xpu').eval()
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
 cue_parent='r4_loco_tta';cm=json.loads((R/'runs'/cue_parent/'inference_complete.json').read_text());assert cm['complete'] and cm['provided_clean_used_in_inference'] is False
 def forward_cue(wav,amp,pha,cue):
  x=model.dense_encoder(torch.stack((amp,pha),dim=-1).permute(0,3,2,1))
  spk=model.ecapa_extractor(cue);x=model.gated_fusion(x,model.instantiation_module(spk))
  for block in model.TSTransformer:x=block(x)
  return amp*model.mask_decoder(x),model.phase_decoder(x)
 for mode in ['native','denoised_cue']:
  out=R/'runs'/f'r5_gmap_{mode}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();started=time.time();parity=None
  with torch.inference_mode():
   for i,f in enumerate(files):
    x,sr=sf.read(f,dtype='float32');assert sr==16000 and x.ndim==1
    t=torch.from_numpy(x[None]).to('xpu');norm=(len(x)/t.square().sum().clamp_min(1e-12)).sqrt();t=t*norm
    amp,pha,_=mag_pha_stft(t,400,100,400,compress_factor=.3)
    if mode=='native':
     pred=model(t,amp,pha);mag,phase=pred[0],pred[1]
     if i==0:
      m,p=forward_cue(t,amp,pha,t);parity=max(float((m-mag).abs().max()),float((p-phase).abs().max()));assert parity<1e-5
    else:
     ref,rsr=sf.read(R/'runs'/cue_parent/f.name,dtype='float32');assert rsr==sr and ref.shape==x.shape
     cue=torch.from_numpy(ref[None]).to('xpu');cue=cue/(cue.square().mean().clamp_min(1e-12).sqrt());mag,phase=forward_cue(t,amp,pha,cue)
    y=(mag_pha_istft(mag,phase,400,100,400,compress_factor=.3)/norm)[0].cpu().numpy();y=np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)]
    y*=min(1.,.999/max(float(np.abs(y).max()),1e-12));assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/f.name,y,sr,subtype='PCM_16')
    if i==0 or (i+1)%20==0:print(json.dumps({'mode':mode,'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'parents':[cue_parent] if mode=='denoised_cue' else [],'source_url':'https://github.com/Hello3orld/G-MaP-SE','source_revision':subprocess.check_output(['git','-C',str(E),'rev-parse','HEAD'],text=True).strip(),'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'external_pretrained_prior_sha256':hashlib.sha256((E/'ckpt/clean_gmm_mu_k.pt').read_bytes()).hexdigest(),'external_pretrained_prior_is_not_provided_clean_audio':True,'ecapa_sha256':hashlib.sha256(ecapa.read_bytes()).hexdigest(),'ecapa_revision':'89426e111abc9ffcc40279baf808e087693c6e9b','strict_state_load':True,'mode':mode,'manual_noisy_cue_vs_native_forward_max_error':parity,'unused_training_metric_imports_removed':True,'input_normalization':'Official Noisy unit RMS, native inverse scaling','seconds':time.time()-started},indent=2));print('COMPLETE '+out.name,flush=True)
if __name__=='__main__':main()
