"""USEF-TFGridNet with references selected entirely from eligible Noisy outputs.
Native 8 kHz extraction is blended with the baseline's preserved upper band.
No provided Clean, answer implementations or real evaluation labels are read.
"""
import sys
from pathlib import Path
import sys,ast,types,json,time,hashlib,subprocess,argparse,re
R=Path(__file__).resolve().parent;E=R/'external/USEF-TSE';sys.path.insert(0,str(R/'model_env/Lib/site-packages'));sys.path.insert(0,str(E))
import torch,numpy as np,soundfile as sf,onnxruntime as ort
from torch import nn
import torchaudio.compliance.kaldi as kaldi
from scipy.signal import resample_poly,stft,istft
from models.model_USEF_TFGridNet import Tar_Model
from models.local.TFgridnet import TF_gridnet_attentionblock

def references(noisy,files):
 parent=R/'runs/r4_loco_tta';m=json.loads((parent/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False
 cache=R/'noisy_only_cache/usef_references_r5';cache.mkdir(exist_ok=True)
 if (cache/'complete.json').exists():return json.loads((cache/'choices.json').read_text())
 opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
 enc=R/'external/G-MaP-SE/ecapa_models/voxceleb_ECAPA512.onnx';assert hashlib.sha256(enc.read_bytes()).hexdigest()=='f901ae3571912bad4e11e157744cb8b7d77a0b46923b83c410bdbb6c77d69736'
 session=ort.InferenceSession(str(enc),sess_options=opt,providers=['CPUExecutionProvider']);vectors=[];quality=[]
 with torch.inference_mode():
  for f in files:
   x,sr=sf.read(noisy/f.name,dtype='float32');e,esr=sf.read(parent/f.name,dtype='float32');assert sr==esr==16000 and e.shape==x.shape
   gain=np.clip(np.dot(x,e)/(np.dot(e,e)+1e-20),.25,4.);signal=gain*e;quality.append(float(10*np.log10((np.dot(signal,signal)+1e-20)/(np.dot(x-signal,x-signal)+1e-20))))
   t=torch.from_numpy(e[None]);t=t/t.square().mean().clamp_min(1e-12).sqrt()*32768
   feat=kaldi.fbank(t,num_mel_bins=80,frame_length=25,frame_shift=10,dither=0.,sample_frequency=16000,window_type='hamming',use_energy=False);feat-=feat.mean(0)
   v=session.run(None,{session.get_inputs()[0].name:feat[None].numpy()})[0][0];vectors.append(v/(np.linalg.norm(v)+1e-20))
 vectors=np.stack(vectors);similarity=vectors@vectors.T;names=[f.name for f in files];choices={}
 for i,name in enumerate(names):
  match=re.match(r'^(speaker\d+)_utt\d+_seg',name);prefix=match.group(1) if match else None;utt=name.split('_seg')[0]
  pool=[j for j,n in enumerate(names) if j!=i and prefix and n.startswith(prefix+'_') and n.split('_seg')[0]!=utt and similarity[i,j]>=.45]
  method='filename speaker group, different utterance, ECAPA cosine >= .45'
  if not pool:
   pool=[j for j in range(len(names)) if j!=i and similarity[i,j]>=.75];method='ECAPA cosine >= .75'
  if pool:
   pool=sorted(pool,key=lambda j:float(similarity[i,j]),reverse=True)[:5];j=max(pool,key=lambda j:quality[j])
  else:j=i;method='self Noisy-derived estimate fallback'
  choices[name]={'reference':names[j],'cue_source':'r4_loco_tta','method':method,'cosine_similarity':float(similarity[i,j]),'reference_noisy_only_snr_proxy_db_NOT_true_SNR':quality[j]}
 np.savez_compressed(cache/'embeddings_and_noisy_scores.npz',vectors=vectors,names=names,snr_proxy=quality)
 (cache/'choices.json').write_text(json.dumps(choices,indent=2));(cache/'complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'source':'Only Noisy and r4_loco_tta outputs','files':164,'ecapa_sha256':hashlib.sha256(enc.read_bytes()).hexdigest()},indent=2))
 print('Noisy-only references selected',flush=True);return choices

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--benchmark-only',action='store_true');p.add_argument('--cue-mode',choices=['profile','self'],default='profile');a=p.parse_args();assert a.noisy.name=='noisy'
 torch.set_num_threads(4);torch.manual_seed(0);files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
 choices=references(a.noisy,files)
 if a.cue_mode=='self':
  cache=np.load(R/'noisy_only_cache/usef_references_r5/embeddings_and_noisy_scores.npz');q=dict(zip(cache['names'].tolist(),cache['snr_proxy'].tolist()))
  choices={f.name:{'reference':f.name,'cue_source':'r4_loco_tta','method':'same Noisy-derived teacher estimate, no ground truth','cosine_similarity':1.,'reference_noisy_only_snr_proxy_db_NOT_true_SNR':q[f.name]} for f in files}
 tree=ast.parse((E/'utils/feature.py').read_text(encoding='utf-8'));classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ['STFT','iSTFT']]
 scope={'torch':torch,'nn':nn};exec(compile(ast.Module(body=classes,type_ignores=[]),str(E/'utils/feature.py'),'exec'),scope)
 analysis=scope['STFT'](128,64,128);synthesis=scope['iSTFT'](128,64,128)
 model=Tar_Model(analysis,synthesis,TF_gridnet_attentionblock(128,65,4,512),65,256,4,128,1,1,num_layers=6)
 weight=E/'chkpt/usef_wham.pth.tar';safe=[(np._core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct'),np.ndarray,np.dtype,np.dtypes.UInt32DType,np.dtypes.Float64DType]
 with torch.serialization.safe_globals(safe):ck=torch.load(weight,map_location='cpu',weights_only=True,mmap=True)
 state=ck['model_state_dict'];assert all(k.startswith('module.') for k in state);model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True);del state,ck
 model.to('xpu').eval();base='r5_final_merge_envelope100';bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert bm['complete'] and bm['provided_clean_used_in_inference'] is False
 tag='r5_usef_fullband' if a.cue_mode=='profile' else 'r5_usef_self_fullband'
 out=R/('benchmarks/usef_'+a.cue_mode if a.benchmark_only else 'runs/'+tag);out.mkdir(parents=True,exist_ok=True);assert a.benchmark_only or not (out/'inference_complete.json').exists()
 started=time.time();print(json.dumps({'parameters':sum(p.numel() for p in model.parameters()),'native_fs':8000}),flush=True)
 with torch.inference_mode():
  for i,f in enumerate(files[:1] if a.benchmark_only else files):
   x,sr=sf.read(f,dtype='float32');ref,rsr=sf.read(R/'runs/r4_loco_tta'/choices[f.name]['reference'],dtype='float32');b,bsr=sf.read(R/'runs'/base/f.name,dtype='float32');assert sr==rsr==bsr==16000 and x.shape==b.shape
   x8=resample_poly(x,1,2).astype('float32');ref8=resample_poly(ref,1,2).astype('float32');t=torch.from_numpy(x8[None]).to('xpu');q=torch.from_numpy(ref8[None]).to('xpu')
   if i==0:assert float((synthesis(analysis(t)[-1],input_type='complex')-t).abs().max())<1e-6
   y8=model(t,q)[0].cpu().numpy();y8=np.pad(y8,(0,max(0,len(x8)-len(y8))))[:len(x8)]
   anchor=resample_poly(b,1,2);y8*=np.sqrt((np.mean(anchor.astype(np.float64)**2)+1e-20)/(np.mean(y8.astype(np.float64)**2)+1e-20));y=resample_poly(y8,2,1)[:len(x)]
   F,_,B=stft(b,fs=sr,nperseg=512,noverlap=384);Y=stft(y,fs=sr,nperseg=512,noverlap=384)[2]
   u=np.clip((F-3200.)/800.,0.,1.);lo=(.5+.5*np.cos(np.pi*u))[:,None]
   y=istft(lo*Y+(1-lo)*B,fs=sr,nperseg=512,noverlap=384)[1][:len(x)]
   y*=np.sqrt((np.mean(b.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20));y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
   assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/f.name,y,sr,subtype='PCM_16')
   if i==0 or (i+1)%20==0:print(json.dumps({'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
 if not a.benchmark_only:
  (out/'reference_choices.json').write_text(json.dumps(choices,indent=2))
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'parents':[base,'r4_loco_tta'],'source_url':'https://github.com/ZBang/USEF-TSE','source_revision':subprocess.check_output(['git','-C',str(E),'rev-parse','HEAD'],text=True).strip(),'checkpoint_url':'https://huggingface.co/ZBang/USEF-TSE','checkpoint_revision':'6e2bd14dd3a2d4fcb6abd246cce5f91538c08dbf','checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'strict_state_load':True,'native_model_rate':8000,'output_rate':16000,'upper_band_source':base,'transition_hz':[3200,4000],'hard_bandwidth_truncation':False,'reference_selection':'Only Noisy-derived speaker features and Noisy-only SNR proxy; no real metric access','level_reference':'Only Noisy-derived baseline lower-band RMS and fullband RMS','seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
