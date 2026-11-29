"""Public checkpoints, Noisy-only inference. No dataset CSV/reference access."""
import sys
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'model_env/Lib/site-packages'))
import argparse,json,time,hashlib
from types import SimpleNamespace
import numpy as np
import soundfile as sf
import torch

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--model',choices=['zip','moss','mp','frcrn','moss48','semamba'],required=True);p.add_argument('--device',default='xpu');p.add_argument('--limit',type=int,default=0);p.add_argument('--variant',choices=['normal','polarity','shift50','reverse','context250'],default='normal');p.add_argument('--derived',action='store_true');p.add_argument('--output-name');p.add_argument('--mp-layout',choices=['original','attn_bf','gru_bf','both_bf'],default='original');a=p.parse_args()
 if a.derived:
  assert a.output_name and a.noisy.resolve().is_relative_to(ROOT/'runs')
  parent_meta=json.loads((a.noisy/'inference_complete.json').read_text());assert parent_meta['complete'] and parent_meta['provided_clean_used_in_inference'] is False
 else:assert a.noisy.name=='noisy'
 torch.set_num_threads(4);torch.manual_seed(0)
 assert a.mp_layout=='original' or a.model=='mp'
 name=a.output_name or ('mp_vb'+('' if a.variant=='normal' else '_'+a.variant)+('' if a.mp_layout=='original' else '_'+a.mp_layout));assert name and Path(name).name==name
 device=torch.device(a.device);outdir=ROOT/'runs'/name;outdir.mkdir(parents=True,exist_ok=True)
 assert outdir.resolve()!=a.noisy.resolve()
 if a.model=='zip':
  from external.zipenhancer.core import ZipEnhancer,AttrDict,mag_pha_stft,mag_pha_istft
  folder=ROOT/'external/checkpoints/ZipEnhancer_16K';weight=folder/'pytorch_model.bin'
  assert sha(weight)=='b18896915e27a821585584221d0c0820f35e12145315ae3f1e73ccd5a68d195f'
  conf=json.loads((folder/'configuration.json').read_text())['model'];model=ZipEnhancer(AttrDict(conf))
  ck=torch.load(weight,map_location='cpu',weights_only=True)
  if 'generator' in ck:state=ck['generator']
  elif 'state_dict' in ck:state={k.removeprefix('model.'):v for k,v in ck['state_dict'].items()}
  else:state=ck
  model.load_state_dict(state,strict=True)
  def decode(x):
   y=torch.from_numpy(x[None]).to(device);norm=(y.shape[-1]/y.square().sum().clamp_min(1e-12)).sqrt();y=y*norm
   mag,pha,_=mag_pha_stft(y,400,100,400,compress_factor=.3)
   pred=model(mag,pha);z=mag_pha_istft(pred[0],pred[1],400,100,400,compress_factor=.3)/norm
   return z[0].cpu().numpy()
 elif a.model=='semamba':
  import yaml
  from external.SEMamba.models.generator import SEMamba
  from external.SEMamba.models.portable_mamba import verify_scan
  from external.SEMamba.models.stfts import mag_phase_stft as mag_pha_stft,mag_phase_istft as mag_pha_istft
  print(json.dumps({'portable_scan_max_error':verify_scan()}),flush=True)
  folder=ROOT/'external/SEMamba/ckpts';cfg=yaml.safe_load((folder/'config.yaml').read_text());model=SEMamba(cfg);weight=folder/'vd.pth'
  ck=torch.load(weight,map_location='cpu',weights_only=True);model.load_state_dict(ck['generator'],strict=True)
  def decode(x):
   y=torch.from_numpy(x[None]).to(device);norm=(y.shape[-1]/y.square().sum().clamp_min(1e-12)).sqrt();y=y*norm
   mag,pha,_=mag_pha_stft(y,400,100,400,compress_factor=.3);pred=model(mag,pha)
   z=mag_pha_istft(pred[0],pred[1],400,100,400,compress_factor=.3)/norm
   return z[0].cpu().numpy()
 elif a.model=='mp':
  sys.path.insert(0,str(ROOT/'external/MP-SENet'))
  from models.model import MPNet
  from external.zipenhancer.core import mag_pha_stft,mag_pha_istft
  folder=ROOT/'external/checkpoints/MP-SENet-VB';conf=SimpleNamespace(**json.loads((folder/'config.json').read_text()))
  model=MPNet(conf);weight=folder/'g_best_vb';ck=torch.load(weight,map_location='cpu',weights_only=True)
  model.load_state_dict(ck['generator'],strict=True)
  for layer in model.modules():
   if isinstance(layer,torch.nn.MultiheadAttention) and a.mp_layout in ['attn_bf','both_bf']:layer.batch_first=True
   if isinstance(layer,torch.nn.GRU) and a.mp_layout in ['gru_bf','both_bf']:layer.batch_first=True
  def decode(x):
   y=torch.from_numpy(x[None]).to(device);norm=(y.shape[-1]/y.square().sum().clamp_min(1e-12)).sqrt();y=y*norm
   mag,pha,_=mag_pha_stft(y,conf.n_fft,conf.hop_size,conf.win_size,compress_factor=conf.compress_factor)
   pred=model(mag,pha);z=mag_pha_istft(pred[0],pred[1],conf.n_fft,conf.hop_size,conf.win_size,compress_factor=conf.compress_factor)/norm
   return z[0].cpu().numpy()
 elif a.model in ['frcrn','moss48']:
  sys.path.insert(0,str(ROOT/'external/ClearerVoice-Studio/clearvoice'))
  if a.model=='frcrn':
   from clearvoice.models.frcrn_se.frcrn import FRCRN_SE_16K
   from clearvoice.utils.decode_batch import decode_one_audio_frcrn_se_16k as decoder
   conf=SimpleNamespace(sampling_rate=16000,win_len=640,win_inc=320,fft_len=640,win_type='hanning',decode_window=1.,one_time_decode_length=120.,mode='inference')
   model=FRCRN_SE_16K(conf).model;name='FRCRN_SE_16K'
  else:
   from clearvoice.models.mossformer2_se.mossformer2_se_wrapper import MossFormer2_SE_48K
   from clearvoice.utils.decode_batch import decode_one_audio_mossformer2_se_48k as decoder
   from scipy.signal import resample_poly
   conf=SimpleNamespace(sampling_rate=48000,win_len=1920,win_inc=384,fft_len=1920,win_type='hamming',num_mels=60,decode_window=4.,one_time_decode_length=20.,mode='inference')
   model=MossFormer2_SE_48K(conf).model;name='MossFormer2_SE_48K'
  weight=ROOT/'external/checkpoints'/name/'last_best_checkpoint.pt';ck=torch.load(weight,map_location='cpu',weights_only=True)
  state=ck['model'] if 'model' in ck else ck
  model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
  def decode(x):
   if a.model=='moss48':return resample_poly(decoder(model,device,resample_poly(x,3,1)[None],conf)[0],1,3)
   return decoder(model,device,x[None],conf)[0]
 else:
  sys.path.insert(0,str(ROOT/'external/ClearerVoice-Studio/clearvoice'))
  from clearvoice.models.mossformer_gan_se.generator import MossFormerGAN_SE_16K
  from clearvoice.utils.decode_batch import decode_one_audio_mossformergan_se_16k
  conf=SimpleNamespace(sampling_rate=16000,win_len=400,win_inc=100,fft_len=400,win_type='hamming',decode_window=10.,one_time_decode_length=10.,network='MossFormerGAN_SE_16K',mode='inference')
  model=MossFormerGAN_SE_16K(conf).model;weight=ROOT/'external/checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint.pt'
  ck=torch.load(weight,map_location='cpu',weights_only=True)
  model.load_state_dict({k.removeprefix('module.'):v for k,v in ck['model'].items()},strict=True)
  def decode(x):return decode_one_audio_mossformergan_se_16k(model,device,x[None],conf)[0]
 base_decode=decode
 def decode(x):
  if a.variant=='polarity':return -base_decode(-x)
  if a.variant=='reverse':return base_decode(x[::-1].copy())[::-1].copy()
  if a.variant=='shift50':return base_decode(np.pad(x,(50,50),mode='reflect'))[50:50+len(x)]
  if a.variant=='context250':return base_decode(np.pad(x,(4000,4000),mode='reflect'))[4000:4000+len(x)]
  return base_decode(x)
 model.to(device).eval();files=sorted(a.noisy.glob('*.wav'));assert files
 selected=files[:a.limit] if a.limit else files;started=time.time()
 print(json.dumps({'model':a.model,'device':str(device),'parameters':sum(p.numel() for p in model.parameters()),'files':len(selected)}),flush=True)
 with torch.inference_mode():
  for i,path in enumerate(selected):
   x,sr=sf.read(path,dtype='float32');assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
   y=decode(x) if np.max(np.abs(x))>1e-8 else np.zeros_like(x)
   y=np.asarray(y).reshape(-1);y=np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)];assert np.isfinite(y).all()
   sf.write(outdir/path.name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
   if i==0 or (i+1)%10==0 or i+1==len(selected):print(json.dumps({'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
 if not a.limit:
  assert len(selected)==164
  for path in files:
   src=sf.info(path);dst=sf.info(outdir/path.name);assert (src.frames,src.channels,src.samplerate)==(dst.frames,dst.channels,dst.samplerate)
  marker={'complete':True,'provided_clean_used_in_inference':False,'input_files':[p.name for p in files],'model':a.model,'variant':a.variant,'mp_layout':a.mp_layout,'derived_input':a.noisy.name if a.derived else None,'checkpoint_sha256':sha(weight),'device':str(device),'parameters_strictly_loaded':True,'seconds':time.time()-started}
  (outdir/'inference_complete.json').write_text(json.dumps(marker,indent=2))

if __name__=='__main__':main()
