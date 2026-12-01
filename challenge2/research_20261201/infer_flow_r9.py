"""Independent Noisy-only runner for the public URGENT 2026 BSRNN-Flow.
Public backbone AST is unmodified. ESPnet GN/STFT and Euler operations are
implemented with the identical pinned PyTorch primitives; no training imports.
"""
import sys
from pathlib import Path
import sys,ast,argparse,json,time,hashlib
R=Path(__file__).resolve().parent;E=R/'external/urgent2026_flow'
sys.path[:0]=[str(R/'model_env/Lib/site-packages'),str(E)]
import torch,numpy as np,soundfile as sf
from itertools import accumulate
from baseline_code.config import Config

def load_model():
 def choose_norm(kind,channels):
  assert kind=='GN';return torch.nn.GroupNorm(1,channels)
 def choose_norm1d(kind,channels):
  assert kind=='GN';return torch.nn.GroupNorm(1,channels,eps=1e-8)
 source=E/'baseline_code/models/bsrnn_flowse.py';tree=ast.parse(source.read_text(encoding='utf-8'));selected={'BandSplit','GaussianFourierProjection','GradDecoder','BSRNN'};tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in selected];assert len(tree.body)==4
 scope={'torch':torch,'nn':torch.nn,'accumulate':accumulate,'choose_norm':choose_norm,'choose_norm1d':choose_norm1d};exec(compile(tree,str(source),'exec'),scope)
 weight=R/'external/checkpoints/BSRNN_Flow2026/flow_bsrnn.ckpt'
 with torch.serialization.safe_globals([Config]):ck=torch.load(weight,map_location='cpu',weights_only=True,mmap=True)
 cfg=ck['hyper_parameters']['cfg'];model=scope['BSRNN'](input_dim=cfg.n_fft//2+1,num_channel=cfg.bsrnn_hidden,num_layer=cfg.num_layer,target_fs=48000,causal=False)
 assert all(k.startswith('dnn.') for k in ck['state_dict']);model.load_state_dict({k[4:]:v for k,v in ck['state_dict'].items()},strict=True)
 params=list(model.parameters());shadow=ck['ema']['shadow_params'];assert len(params)==len(shadow)
 with torch.no_grad():
  for p,v in zip(params,shadow):assert p.shape==v.shape;p.copy_(v)
 del ck,params,shadow;model.requires_grad_(False);return model,cfg

def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='xpu',choices=['xpu','cpu']);p.add_argument('--int8',action='store_true');p.add_argument('--steps',type=int,default=15);p.add_argument('--amp',action='store_true');p.add_argument('--benchmark',action='store_true');p.add_argument('--tag',default='r9_flow15');a=p.parse_args();assert 2<=a.steps<=30 and Path(a.tag).name==a.tag
 torch.set_num_threads(2 if a.device=='cpu' else 4);model,cfg=load_model();model.to(a.device).eval();model.current_fs=16000
 if a.int8:
  assert a.device=='cpu' and not a.amp
  from torch.ao.quantization import quantize_dynamic
  model=quantize_dynamic(model,{torch.nn.LSTM,torch.nn.Linear},dtype=torch.qint8,inplace=True)
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';names=sorted(f.name for f in data.glob('*.wav'));assert len(names)==164
 out=R/'runs'/a.tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();start=time.time();base='r6_band_50_25_10';nfft=cfg.n_fft*16000//48000;hop=cfg.hop_length*16000//48000;window=torch.hann_window(nfft,device=a.device);proof={}
 print(json.dumps({'candidate':a.tag,'parameters':sum(p.numel() for p in model.parameters()),'steps':a.steps,'amp':a.amp,'nfft':nfft,'hop':hop}),flush=True)
 with torch.inference_mode():
  for i,n in enumerate(names[:1] if a.benchmark else names):
   x,sr=sf.read(data/n,dtype='float32');b,bsr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,)
   tensor=torch.from_numpy(x[None]).to(a.device);Z=torch.stft(tensor,nfft,hop_length=hop,window=window,return_complex=True);Y=(Z.abs()**cfg.spec_abs_exponent*torch.exp(1j*Z.angle())*cfg.spec_factor).unsqueeze(1)
   if i==0:
    z0=Y.squeeze(1)/cfg.spec_factor;z0=z0.abs()**(1/cfg.spec_abs_exponent)*torch.exp(1j*z0.angle());x0=torch.istft(z0,nfft,hop_length=hop,window=window,length=len(x));error=float(abs(x0-tensor).max());assert error<1e-5;proof['Noisy_stft_roundtrip_max_error']=error
   seed=int.from_bytes(hashlib.sha256(n.encode()).digest()[:4],'little');torch.manual_seed(seed);state=Y+torch.randn_like(Y)*cfg.sigma_max;times=torch.linspace(cfg.T_rev,cfg.t_eps,a.steps,device=a.device)
   for k,t in enumerate(times):
    dt=t-times[k+1] if k+1<len(times) else t;condition=torch.ones(1,device=a.device)*t
    with torch.autocast(a.device,dtype=torch.float16,enabled=a.amp):vf=-model(torch.cat([state,Y],dim=1),condition)
    state=state-dt*vf.to(torch.complex64)
    if a.benchmark:print(json.dumps({'step':k+1,'seconds':time.time()-start}),flush=True)
   z=state.squeeze(1)/cfg.spec_factor;z=z.abs()**(1/cfg.spec_abs_exponent)*torch.exp(1j*z.angle());y=torch.istft(z,nfft,hop_length=hop,window=window,length=len(x))[0].cpu().numpy();assert y.shape==x.shape and np.isfinite(y).all()
   y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,sr,subtype='PCM_16');print(json.dumps({'candidate':a.tag,'done':i+1,'seconds':time.time()-start}),flush=True)
 meta={'complete':not a.benchmark,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'parents_use':'Noisy-derived RMS only','model':'Public URGENT 2026 BSRNN-Flow','checkpoint_source':json.loads((R/'external/checkpoints/BSRNN_Flow2026/source.json').read_text()),'source_url':'https://github.com/urgent-challenge/urgent2026_challenge_track1','strict_state_load_before_optional_quantization':True,'EMA_restored':True,'steps':a.steps,'solver':'Official Euler timesteps and final step to zero','amp_float16':a.amp,'dynamic_int8_lstm_linear':a.int8,'device':a.device,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'seconds':time.time()-start,'proof':proof,'portability':'Public backbone classes; GN eps 1e-5 for 2D, 1e-8 for 1D; equivalent STFT primitives; optional CPU dynamic int8'}
 (out/('benchmark.json' if a.benchmark else 'inference_complete.json')).write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()


