import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Generate pseudo sources ONLY from supplied Train/Noisy and external models.
These are model estimates, never supplied Clean or a supplied answer program.
RemixIT inspiration: Tzinis et al., 2022, https://arxiv.org/abs/2202.08862 .
"""
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'model_env/Lib/site-packages'));sys.path.insert(0,str(R/'external/MP-SENet'));sys.path.insert(0,str(R/'external/ClearerVoice-Studio/clearvoice'))
import argparse,json,hashlib,time
from types import SimpleNamespace
import numpy as np
import soundfile as sf
import torch
from scipy.signal import stft,istft,windows
from external.zipenhancer.core import ZipEnhancer,AttrDict,mag_pha_stft,mag_pha_istft
from models.model import MPNet
from clearvoice.models.mossformer_gan_se.generator import MossFormerGAN_SE_16K
from clearvoice.utils.decode_batch import decode_one_audio_mossformergan_se_16k

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--count',type=int,default=192);a=p.parse_args()
 assert a.noisy.name=='noisy' and a.noisy.parent.name=='train'
 torch.manual_seed(23);torch.set_num_threads(4);device=torch.device('xpu')
 files=sorted(a.noisy.glob('*.wav'),key=lambda p:hashlib.sha256(('seed23/'+p.name).encode()).hexdigest())[:a.count];assert len(files)==a.count
 root=R/'noisy_selftrain';root.mkdir(exist_ok=True);out=root/'pseudo_sources';out.mkdir(exist_ok=True)
 manifest={'provided_clean_used':False,'input_root':str(a.noisy.resolve()),'input_files':[p.name for p in files],'teacher':'fixed external ZipEnhancer .25 + MossFormerGAN .25 + MP-SENet DNS .5, spectral RMS ensemble, mild .25 PCS','targets':'Model-estimated pseudo speech only; residual = Noisy - pseudo speech. Not supplied reference audio.','training_data_selection':'first 192 sorted by SHA256(seed23/filename), selected before any adaptation evaluation','validation_clean_used':False,'completed':False}
 (root/'teacher_manifest.json').write_text(json.dumps(manifest,indent=2))
 zp=R/'external/checkpoints/ZipEnhancer_16K';zipmodel=ZipEnhancer(AttrDict(json.loads((zp/'configuration.json').read_text())['model']));ck=torch.load(zp/'pytorch_model.bin',map_location='cpu',weights_only=True);zipmodel.load_state_dict(ck['generator'] if 'generator' in ck else {k.removeprefix('model.'):v for k,v in ck['state_dict'].items()},strict=True)
 mpconf=SimpleNamespace(**json.loads((R/'external/MP-SENet/best_ckpt/config.json').read_text()));mp=MPNet(mpconf);mp.load_state_dict(torch.load(R/'external/MP-SENet/best_ckpt/g_best_dns',map_location='cpu',weights_only=True)['generator'],strict=True)
 mossconf=SimpleNamespace(sampling_rate=16000,win_len=400,win_inc=100,fft_len=400,win_type='hamming',decode_window=10.,one_time_decode_length=10.,network='MossFormerGAN_SE_16K',mode='inference');moss=MossFormerGAN_SE_16K(mossconf).model;ck=torch.load(R/'external/checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint.pt',map_location='cpu',weights_only=True);moss.load_state_dict({k.removeprefix('module.'):v for k,v in ck['model'].items()},strict=True)
 for model in [zipmodel,mp,moss]:model.to(device).eval()
 def decode(model,x):
  t=torch.from_numpy(x[None]).to(device);norm=(t.shape[-1]/t.square().sum().clamp_min(1e-12)).sqrt();m,ph,_=mag_pha_stft(t*norm,400,100,400,compress_factor=.3);prediction=model(m,ph);return (mag_pha_istft(prediction[0],prediction[1],400,100,400,compress_factor=.3)/norm)[0].cpu().numpy()[:len(x)]
 window=windows.hamming(400);scale=window.sum();pcs=np.ones(201)
 for lo,hi,value in [(3,5,1.070175439),(5,8,1.182456140),(8,10,1.287719298),(10,110,1.4),(110,130,1.322807018),(130,160,1.238596491),(160,190,1.161403509),(190,201,1.077192982)]:pcs[lo:hi]=value
 start=time.time()
 with torch.inference_mode():
  for i,path in enumerate(files):
   target=out/(path.stem+'.npz')
   if not target.exists():
    x,sr=sf.read(path,dtype='float32');assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
    estimates=[decode(zipmodel,x),decode_one_audio_mossformergan_se_16k(moss,device,x[None],mossconf)[0][:len(x)],decode(mp,x)];specs=[stft(y,fs=16000,nperseg=400,noverlap=300)[2] for y in estimates];w=[.25,.25,.5];c=sum(v*z for v,z in zip(w,specs));mag=np.sqrt(sum(v*np.abs(z)**2 for v,z in zip(w,specs)));_,s=istft(mag*np.exp(1j*np.angle(c)),fs=16000,nperseg=400,noverlap=300);s=s[:len(x)]
    _,_,S=stft(s,fs=16000,window=window,nperseg=400,noverlap=300);S*=scale;magnitude=np.expm1(np.log1p(np.abs(S))*(1+.25*(pcs[:,None]-1)));_,speech=istft(magnitude*np.exp(1j*np.angle(S))/scale,fs=16000,window=window,nperseg=400,noverlap=300);speech=speech[:len(x)];speech*=np.sqrt((np.dot(s,s)+1e-15)/(np.dot(speech,speech)+1e-15));speech*=min(1.,.999/max(float(np.max(np.abs(speech))),1e-10));speech=speech.astype(np.float32)
    assert speech.shape==x.shape and np.isfinite(speech).all();np.savez_compressed(target,pseudo_speech=speech,pseudo_noise=(x-speech).astype(np.float32))
   if i==0 or (i+1)%16==0:print(json.dumps({'teacher_files':i+1,'total':len(files),'seconds':time.time()-start}),flush=True)
 manifest['completed']=True;manifest['seconds']=time.time()-start;(root/'teacher_manifest.json').write_text(json.dumps(manifest,indent=2));print('Train-Noisy-only teacher generation complete',flush=True)
if __name__=='__main__':main()
