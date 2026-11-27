"""Selected 3.3556 candidate. No Clean, dataset CSV, or evaluation reads."""
from pathlib import Path
import argparse, hashlib, io, json, math, sys, time
from types import SimpleNamespace
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft, windows, resample_poly
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'external/MP-SENet'))
sys.path.insert(0,str(ROOT/'external/ClearerVoice-Studio/clearvoice'))

def pcm_stage(x):
    """Preserve the original experiments' PCM-16 intermediate rounding."""
    stream=io.BytesIO()
    sf.write(stream,np.clip(x,-1,1-1/32768),16000,format='WAV',subtype='PCM_16')
    stream.seek(0)
    return sf.read(stream,dtype='float32')[0]

def weighted_stage(waves,weights,power=None):
    w=np.asarray(weights,dtype=float)
    if power is None:return pcm_stage(sum(v*x for v,x in zip(w,waves)))
    spectra=[stft(x,fs=16000,nperseg=400,noverlap=300)[2] for x in waves]
    c=sum(v*z for v,z in zip(w,spectra))
    mag=sum(v*np.abs(z)**power for v,z in zip(w,spectra))**(1/power)
    _,y=istft(mag*np.exp(1j*np.angle(c)),fs=16000,nperseg=400,noverlap=300)
    return pcm_stage(y[:len(waves[0])])

def mild_contrast(x):
    weight=np.ones(201)
    for lo,hi,v in [(3,5,1.070175439),(5,8,1.182456140),(8,10,1.287719298),(10,110,1.4),(110,130,1.322807018),(130,160,1.238596491),(160,190,1.161403509),(190,201,1.077192982)]:weight[lo:hi]=v
    window=windows.hamming(400);scale=window.sum()
    _,_,s=stft(x,fs=16000,window=window,nperseg=400,noverlap=300,boundary='zeros');s=s*scale
    mag=np.expm1(np.log1p(np.abs(s))*(1+.25*(weight[:,None]-1)))
    _,y=istft(mag*np.exp(1j*np.angle(s))/scale,fs=16000,window=window,nperseg=400,noverlap=300);y=y[:len(x)]
    y*=np.sqrt((np.dot(x,x)+1e-15)/(np.dot(y,y)+1e-15))
    y*=min(1.,.999/max(float(np.max(np.abs(y))),1e-10))
    return pcm_stage(y)

class Denoiser:
    def __init__(self,device='cpu',threads=4):
        from external.zipenhancer.core import ZipEnhancer,AttrDict
        from models.model import MPNet
        from clearvoice.models.mossformer_gan_se.generator import MossFormerGAN_SE_16K
        from dpdfnet.onnx_backend import build_runtime_model
        torch.set_num_threads(threads);torch.manual_seed(0);self.device=torch.device(device)
        manifest=json.loads((ROOT/'model_manifest.json').read_text(encoding='utf-8'))
        for item in manifest['runtime_files']:
            path=ROOT/item['path']
            if not path.exists():raise FileNotFoundError(f'Missing model file: {path}')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise RuntimeError(f'Model hash mismatch: {path}')
        zp=ROOT/'external/checkpoints/ZipEnhancer_16K'
        self.zip=ZipEnhancer(AttrDict(json.loads((zp/'configuration.json').read_text())['model']))
        ck=torch.load(zp/'pytorch_model.bin',map_location='cpu',weights_only=True)
        state=ck['generator'] if 'generator' in ck else {k.removeprefix('model.'):v for k,v in ck['state_dict'].items()}
        self.zip.load_state_dict(state,strict=True)
        mp=ROOT/'external/MP-SENet/best_ckpt';self.mpconf=SimpleNamespace(**json.loads((mp/'config.json').read_text()))
        self.mp=MPNet(self.mpconf);self.mp.load_state_dict(torch.load(mp/'g_best_dns',map_location='cpu',weights_only=True)['generator'],strict=True)
        self.mossconf=SimpleNamespace(sampling_rate=16000,win_len=400,win_inc=100,fft_len=400,win_type='hamming',decode_window=10.,one_time_decode_length=10.,network='MossFormerGAN_SE_16K',mode='inference')
        self.moss=MossFormerGAN_SE_16K(self.mossconf).model
        ck=torch.load(ROOT/'external/checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint.pt',map_location='cpu',weights_only=True)
        self.moss.load_state_dict({k.removeprefix('module.'):v for k,v in ck['model'].items()},strict=True)
        for model in [self.zip,self.mp,self.moss]:model.to(self.device).eval()
        self.dpdf=build_runtime_model(ROOT/'external/checkpoints/DPDFNet/onnx/dpdfnet8.onnx')

    def neural(self,model,x):
        from external.zipenhancer.core import mag_pha_stft,mag_pha_istft
        t=torch.from_numpy(np.asarray(x,dtype=np.float32)[None]).to(self.device)
        norm=(t.shape[-1]/t.square().sum().clamp_min(1e-12)).sqrt()
        mag,pha,_=mag_pha_stft(t*norm,400,100,400,compress_factor=.3)
        out=model(mag,pha)
        return (mag_pha_istft(out[0],out[1],400,100,400,compress_factor=.3)/norm)[0].cpu().numpy()[:len(x)]

    @torch.inference_mode()
    def one16(self,x):
        from clearvoice.utils.decode_batch import decode_one_audio_mossformergan_se_16k
        from dpdfnet.api import _enhance_with_runtime
        x=np.asarray(x,dtype=np.float32)
        if not np.isfinite(x).all():raise ValueError('Input contains NaN/Inf')
        length=len(x)
        if not length:return x.copy()
        if np.max(np.abs(x))<1e-8:return np.zeros_like(x)
        if length<800:x=np.pad(x,(0,800-length),mode='reflect' if length>1 else 'edge')
        pairs=[]
        for kind,model in [('zip',self.zip),('moss',self.moss),('mp',self.mp)]:
            waves=[]
            for polarity in [1.,-1.]:
                inp=np.float32(polarity)*x
                if kind=='moss':y=decode_one_audio_mossformergan_se_16k(model,self.device,inp[None],self.mossconf)[0]
                else:y=self.neural(model,inp)
                y=np.pad(np.asarray(y).reshape(-1),(0,max(0,len(x)-len(y))))[:len(x)]
                waves.append(pcm_stage(np.float32(polarity)*y))
            pairs.append(weighted_stage(waves,[.5,.5]))
        triple=weighted_stage(pairs,[.25,.25,.5],power=2)
        dpdf=pcm_stage(_enhance_with_runtime(x,16000,runtime=self.dpdf,model_sample_rate=16000,attn_limit_db=None))
        return mild_contrast(weighted_stage([triple,dpdf],[.9,.1]))[:length]

    def process(self,wave,sr):
        original=np.asarray(wave,dtype=np.float32);mono=original.ndim==1
        if mono:original=original[:,None]
        if original.ndim!=2 or sr<=0:raise ValueError('Expected WAV frames x channels and a positive sample rate')
        output=np.empty_like(original);g=math.gcd(int(sr),16000)
        for c in range(original.shape[1]):
            x=original[:,c].copy()
            work=x if sr==16000 else resample_poly(x,16000//g,sr//g).astype(np.float32)
            y=self.one16(work)
            if sr!=16000:y=resample_poly(y,sr//g,16000//g)
            output[:,c]=np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)]
        if not np.isfinite(output).all():raise RuntimeError('Non-finite output')
        return output[:,0] if mono else output

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('input'));p.add_argument('--output',type=Path,default=Path('output'));p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--overwrite',action='store_true');a=p.parse_args()
    source=a.input.resolve();dest=a.output.resolve()
    if source==dest or dest.is_relative_to(source):raise ValueError('Use a separate output directory outside input')
    files=sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower()=='.wav')
    if not files:raise ValueError(f'No WAV files found in {source}')
    if len({f.name for f in files})!=len(files):raise ValueError('Duplicate input filenames cannot be flattened into output')
    dest.mkdir(parents=True,exist_ok=True)
    if not a.overwrite and any((dest/f.name).exists() for f in files):raise FileExistsError('Output already exists; use --overwrite to replace it')
    engine=Denoiser(a.device,a.threads);start=time.time();errors=[]
    for i,file in enumerate(files):
        try:
            wave,sr=sf.read(file,dtype='float32',always_2d=True);y=engine.process(wave,sr);assert y.shape==wave.shape
            sf.write(dest/file.name,y,sr,subtype='PCM_16');info=sf.info(dest/file.name)
            assert (info.frames,info.channels,info.samplerate)==(len(wave),wave.shape[1],sr)
            print(f'[{i+1}/{len(files)}] {file.name}',flush=True)
        except Exception as exc:errors.append({'file':file.name,'error':str(exc)});print(f'FAILED {file.name}: {exc}',flush=True)
    record={'complete':not errors,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'candidate':'pcs_25_dpdf_mix10','device':a.device,'seconds':time.time()-start,'errors':errors}
    (dest/'inference_complete.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
