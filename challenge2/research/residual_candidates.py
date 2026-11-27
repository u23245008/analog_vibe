import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Speech-protected residual suppression using external VAD, Noisy/output only."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'model_env/Lib/site-packages'))
import argparse,json,hashlib
import numpy as np
import soundfile as sf
import onnxruntime as ort
from scipy.signal import stft,istft
from scipy.ndimage import maximum_filter1d,gaussian_filter1d

def speech_probability(session,noisy,processed):
 waves=np.stack((noisy,processed));state=np.zeros((2,2,128),dtype=np.float32);context=np.zeros((2,64),dtype=np.float32);probs=[]
 for t in range(0,waves.shape[1],512):
  chunk=waves[:,t:t+512];chunk=np.pad(chunk,((0,0),(0,512-chunk.shape[1])));inp=np.concatenate((context,chunk),axis=1).astype(np.float32)
  probability,state=session.run(None,{'input':inp,'state':state,'sr':np.array(16000,dtype=np.int64)})
  probs.append(float(np.max(probability)));context=chunk[:,-64:]
 return np.asarray(probs,dtype=np.float32)

def main():
 p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
 parent=ROOT/'runs'/a.base;meta=json.loads((parent/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False
 names=meta['input_files'];assert len(names)==164
 opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1;model=ROOT/'external/SileroVAD/silero_vad.onnx';sess=ort.InferenceSession(str(model),sess_options=opt,providers=['CPUExecutionProvider'])
 cache=ROOT/'noisy_only_cache'/f'vad_{a.base}.npz';cache.parent.mkdir(exist_ok=True)
 if cache.exists():probabilities=dict(np.load(cache))
 else:
  probabilities={}
  for name in names:
   x,sr=sf.read(parent/name,dtype='float32');noisy,nsr=sf.read(a.noisy/name,dtype='float32');assert sr==nsr==16000 and x.shape==noisy.shape
   probabilities[name]=speech_probability(sess,noisy,x)
  np.savez_compressed(cache,**probabilities)
  print('Noisy/output-only VAD cache complete',flush=True)
 designs=[{'kind':'gate','floor':v} for v in [.65,.35]]+[{'kind':'spectral','alpha':v,'floor':.65} for v in [.15,.3,.5]]
 for design in designs:
  label=('floor'+str(round(design['floor']*100))) if design['kind']=='gate' else 'alpha'+str(round(design['alpha']*100))
  name=f"vad_{design['kind']}_{label}_{a.base}";out=ROOT/'runs'/name;out.mkdir(exist_ok=True)
  assert not (out/'inference_complete.json').exists(),'Do not overwrite a completed candidate'
  for filename in names:
   x,sr=sf.read(parent/filename,dtype='float32');pr=probabilities[filename];protected=maximum_filter1d(pr,size=9,mode='nearest')
   confidence=np.clip(protected/.2,0,1);sample_t=np.arange(len(x))/sr;prob_t=(np.arange(len(pr))+.5)*512/sr
   if design['kind']=='gate':
    gain=design['floor']+(1-design['floor'])*confidence
    if np.max(pr)<.2:gain=np.maximum(gain,.85)
    gain=gaussian_filter1d(gain,1.5,mode='nearest');y=x*np.interp(sample_t,prob_t,gain)
   else:
    _,times,S=stft(x,fs=sr,nperseg=400,noverlap=300);speech=np.interp(times,prob_t,confidence);silent=speech<.1
    if silent.sum()<5:y=x.copy()
    else:
     noise=np.quantile(np.abs(S[:,silent])**2,.5,axis=1,keepdims=True)
     speech_floor=.65+.35*speech[None,:];strength=design['alpha']*(1-.8*speech[None,:])
     gain=np.sqrt(np.maximum(1-strength*noise/(np.abs(S)**2+1e-12),speech_floor**2));gain=gaussian_filter1d(gain,.6,axis=1)
     _,y=istft(S*gain,fs=sr,nperseg=400,noverlap=300);y=y[:len(x)]
   assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/filename,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
  marker={'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parent':a.base,'residual_design':design,'vad_checkpoint_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'vad_inputs':'Noisy and processed waveform only','speech_protection_ms':128,'per_file_oracle_selection':False}
  (out/'inference_complete.json').write_text(json.dumps(marker,indent=2));print(name,flush=True)
if __name__=='__main__':main()
