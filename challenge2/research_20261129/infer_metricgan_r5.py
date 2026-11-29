"""Pinned external MetricGAN+ inference and bounded cascades, Noisy only.
Architecture/formulas follow SpeechBrain MetricGAN.py and SpectralMaskEnhancement.
No discriminator, adaptation, supplied Clean, or scoring code is used here.
"""
import sys
from pathlib import Path
import sys,types,importlib.util,json,hashlib,time,argparse
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import torch,numpy as np,soundfile as sf
from torch import nn
class FullLengthLSTM(nn.Module):
 def __init__(self,**kw):super().__init__();self.rnn=nn.LSTM(batch_first=True,**kw)
 def forward(self,x,lengths=None):return self.rnn(x)
class Generator(nn.Module):
 def __init__(self):
  super().__init__();self.blstm=FullLengthLSTM(input_size=257,hidden_size=200,num_layers=2,dropout=0,bidirectional=True)
  self.linear1=nn.Linear(400,300);self.linear2=nn.Linear(300,257)
  self.Learnable_sigmoid=nn.Module();self.Learnable_sigmoid.slope=nn.Parameter(torch.ones(257))
 def forward(self,x):
  h=self.blstm(x)[0];h=nn.functional.leaky_relu(self.linear1(h),negative_slope=.3)
  return 1.2*torch.sigmoid(self.Learnable_sigmoid.slope*self.linear2(h))
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
 torch.set_num_threads(4);torch.manual_seed(0);E=R/'external/MetricGANPlus';weight=E/'enhance_model.ckpt'
 state=torch.load(weight,map_location='cpu',weights_only=True);model=Generator();model.load_state_dict(state,strict=True);model.eval()
 # Check the thin implementation against the downloaded authors' class.
 sb=types.ModuleType('speechbrain');sb.nnet=types.SimpleNamespace(RNN=types.SimpleNamespace(LSTM=FullLengthLSTM));sys.modules['speechbrain']=sb
 spec=importlib.util.spec_from_file_location('official_metricgan',E/'MetricGAN.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
 official=native.EnhancementGenerator();official.load_state_dict(state,strict=True);official.eval()
 test=torch.rand(1,31,257)
 with torch.inference_mode():
  err=float((model(test)-official(test,torch.ones(1))).abs().max());assert err<1e-6
 del official,state
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164;window=torch.hamming_window(512)
 inputs=[('noisy',a.noisy,None),('base',R/'runs/r4_review_context_delta_envelope100','r4_review_context_delta_envelope100'),('best',R/'runs/r5_final_merge_envelope100','r5_final_merge_envelope100')]
 for label,folder,parent in inputs:
  if parent:
   m=json.loads((folder/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])=={f.name for f in files}
  strengths=[1.] if parent is None else [.1,.25,.5,1.]
  outs={s:R/'runs'/(f'r5_metricgan_{label}' if parent is None else f'r5_metricgan_{label}_a{int(s*100)}') for s in strengths}
  for out in outs.values():out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
  started=time.time()
  with torch.inference_mode():
   for i,f in enumerate(files):
    x,sr=sf.read(folder/f.name,dtype='float32');assert sr==16000 and x.ndim==1
    t=torch.from_numpy(x[None]);S=torch.stft(t,512,hop_length=256,window=window,pad_mode='constant',return_complex=True)
    feat=torch.log1p(S.abs()).transpose(1,2);mask=model(feat)
    if i==0:
     identity=torch.istft(S,512,hop_length=256,window=window,length=len(x));assert float((identity-t).abs().max())<1e-6
    for s,out in outs.items():
     mag=torch.expm1(feat*(1.+s*(mask-1.))).transpose(1,2)
     y=torch.istft(mag*torch.exp(1j*S.angle()),512,hop_length=256,window=window,length=len(x))[0].numpy()
     if parent:y*=np.sqrt((np.mean(x.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20))
     y*=min(1.,.999/max(float(np.abs(y).max()),1e-12));assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/f.name,y,sr,subtype='PCM_16')
    if i==0 or (i+1)%40==0:print(json.dumps({'input':label,'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
  for s,out in outs.items():
   (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'parents':[parent] if parent else [],'source_url':'https://huggingface.co/speechbrain/metricgan-plus-voicebank','checkpoint_revision':'a196ce26b3bdace6fa1d819017584bdbcce462a8','checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'architecture_source':'https://github.com/speechbrain/speechbrain/blob/develop/speechbrain/lobes/models/MetricGAN.py','downloaded_architecture_source_sha256':hashlib.sha256((E/'MetricGAN.py').read_bytes()).hexdigest(),'thin_generator_vs_official_class_max_error':err,'strict_state_load':True,'mask_domain':'log1p magnitude, exponentiated after masking as official inference','mask_strength':s,'Noisy_derived_baseline_rms_preserved':bool(parent),'stft':{'n_fft':512,'win':512,'hop':256,'window':'Hamming periodic','pad_mode':'constant'},'device':'cpu','seconds':time.time()-started},indent=2));print('COMPLETE '+out.name,flush=True)
if __name__=='__main__':main()
