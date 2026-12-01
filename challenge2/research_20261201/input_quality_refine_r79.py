"""Fixed-budget, reference-free input-adaptive gain refinement.
External frozen SQUIM estimates are NOT actual PESQ or provided score labels.
Only a disposable 12-band inference gain is optimized; no network is retrained.
Every input uses the same six-step rule, without cached file-name decisions.
"""
import sys
from infer_gap_r6 import R
import torch,torchaudio,numpy as np,soundfile as sf,json,time,hashlib
from torch.nn import functional as F

def main():
 base='r73_view_delta_envelope50';m=json.loads((R/'runs'/base/'inference_complete.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'];names=sorted(m['input_files']);assert len(names)==164;torch.set_num_threads(2);torch.manual_seed(79);w=R/'external/checkpoints/SQUIM/squim_objective_dns2020.pth';quality=torchaudio.models.squim_objective_base();quality.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True);quality.eval().requires_grad_(False);window=torch.hann_window(512);rows=[];started=time.time();checkpoints=[2,6]
 for s in checkpoints:
  out=R/'runs'/f'r79_input_gain_step{s}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 def render(x,param):
  z=torch.stft(x,512,128,window=window,return_complex=True);gain=.5*np.log(10)/20*torch.tanh(param);gain=F.interpolate(gain,size=z.shape[1],mode='linear',align_corners=True).transpose(1,2);y=torch.istft(z*gain.exp(),512,128,window=window,length=x.shape[-1]);y=y*((x.square().mean()+1e-12)/(y.square().mean()+1e-12)).sqrt();d=y-x;ratio=((d.square().mean()+1e-12)/(x.square().mean()+1e-12)).sqrt();y=x+d*torch.clamp(.025/ratio,max=1.);return y,gain
 for i,n in enumerate(names):
  b,sr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==16000 and b.shape==(48000,);wave=torch.from_numpy(b[None]);size=16384;starts=list(range(0,48000-size+1,4096));start=max(starts,key=lambda s:float(np.mean(b[s:s+size].astype('float64')**2)));x=wave[:,start:start+size].clone();param=torch.zeros(1,1,12,requires_grad=True);optimizer=torch.optim.Adam([param],lr=.15)
  with torch.no_grad():q0=quality(x)
  for step in range(1,7):
   optimizer.zero_grad(set_to_none=True);y,gain=render(x,param);q=quality(y);perceptual=(q0[1]+.03-q[1]).relu().mean();intelligibility=10*(q0[0]-q[0]-.0005).relu().mean();distortion=.03*(q0[2]-q[2]-.05).relu().mean();identity=8*(y-x).square().mean()/(x.square().mean()+1e-12);regularizer=.2*gain.square().mean()+.1*(param[:,:,1:]-param[:,:,:-1]).square().mean();loss=perceptual+intelligibility+distortion+identity+regularizer;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_([param],1.);optimizer.step()
   if step in checkpoints:
    with torch.no_grad():result,gain=render(wave,param)
    z=result[0].numpy().copy();z*=min(1.,.999/max(float(abs(z).max()),1e-12));assert np.isfinite(z).all();sf.write(R/'runs'/f'r79_input_gain_step{step}'/n,z,16000,subtype='PCM_16');rows.append({'file':n,'step':step,'maximum_band_change_db':float(gain.abs().max()*20/np.log(10)),'relative_waveform_change':float(np.sqrt(np.mean((z.astype('float64')-b)**2)/(np.mean(b.astype('float64')**2)+1e-20)))})
  if (i+1)%16==0 or i+1==164:print(json.dumps({'input_adaptive_completed':i+1,'seconds':time.time()-started}),flush=True)
 for s in checkpoints:
  tag=f'r79_input_gain_step{s}';(R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'method':'Fixed-step Noisy-output-only adaptive 12-band gain using frozen external reference-free quality critic; identical algorithm for every new input','network_weights_updated':False,'input_adaptive_filter_parameters':12,'steps':s,'maximum_band_gain_db':.5,'maximum_relative_waveform_change':.025,'reference_metric_labels_or_scores_used':False,'reference_gain_or_time_fitted':False,'quality_model':'Frozen external TorchAudio SQUIM, estimates not actual PESQ','quality_weights_sha256':hashlib.file_digest(w.open('rb'),'sha256').hexdigest(),'fixed_global_recipe':True,'per_file_reference_metric_selection':False,'phase_modified':False,'source':'https://docs.pytorch.org/audio/stable/tutorials/squim_tutorial.html'},indent=2))
 root=R/'research_r79';root.mkdir(exist_ok=True);(root/'outputs_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used':False,'candidates':[f'r79_input_gain_step{s}' for s in checkpoints],'rows':rows,'seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
