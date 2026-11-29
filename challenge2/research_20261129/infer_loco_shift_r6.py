"""STFT lattice-shift test-time augmentation. Supplied Noisy only.
No evaluation imports, targets or course solution code. Strict public weights.
"""
import sys
from infer_loco_r4 import R,E,TFLocoformerSeparator
from pathlib import Path
import torch,numpy as np,soundfile as sf,yaml,json,time,hashlib,argparse
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--shifts',type=int,nargs='+',default=[32,64,96]);a=p.parse_args()
 assert a.noisy.name=='noisy' and all(0<s<128 for s in a.shifts)
 torch.set_num_threads(4);torch.manual_seed(0)
 folder=E/'egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw';cfg=yaml.safe_load((folder/'config.yaml').read_text());w=folder/'valid.loss.ave_5best.pth'
 model=TFLocoformerSeparator(**cfg['separator_conf']);ck=torch.load(w,map_location='cpu',weights_only=True,mmap=True);model.load_state_dict({k.removeprefix('separator.'):v for k,v in ck.items()},strict=True);del ck;model.to('xpu').eval()
 nfft=cfg['encoder_conf']['n_fft'];hop=cfg['encoder_conf']['hop_length'];window=torch.hann_window(nfft,device='xpu')
 names=sorted(f.name for f in a.noisy.glob('*.wav'));assert len(names)==164
 for shift in a.shifts:
  tag=f'r6_loco_shift{shift}';out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();started=time.time()
  with torch.inference_mode():
   for i,n in enumerate(names):
    x,sr=sf.read(a.noisy/n,dtype='float32');anchor,rsr=sf.read(R/'runs/r5_final_merge_envelope100'/n,dtype='float32');assert sr==rsr==16000 and x.shape==anchor.shape
    # Constant total padding, varying lattice position; exact inverse crop.
    padded=np.pad(x,(shift,128-shift),mode='reflect');assert np.array_equal(padded[shift:shift+len(x)],x)
    t=torch.from_numpy(padded[None]).to('xpu');scale=t.std(dim=1,keepdim=True).clamp_min(1e-8)
    S=torch.stft(t/scale,nfft,hop_length=hop,window=window,return_complex=True);P=model(S.transpose(1,2))[:,0].transpose(1,2)
    y=(torch.istft(P,nfft,hop_length=hop,window=window,length=len(padded))*scale)[0].cpu().numpy()[shift:shift+len(x)].copy()
    y*=np.sqrt((np.mean(anchor.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(np.abs(y).max()),1e-12))
    assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/n,y,sr,subtype='PCM_16')
    if i==0 or (i+1)%20==0 or i+1==len(names):print(json.dumps({'candidate':tag,'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':['r5_final_merge_envelope100'],'parents_use':'Output RMS only','source_url':'https://github.com/merlresearch/tf-locoformer','checkpoint_sha256':hashlib.sha256(w.read_bytes()).hexdigest(),'strict_state_load':True,'shift_samples':shift,'total_reflect_pad_samples':128,'inverse_crop_before_saving':True,'reference_gain_or_time_fitted':False,'seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
