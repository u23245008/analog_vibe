"""Official GAP-URGENet external weights, Noisy only, strict state checks.
Only ESPnet base/PReLU lookup are bridged with identical torch primitives.
No course answer, provided references or evaluation files are imported.
"""
import sys
from pathlib import Path
import sys,types,argparse,json,time,hashlib,importlib
R=Path(__file__).resolve().parent;E=R/'external/gap-urgenet';W=R/'external/checkpoints/gap-urgenet'
sys.path[:0]=[str(E),str(R/'external/open-universe/runtime_deps'),str(R/'model_env/Lib/site-packages')]
import torch,numpy as np,soundfile as sf
def bridge():
 for name in ['espnet2','espnet2.enh','espnet2.enh.separator','espnet2.torch_utils','espnet2.enh.separator.abs_separator','espnet2.torch_utils.get_layer_from_string']:
  m=types.ModuleType(name);m.__path__=[];sys.modules[name]=m
 sys.modules['espnet2.enh.separator.abs_separator'].AbsSeparator=torch.nn.Module
 def get_layer(name):
  assert name=='prelu',name
  return torch.nn.PReLU
 sys.modules['espnet2.torch_utils.get_layer_from_string'].get_layer=get_layer
def strict_constructor(cls):
 def load(cls,path,frozen=True):
  ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True);model=cls(**ck['cfg']);model.load_state_dict(ck.get('generator',ck.get('model')),strict=True);del ck
  if frozen:model.eval();model.requires_grad_(False)
  return model
 cls.from_pretrained=classmethod(load)
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--benchmark-only',action='store_true');p.add_argument('--predictor-only',action='store_true');p.add_argument('--device',default='xpu');p.add_argument('--amp',action='store_true');p.add_argument('--half',action='store_true');p.add_argument('--batch-size',type=int,default=1);p.add_argument('--tag');a=p.parse_args();assert a.noisy.name=='noisy' and a.batch_size>=1
 torch.set_num_threads(4);torch.manual_seed(28);bridge()
 from models.predictor.tfgridnet import TFGridNet as Predictor
 strict_constructor(Predictor)
 if a.predictor_only:model=Predictor.from_pretrained(W/'Predictor.pt')
 else:
  from models.adapter.vocos.adapter import VocosAdapter
  from models.vocoder.vocos.vocoder import VocosVocoder
  from models.postnet.tfgrid_cws import TFGridNet as PostNet
  for cls in [VocosAdapter,VocosVocoder,PostNet]:strict_constructor(cls)
  from models.gap_urgenet import GAP_URGENet
  model=GAP_URGENet(**{arg:str(W/name) for arg,name in [('dewavlm_ckpt_path','DeWavLM-Omni.pt'),('adapter_ckpt_path','Adapter.pt'),('vocoder_ckpt_path','Vocoder.pt'),('predictor_ckpt_path','Predictor.pt'),('postnet_ckpt_path','PostNet.pt')]})
 model.to(a.device).eval()
 if a.half:
  assert a.amp
  model.half()
 if a.amp and not a.predictor_only:
  # Index assignment is not autocast-aware, even for an empty PLC mask.
  model.encoder.wavlm.mask_emb.data=model.encoder.wavlm.mask_emb.data.half()
 tag=a.tag or ('r6_gap_predictor' if a.predictor_only else 'r6_gap_full');assert Path(tag).name==tag;out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 names=sorted(f.name for f in a.noisy.glob('*.wav'));assert len(names)==164
 if a.benchmark_only:names=names[:a.batch_size]
 print(json.dumps({'candidate':tag,'parameters':sum(p.numel() for p in model.parameters())}),flush=True);started=time.time()
 cache=R/'noisy_only_cache'/tag/'generative';current_group=[]
 if not a.predictor_only:
  cache.mkdir(parents=True,exist_ok=True)
  def cache_generated(module,inputs,output):
   values=output.float().cpu().numpy()
   for name,wave in zip(current_group,values):
    z=wave.reshape(-1);z=np.pad(z,(0,max(0,48000-len(z))))[:48000];sf.write(cache/name,z,16000,subtype='FLOAT')
  model.decoder.register_forward_hook(cache_generated)
 with torch.inference_mode():
  for i in range(0,len(names),a.batch_size):
   group=names[i:i+a.batch_size];current_group[:]=group;inputs=[sf.read(a.noisy/n,dtype='float32') for n in group];assert all(sr==16000 and x.shape==(48000,) for x,sr in inputs);sr=16000
   t=torch.from_numpy(np.stack([x for x,_ in inputs])).to(a.device)
   with torch.autocast(device_type=a.device,dtype=torch.float16,enabled=a.amp):
    batch=(model(t,sr=sr) if a.predictor_only else model(t,sr_in=sr,sr_out=sr,enable_plc=True)).float().cpu().numpy()
   assert batch.shape==(len(group),48000) and np.isfinite(batch).all()
   for n,y in zip(group,batch):
    b,bsr=sf.read(R/'runs/r5_final_merge_envelope100'/n,dtype='float32');assert bsr==sr and y.shape==b.shape
    y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,sr,subtype='PCM_16')
   print(json.dumps({'candidate':tag,'done':i+len(group),'seconds':time.time()-started}),flush=True)
 if a.benchmark_only:return
 if not a.predictor_only:(cache/'complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'origin':tag,'kind':'Noisy-derived public GAP generative branch before output level calibration'},indent=2))
 used=['Predictor.pt'] if a.predictor_only else ['DeWavLM-Omni.pt','Adapter.pt','Vocoder.pt','Predictor.pt','PostNet.pt']
 def sha(p):
  h=hashlib.sha256()
  with p.open('rb') as f:
   while b:=f.read(1024*1024):h.update(b)
  return h.hexdigest()
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':['r5_final_merge_envelope100'],'parents_use':'Output RMS anchoring only','model':'GAP-URGENet official pretrained predictor' if a.predictor_only else 'GAP-URGENet official pretrained five-component model','source_url':'https://github.com/Xiaobin-Rong/gap-urgenet','checkpoint_repo':'https://huggingface.co/Xiaobin-Rong/gap-urgenet','checkpoint_hashes':{n:sha(W/n) for n in used},'strict_state_load':True,'torch_bridge':'nn.Module base and PReLU lookup only, original network operations','Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'seconds':time.time()-started,'device':a.device,'mixed_precision_float16':a.amp,'stored_weights_float16':a.half,'batch_size':a.batch_size},indent=2))
if __name__=='__main__':main()
