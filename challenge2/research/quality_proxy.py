import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Output-only DNSMOS P.835 proxy. No provided Clean data is accessed.
Calibration/repetition follows Microsoft's DNS-Challenge/DNSMOS/dnsmos_local.py.
P.808 is omitted. Values are model estimates, not listening-test MOS.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'model_env/Lib/site-packages'))
import argparse,json,time
import numpy as np
import soundfile as sf
import onnxruntime as ort
def main():
 p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');p.add_argument('--stride',type=int,default=1);a=p.parse_args()
 opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
 sess=ort.InferenceSession(str(ROOT/'external/DNSMOS/sig_bak_ovr.onnx'),sess_options=opt,providers=['CPUExecutionProvider']);N=int(9.01*16000)
 for name in a.runs:
  folder=ROOT/'runs'/name;meta=json.loads((folder/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False
  files=sorted(meta['input_files'])[::a.stride];rows=[];started=time.time()
  for file in files:
   x,sr=sf.read(folder/file,dtype='float32');assert sr==16000 and x.ndim==1
   while len(x)<N:x=np.concatenate((x,x))
   values=[]
   for start in range(int(np.floor(len(x)/16000)-9.01)+1):
    piece=x[start*16000:start*16000+N]
    if len(piece)!=N:continue
    sig,bak,ovr=sess.run(None,{'input_1':piece[None]})[0][0]
    values.append([np.polyval([-.08397278,1.22083953,.0052439],sig),np.polyval([-.13166888,1.60915514,-.39604546],bak),np.polyval([-.06766283,1.11546468,.04602535],ovr)])
   v=np.mean(values,axis=0);rows.append({'file':file,'SIG':float(v[0]),'BAK':float(v[1]),'OVRL':float(v[2])})
  result={'candidate':name,'files':len(files),'selection_stride':a.stride,'provided_clean_used':False,'estimated_quality_not_human_MOS':True,'model':'Microsoft DNSMOS P.835 non-personalized','mean_SIG':float(np.mean([r['SIG'] for r in rows])),'mean_BAK':float(np.mean([r['BAK'] for r in rows])),'mean_OVRL':float(np.mean([r['OVRL'] for r in rows])),'seconds':time.time()-started}
  (folder/f'quality_proxy_stride{a.stride}.json').write_text(json.dumps({'summary':result,'per_file':rows},indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
