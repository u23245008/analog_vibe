"""Post-result QA of an eligible improvement, without replacing human preference."""
import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);G=Path(sys.executable);S=Path(sys.executable)
def main():
 deadline=time.time()+7200
 while not (R/'research_r80/pipeline_complete.json').exists():
  assert time.time()<deadline;time.sleep(3)
 def call(exe,*args):subprocess.run([str(exe),*map(str,args)],check=True,cwd=R)
 call(S,'summarize_round_r73_80.py');p=R/'research_r73_80/results_summary.json';m=json.loads(p.read_text());best=m['best_meeting_current_mean_SNR_floor'];base=m['human_preferred_baseline'];tag=best['candidate']
 if best['mean_pesq_wb']>base['mean_pesq_wb']+.0005:
  data=json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'];folder=R/'runs'/tag
  if not (folder/'fidelity_scores.json').exists():call(C,'evaluate_fidelity.py','--dataset',data,'--output',folder)
  call(S,'cohort_scores_r41.py',tag,'--base',base['candidate'])
  if not (folder/'quality_proxy_stride1.json').exists():call(G,'quality_proxy.py',tag,'--stride','1')
  call(C,'listen_changed_r17.py','--base',base['candidate'],'--candidate',tag,'--tag','listening_r80_final')
  m['best_candidate_fidelity']=json.loads((folder/'fidelity_scores.json').read_text())['summary'];m['best_candidate_cohorts']=json.loads((folder/'cohort_audit_r41.json').read_text());m['best_candidate_output_quality_estimates']=json.loads((folder/'quality_proxy_stride1.json').read_text())['summary'];m['listening_comparison']='listening_r80_final/selection.json';m['human_preferred_baseline_replaced']=False
 else:m['new_candidate_quality_review']='No eligible PESQ improvement exceeding 0.0005; retained human preferred baseline'
 m['QA_pipeline_complete']=True;p.write_text(json.dumps(m,indent=2));(R/'research_r80/QA_pipeline_complete.json').write_text(json.dumps({'complete':True,'human_preferred_baseline_replaced':False,'candidate':tag,'github_modified':False}));print(json.dumps({'QA_complete':True,'candidate':tag,'PESQ':best['mean_pesq_wb'],'SNR':best['mean_snr_db']}),flush=True)
if __name__=='__main__':main()
