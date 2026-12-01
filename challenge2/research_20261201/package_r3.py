"""Archive the numeric review output, never supplied Clean or Noisy audio."""
import sys
from pathlib import Path
import json,zipfile,hashlib,shutil
R=Path(__file__).resolve().parent

def main():
    plan=json.loads((R/'round_20261128c.json').read_text(encoding='utf-8'))
    assert plan['status']=='completed'
    name=plan['best_numeric_with_baseline_snr'];folder=R/'runs'/name
    marker=json.loads((folder/'inference_complete.json').read_text())
    assert marker['complete'] and marker['provided_clean_used_in_inference'] is False
    names=sorted(marker['input_files']);assert len(names)==164
    out=R/'deliverables_20261128c';out.mkdir(exist_ok=True)
    note={'candidate':name,'experimental_not_adopted_baseline':True,'mean_pesq_wb':plan['best_mean_pesq_wb'],'mean_snr_db':plan['best_mean_snr_db'],'files':164,'first_target_achieved':plan['first_target_achieved'],'provided_clean_included':False,'provided_clean_use':'Numerical scoring only after outputs saved','github_modified':False,'note':'This ZIP contains enhanced Validation WAVs, not an installable submission package. Context uses filename-adjacent Noisy files; hidden generalisation is unverified. No human listening approval yet. Original 3.4349 baseline retained.'}
    note['output_sha256']={n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in names}
    (out/'review_candidate_manifest.json').write_text(json.dumps(note,indent=2),encoding='utf-8')
    for file in ['experiment_report_20261128c.txt','round_20261128c.json']:
        shutil.copy2(R/file,out/file)
    dest=out/f"experimental_{plan['best_mean_pesq_wb']:.4f}_outputs.zip"
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in names:z.write(folder/n,'output/'+n)
        for f in ['evaluation.json','per_file_scores.json','inference_complete.json','fidelity_scores.json','quality_proxy_stride1.json']:
            if (folder/f).exists():z.write(folder/f,'metrics/'+f)
        for f in ['review_candidate_manifest.json','experiment_report_20261128c.txt']:
            z.write(out/f,f)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.startswith('output/') and n.endswith('.wav')])==164
    print(json.dumps({'archive':str(dest),'bytes':dest.stat().st_size,'candidate':name}))

if __name__=='__main__':main()
