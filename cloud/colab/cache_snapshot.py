"""Preserve costly Noisy-only Validation estimates privately for research reuse."""
from __future__ import annotations
import hashlib,json,zipfile
from pathlib import Path
from bootstrap import BASE_SHA,sha
from drive_data import save_result_files

EXPECTED_INPUTS="ac6b55d2bec5fe84c1ee9af38f4b554069138590e0b65e1545d6728f25df48a7"
STAGES={"cleanmel_L_map":"dataset/validation/noisy",
        "r2_shared35_cm_partial":"runs/r2_shared35_subset/noisy"}

def snapshot(service,work,root):
    work,root=Path(work),Path(root)
    frozen=json.loads((work/"frozen_configuration.json").read_text())
    inputs=frozen["inputs"]["noisy_sha256"]
    identity=hashlib.sha256("\n".join(n+":"+inputs[n] for n in sorted(inputs)).encode()).hexdigest()
    if len(inputs)!=164 or identity!=EXPECTED_INPUTS:raise RuntimeError("Different Validation inputs.")
    if frozen["source_commit"]!=BASE_SHA:raise RuntimeError("Different submission source.")
    full=json.loads((work/"output/evaluation.json").read_text())
    if full["files"]!=164 or full["excluded_files"]!=0:raise RuntimeError("Complete baseline scoring first.")
    job=work/"job"
    manifest={"source_commit":BASE_SHA,"original_noisy_canonical_sha256":identity,
      "scope":"Private research cache for the identical Validation inputs only.",
      "not_for_training":True,"not_for_hidden_set_inference":True,
      "provided_clean_waveforms_included":False,"metric_labels_included":False,
      "cached_stages":{}}
    archive=work/"costly_noisy_estimates_cache.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for tag,input_rel in STAGES.items():
            out=job/"runs"/tag;input_folder=job/input_rel
            meta=json.loads((out/"inference_complete.json").read_text())
            if not meta["complete"] or meta.get("provided_clean_used_in_inference") is not False:
                raise RuntimeError("Invalid Noisy-only cache metadata.")
            names=sorted(p.name for p in input_folder.glob("*.wav"))
            paths={p.name:p for p in out.glob("*.wav")}
            if not names or set(paths)!=set(names):raise RuntimeError("Incomplete inference cache.")
            manifest["cached_stages"][tag]={
              "files":len(names),"prepared_input_sha256":{n:sha(input_folder/n) for n in names},
              "output_sha256":{n:sha(paths[n]) for n in names},"inference_metadata":meta}
            for name in names:z.write(paths[name],tag+"/"+name)
            z.write(out/"inference_complete.json",tag+"/inference_complete.json")
        z.writestr("cache_manifest.json",json.dumps(manifest,indent=2))
    (work/"costly_cache_manifest.json").write_text(json.dumps(manifest,indent=2))
    records=work/"detailed_inference_audit.zip"
    with zipfile.ZipFile(records,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for file in [job/"stage.log",job/"source_audit.json",job/"runner_configuration.json",
                     work/"frozen_configuration.json",work/"frozen_stage_outputs.json",
                     work/"frozen_outputs.json",root/"bootstrap.json",root/"environment.txt"]:
            if file.is_file():z.write(file,file.name)
        for file in sorted((job/"runs").rglob("inference_complete.json")):
            z.write(file,"stage_metadata/"+str(file.relative_to(job/"runs")))
    saved=json.loads((work/"drive_saved.json").read_text())
    uploads=save_result_files(service,[archive,work/"costly_cache_manifest.json",records],
                               "costly-noisy-cache",folder=saved["folder"])
    paths={p.name:p for p in [archive,work/"costly_cache_manifest.json",records]}
    for remote in uploads["files"]:
        local=paths[remote["name"]]
        state=service.files().get(fileId=remote["id"],fields="size,md5Checksum").execute()
        with local.open("rb") as f:md5=hashlib.file_digest(f,"md5").hexdigest()
        if int(state["size"])!=local.stat().st_size or state["md5Checksum"]!=md5:
            raise RuntimeError("Drive cache upload verification failed.")
    report={"private_drive_upload_verified":True,"cache_bytes":archive.stat().st_size,
       "cache_sha256":sha(archive),"cached_files":{k:v["files"] for k,v in manifest["cached_stages"].items()},
       "validation_original_noisy_verified":True,"source_commit":BASE_SHA,
       "no_clean_audio_in_cache":True,"not_submission_material":True}
    (work/"costly_cache_backup.json").write_text(json.dumps(report,indent=2))
    save_result_files(service,[work/"costly_cache_backup.json"],"cache-backup-audit",folder=saved["folder"])
    print(json.dumps(report,indent=2),flush=True)
    return report
