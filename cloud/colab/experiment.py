"""Hosted-only 164-file inference, output freeze, then independent PESQ/SNR."""
from __future__ import annotations
import contextlib, csv, datetime, hashlib, json, os, queue, shutil, signal, subprocess, threading, time, uuid, zipfile
from pathlib import Path
from bootstrap import ROOT,BASE_SHA,hosted_root,sha
from drive_data import DriveDataset,save_result_files,FOLDER
from stage_audit import freeze_stages
from resume_backup import DriveCheckpoint,restore

def assert_outputs(output,names):
    marker=output/"inference_complete.json"
    if not marker.is_file():raise RuntimeError("Inference did not finish.")
    state=json.loads(marker.read_text())
    if not state["complete"] or state["provided_clean_used_in_inference"] or set(state["input_files"])!=set(names):
        raise RuntimeError("Invalid inference completion marker.")
    paths={p.name:p for p in output.glob("*.wav")}
    if set(paths)!=set(names):raise RuntimeError("Missing or extra WAV outputs.")
    return {"all_outputs_complete":True,"files":len(paths),"sha256":{n:sha(paths[n]) for n in sorted(paths)},
            "provided_clean_used_in_inference":False,"reference_gain_or_time_fitted":False}

def clean_free_environment(guard,log):
    env=os.environ.copy()
    env["PYTHONPATH"]=str(guard)
    env["ANALOG_GUARD_LOG"]=str(log)
    env["HF_HUB_OFFLINE"]="1";env["TRANSFORMERS_OFFLINE"]="1"
    env["PIP_NO_CACHE_DIR"]="1";env["PYTHONDONTWRITEBYTECODE"]="1"
    return env

def score_environment():
    env=os.environ.copy()
    env.pop("PYTHONPATH",None);env.pop("ANALOG_GUARD_LOG",None);env.pop("ANALOG_NOISY_ONLY_GUARD",None)
    env["PYTHONDONTWRITEBYTECODE"]="1"
    return env

@contextlib.contextmanager
def paused_process(process):
    active=process.poll() is None
    if active:
        try:os.killpg(process.pid,signal.SIGSTOP)
        except ProcessLookupError:active=False
    try:
        if active:
            deadline=time.monotonic()+5
            while True:
                states=[]
                for item in Path("/proc").iterdir():
                    if not item.name.isdigit():continue
                    try:fields=(item/"stat").read_text().rsplit(") ",1)[1].split()
                    except (OSError,IndexError):continue
                    if int(fields[2])==process.pid:states.append(fields[0])
                if not states or all(s in {"T","t","Z","X"} for s in states):break
                if time.monotonic()>deadline:raise RuntimeError("Could not pause the complete inference process group.")
                time.sleep(.02)
        yield
    finally:
        if active:
            try:os.killpg(process.pid,signal.SIGCONT)
            except ProcessLookupError:pass

def stop_process(process):
    try:
        os.killpg(process.pid,signal.SIGCONT)
        os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait()

def run_command(command,cwd,env,log,checkpoint=None,interval=600):
    # A queue keeps the notebook parent responsive while a child writes only to stage.log.
    with log.open("a" if checkpoint else "w") as stream:
        process=subprocess.Popen(command,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,bufsize=1,start_new_session=True)
        lines=queue.Queue()
        def read_lines():
            try:
                for line in process.stdout:lines.put(line)
            finally:lines.put(None)
        reader=threading.Thread(target=read_lines,daemon=True);reader.start()
        last=0.0;ended=False;checkpoint_failed=False
        try:
            while not ended:
                try:line=lines.get(timeout=1)
                except queue.Empty:line=""
                if line is None:ended=True
                elif line:stream.write(line);stream.flush();print(line,end="",flush=True)
                ready=checkpoint and all((checkpoint.work/rel).is_file() for rel in
                    ["job/runner_configuration.json","job/input_manifest.json","job/source_audit.json"])
                if ready and not ended and time.monotonic()-last>=interval:
                    try:checkpoint.capture(lambda:paused_process(process))
                    except Exception:
                        checkpoint_failed=True
                        raise RuntimeError("Cloud backup failed; stopping inference to avoid unprotected GPU work.")
                    last=time.monotonic()
            code=process.wait()
            if checkpoint and not code:
                checkpoint.capture(contextlib.nullcontext)
            if code:raise RuntimeError(f"Process failed with code {code}; see {log.name}. No final score was accepted.")
        except BaseException:
            stop_process(process)
            if checkpoint and not checkpoint_failed:
                try:checkpoint.capture(contextlib.nullcontext)
                except Exception as exc:print("Final interrupted-run backup failed:",type(exc).__name__,flush=True)
            raise
        finally:
            reader.join(timeout=2);process.stdout.close()

def run_trial(service,dataset_folder_url,root=ROOT,cleanup_intermediates=True,resume_folder_url=""):
    root=hosted_root(root)
    boot=json.loads((root/"bootstrap.json").read_text())
    if boot["source_commit"]!=BASE_SHA:raise ValueError("Different baseline.")
    source=Path(boot["source"]);python=boot["python"]
    code=Path(__file__).resolve().parent
    names=json.loads((code/"validation_names.json").read_text())["files"]
    checkpoint=None
    if resume_folder_url:
        work,result_folder,checkpoint=restore(service,resume_folder_url)
        run_id=work.name
    else:
        run_id=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:6]
        work=root/"runs"/run_id;work.mkdir(parents=True)
        result_folder=service.files().create(body={"name":"analog_vibe_38005_"+run_id,"mimeType":FOLDER},
                                            fields="id,webViewLink").execute()
    # Record the private destination immediately, including on interrupted runs.
    (work/"drive_destination.json").write_text(json.dumps({"folder":result_folder},indent=2))
    print("Private checkpoint/result folder:",result_folder.get("webViewLink",result_folder["id"]),flush=True)
    data=DriveDataset(service,dataset_folder_url,work/"dataset",names)
    data_audit=data.prepare_noisy()
    job=work/"job";output=work/"output";log=work/"guard_audit"
    frozen_config={"source_commit":BASE_SHA,"recipe":"r99_native_ceiling150","new_training":False,
                   "inputs":data_audit,"environment":boot["versions"],
                   "clean_use":"Numerical scoring only after complete output freeze"}
    config_path=work/"frozen_configuration.json"
    if resume_folder_url:
        old=json.loads(config_path.read_text())
        if old!=frozen_config:raise RuntimeError("Inputs/source/environment differ from the saved run.")
        if (work/"restore_incomplete.json").exists():raise RuntimeError("Incomplete restore; do not resume.")
    else:config_path.write_text(json.dumps(frozen_config,indent=2))
    checkpoint=checkpoint or DriveCheckpoint(service,work,result_folder)
    before=time.perf_counter()
    command=[python,str(source/"main.py"),"--input",str(work/"dataset/validation/noisy"),
             "--output",str(output),"--work-dir",str(job),"--bank",str(root/"reference_bank"),"--device","cuda"]
    if resume_folder_url:command.append("--resume")
    run_command(command,source,clean_free_environment(code/"guard",log),work/"inference.log",checkpoint=checkpoint)
    inference_seconds=time.perf_counter()-before
    frozen=assert_outputs(output,names)
    ledger=work/"frozen_outputs.json";ledger.write_text(json.dumps(frozen,indent=2))
    guard_reports=[json.loads(p.read_text()) for p in log.glob("*.json")]
    if not guard_reports or any(r["denied"] for r in guard_reports):raise RuntimeError("Inference access-policy check failed.")
    freeze_stages(work,names)
    # This is the first stage that extracts/downloads the provided Clean WAVs.
    clean_audit=data.prepare_clean_for_scoring(ledger)
    run_command([python,str(source/"challenge2/evaluate.py"),"--dataset",str(work/"dataset"),
                 "--output",str(output)],source,score_environment(),work/"scoring.log")
    if assert_outputs(output,names)!=frozen:raise RuntimeError("Scoring modified the frozen outputs.")
    scores=json.loads((output/"evaluation.json").read_text())
    if scores["files"]!=164 or scores["excluded_files"]!=0:raise RuntimeError("Incomplete evaluation.")
    per_file=json.loads((output/"per_file_scores.json").read_text())
    csvpath=work/"per_file_scores.csv"
    with csvpath.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["file","pesq_wb","snr_db"]);writer.writeheader();writer.writerows(per_file)
    report={"source_commit":BASE_SHA,"run_id":run_id,"files":164,"evaluation":scores,
            "historical_validation_pesq_wb":3.8004271329903023,
            "historical_validation_snr_db":21.163985521850513,
            "hardware_environment":boot["versions"],"inference_seconds":inference_seconds,
            "inference_timing_includes_periodic_backup_overhead":True,
            "provided_clean_used_in_inference":False,"provided_clean_used_for_scoring":True,
            "inference_resumed_from_private_checkpoint":bool(resume_folder_url),
            "reference_gain_or_time_fitted":False,"clean_access":clean_audit,
            "inference_guard_processes":len(guard_reports),"inference_forbidden_access_attempts":0,
            "pc_model_or_dataset_downloads":False,"git_clone_or_lfs_used":False,
            "dataset_originals_modified":False,"new_training_weights":False,
            "note":"Historical score is a comparison, not a pass threshold or a newly measured hidden-test score."}
    (work/"run_audit.json").write_text(json.dumps(report,indent=2))
    audiozip=work/"enhanced_validation.zip"
    with zipfile.ZipFile(audiozip,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.glob("*.wav")):z.write(path,path.name)
    records=work/"inference_records.zip"
    with zipfile.ZipFile(records,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in [work/"inference.log",work/"scoring.log",work/"frozen_configuration.json",ledger,
                     job/"source_audit.json",job/"input_manifest.json",root/"environment.txt",
                     work/"frozen_stage_outputs.json"]:
            if path.is_file():z.write(path,path.name)
        for path in log.glob("*.json"):z.write(path,"guard/"+path.name)
    saved=save_result_files(service,[output/"evaluation.json",output/"per_file_scores.json",csvpath,
                                     work/"run_audit.json",audiozip,records],
                            "analog_vibe_38005_"+run_id,folder=result_folder)
    (work/"drive_saved.json").write_text(json.dumps(saved,indent=2))
    if cleanup_intermediates:
        target=job.resolve()
        if not target.is_relative_to(work.resolve()) or target.name!="job":raise ValueError("Unsafe cleanup target.")
        shutil.rmtree(target)
    summary={"run_id":run_id,"files":164,"mean_pesq_wb":scores["mean_pesq_wb"],
             "mean_snr_db":scores["mean_snr_db"],"inference_seconds":inference_seconds,
             "provided_clean_use":"Separate scoring only","private_drive_results":saved["folder"].get("webViewLink"),
             "cloud_job_cache_removed":cleanup_intermediates,"github_main_modified":False,"cloud_work_dir":str(work)}
    print(json.dumps(summary,indent=2),flush=True)
    return summary
