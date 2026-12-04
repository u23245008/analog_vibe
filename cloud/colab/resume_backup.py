"""Private, bounded, Noisy-only cloud checkpoints; no model/recipe changes."""
from __future__ import annotations
import hashlib,io,json,re,shutil,stat,tempfile,zipfile
from pathlib import Path,PurePosixPath
from bootstrap import BASE_SHA,checked_member,sha

SCHEMA=1
MAX_FILE=256*1024**2
MAX_TOTAL=3*1024**3
CHUNK_BYTES=32*1024**2
FIXED_WORK_ROOT=Path("/content/analog_vibe_cloud/runs")
WORK_FILES={"frozen_configuration.json","inference.log"}
JOB_FILES={"input_manifest.json","runner_configuration.json","source_audit.json","DATA_POLICY.json","stage.log"}
BANK_DIRS={"train_noise_bank_r9","train_gap_native_r34"}

def allowed_path(name):
    rel=checked_member(name)
    p=rel.parts
    if not p or any(x.lower()=="clean" or PurePosixPath(x).stem.lower().endswith("_clean") for x in p):
        raise ValueError("Clean paths are excluded from inference backups.")
    immutable=(len(p)>1 and p[0]=="job" and p[1] in {
        "external","model_env","noisy_adaptation_r7","noisy_adaptation_r11","noisy_adaptation_r65"} or
        len(p)>2 and p[:3]==("job","dataset","train") or
        len(p)>2 and p[:2]==("job","noisy_only_cache") and p[2] in BANK_DIRS)
    ok=(len(p)==1 and p[0] in WORK_FILES or
        len(p)==2 and p[0]=="guard_audit" and rel.suffix==".json" or
        len(p)>=2 and p[0]=="job" and not immutable and
            rel.suffix.lower() in {".py",".json",".csv",".wav",".npz",".npy",".log",".txt",".yaml",".yml"} or
        len(p)==3 and p[:2]==("dataset","validation") and p[2]=="samples.csv" or
        len(p)==4 and p[:3]==("dataset","validation","noisy") and rel.suffix==".wav" or
        len(p)==2 and p[0]=="output" and (rel.suffix==".wav" or p[1] in {"inference_complete.json","inference_report.json"}))
    if not ok or any(x in {"__pycache__",".git"} for x in p):
        raise ValueError("Path is not an inference checkpoint member: "+name)
    return rel

def selected_files(work):
    work=Path(work)
    candidates=[work/n for n in WORK_FILES]
    candidates+=list((work/"guard_audit").glob("*.json"))
    job=work/"job"
    candidates+=list(job.glob("*.py"))+[job/n for n in JOB_FILES]
    for folder in [job,work/"dataset/validation/noisy",work/"output"]:
        if folder.is_dir():
            for p in folder.rglob("*"):
                try:allowed_path(p.relative_to(work).as_posix())
                except ValueError:continue
                if p.is_file():candidates.append(p)
    candidates.append(work/"dataset/validation/samples.csv")
    result={}
    total=0
    for p in candidates:
        if not p.exists():continue
        if p.is_symlink() or not p.is_file():raise RuntimeError("Refuse checkpoint symlinks.")
        name=p.relative_to(work).as_posix();allowed_path(name)
        if p.suffix==".json":
            try:json.loads(p.read_text())
            except (ValueError,UnicodeError):continue  # An interrupted JSON write is not a committed cache entry.
        if name in result:continue
        size=p.stat().st_size
        if size>MAX_FILE:raise RuntimeError("Checkpoint member exceeds size limit.")
        total+=size
        if total>MAX_TOTAL:raise RuntimeError("Checkpoint exceeds cloud backup budget.")
        result[name]=p
    return result

def pack_delta(work,previous,spool):
    """Caller pauses the inference process group while capturing consistent bytes."""
    files=selected_files(work)
    current={n:{"sha256":sha(p),"bytes":p.stat().st_size} for n,p in files.items()}
    entries={};changed=[]
    for name,row in current.items():
        old=previous.get(name)
        if old and old["sha256"]==row["sha256"] and old["bytes"]==row["bytes"]:
            entries[name]=old
        else:changed.append(name)
    groups=[];group=[];size=0
    for name in sorted(changed):
        if group and size+current[name]["bytes"]>CHUNK_BYTES:
            groups.append(group);group=[];size=0
        group.append(name);size+=current[name]["bytes"]
    if group:groups.append(group)
    chunks=[]
    for i,names in enumerate(groups):
        archive=Path(spool)/f"delta_{i:04d}.zip"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for name in names:
                z.write(files[name],name)
        # A second digest detects accidental writes by a process outside the paused group.
        for name in names:
            if sha(files[name])!=current[name]["sha256"]:
                raise RuntimeError("File changed during checkpoint capture.")
        chunks.append((archive,names))
    return current,entries,chunks

def validate_manifest(m):
    if m.get("schema")!=SCHEMA or m.get("source_commit")!=BASE_SHA:
        raise ValueError("Different checkpoint format/source.")
    if m.get("provided_clean_included") is not False or m.get("complete") is not True:
        raise ValueError("Checkpoint is not a committed Noisy-only snapshot.")
    if not re.fullmatch(r"\d{8}T\d{6}Z_[0-9a-f]{6}",m.get("run_id","")):
        raise ValueError("Invalid checkpoint run ID.")
    work=FIXED_WORK_ROOT/m["run_id"]
    if m.get("work_path")!=str(work):raise ValueError("Checkpoint work path differs.")
    entries=m["entries"]
    if len(entries)>100000:raise ValueError("Too many checkpoint members.")
    total=0
    for name,row in entries.items():
        allowed_path(name)
        if not isinstance(row["bytes"],int) or not 0<=row["bytes"]<=MAX_FILE:raise ValueError("Invalid member size.")
        if not re.fullmatch("[0-9a-f]{64}",row["sha256"]):raise ValueError("Invalid member hash.")
        if not re.fullmatch("[A-Za-z0-9_-]+",row["archive_id"]):raise ValueError("Invalid archive ID.")
        total+=row["bytes"]
    if total>MAX_TOTAL:raise ValueError("Oversized checkpoint.")
    for name in ["frozen_configuration.json","job/input_manifest.json","job/runner_configuration.json"]:
        if name not in entries:raise ValueError("Missing resume identity record.")
    return work

def unpack_verified(archive,entries,work):
    """Extract only manifest-listed files, verify before any completion marker is usable."""
    with zipfile.ZipFile(archive) as z:
        infos={i.filename:i for i in z.infolist()}
        if len(infos)!=len(z.infolist()):raise ValueError("Duplicate ZIP members.")
        for name,row in entries.items():
            allowed_path(name)
            item=infos.get(name)
            if item is None or item.file_size!=row["bytes"] or stat.S_ISLNK(item.external_attr>>16):
                raise ValueError("Invalid checkpoint archive member.")
            target=Path(work).joinpath(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            if any(p.is_symlink() for p in [target,*target.parents]):raise ValueError("Refuse extraction through symlinks.")
            part=target.with_name(target.name+".restore_part")
            with z.open(item) as src,part.open("wb") as dst:shutil.copyfileobj(src,dst)
            if sha(part)!=row["sha256"]:raise ValueError("Checkpoint member checksum mismatch.")
            part.replace(target)

class DriveCheckpoint:
    """Called serially by the notebook parent; no background Drive client sharing."""
    def __init__(self,service,work,folder,previous=None):
        self.service=service;self.work=Path(work);self.folder=folder
        self.previous=(previous or {}).get("entries",{})
        self.sequence=(previous or {}).get("sequence",0)
        self.latest_id=None

    def upload(self,path,name,file_id=None):
        from googleapiclient.http import MediaFileUpload
        path=Path(path);media=MediaFileUpload(str(path),resumable=True)
        if file_id:
            item=self.service.files().update(fileId=file_id,media_body=media,fields="id,size,md5Checksum").execute()
        else:
            item=self.service.files().create(body={"name":name,"parents":[self.folder["id"]]},
                media_body=media,fields="id,size,md5Checksum").execute()
        expected=hashlib.md5(path.read_bytes()).hexdigest()
        if int(item["size"])!=path.stat().st_size or item["md5Checksum"]!=expected:
            raise RuntimeError("Drive checkpoint upload verification failed.")
        return item["id"]

    def capture(self,paused):
        # The pause covers ZIP capture only. GPU work continues during network uploads.
        with tempfile.TemporaryDirectory(prefix="cloud_checkpoint_",dir=self.work) as tmp:
            with paused():
                current,entries,chunks=pack_delta(self.work,self.previous,Path(tmp))
            self.sequence+=1
            for archive,names in chunks:
                identity=self.upload(archive,f"resume_{self.sequence:05d}_{archive.name}")
                for name in names:entries[name]={**current[name],"archive_id":identity}
            m={"schema":SCHEMA,"complete":True,"source_commit":BASE_SHA,"run_id":self.work.name,
               "work_path":str(self.work),"sequence":self.sequence,"entries":entries,
               "provided_clean_included":False,"for_identical_input_research_resume_only":True}
            validate_manifest(m)
            p=Path(tmp)/"resume_latest.json";p.write_text(json.dumps(m,indent=2))
            # Publish the commit point only after every new chunk passes Drive size/MD5.
            self.latest_id=self.upload(p,p.name,self.latest_id)
            self.previous=entries
            (self.work/"checkpoint_status.json").write_text(json.dumps({
                "sequence":self.sequence,"private_drive_verified":True,"files":len(entries),
                "referenced_bytes":sum(r["bytes"] for r in entries.values()),
                "new_chunks":len(chunks),"provided_clean_included":False},indent=2))
            print(json.dumps({"cloud_checkpoint":self.sequence,"files":len(entries),
                "new_chunks":len(chunks),"private_drive_verified":True}),flush=True)
            return m

def restore(service,folder_url):
    """Fresh VM only; same absolute path plus pinned environment/source required."""
    from drive_data import folder_id,DriveDataset
    folder={"id":folder_id(folder_url)}
    response=service.files().list(q=f"'{folder['id']}' in parents and trashed=false and name='resume_latest.json'",
        fields="files(id,name,size,md5Checksum)",pageSize=100).execute()
    items=response.get("files",[])
    if len(items)!=1:raise RuntimeError("Expected exactly one committed resume manifest.")
    with tempfile.TemporaryDirectory(prefix="cloud_restore_",dir=FIXED_WORK_ROOT.parent) as tmp:
        tmp=Path(tmp);downloader=DriveDataset(service,folder["id"],tmp,[])
        downloader.download(items[0],tmp/"manifest.json",max_bytes=50_000_000)
        m=json.loads((tmp/"manifest.json").read_text());work=validate_manifest(m)
        if work.exists():raise RuntimeError("Resume needs a fresh work directory; existing files are not overwritten.")
        if shutil.disk_usage(FIXED_WORK_ROOT.parent).free<MAX_TOTAL+1024**3:
            raise RuntimeError("Not enough hosted VM space for verified restore.")
        groups={}
        for name,row in m["entries"].items():groups.setdefault(row["archive_id"],{})[name]=row
        work.mkdir(parents=True)
        (work/"restore_incomplete.json").write_text('{"complete":false}')
        for identity,entries in groups.items():
            item=service.files().get(fileId=identity,fields="id,size,md5Checksum,parents").execute()
            if folder["id"] not in item.get("parents",[]):raise RuntimeError("Archive is outside the selected result folder.")
            archive=tmp/"chunk.zip"
            downloader.download(item,archive,max_bytes=MAX_FILE+CHUNK_BYTES)
            unpack_verified(archive,entries,work);archive.unlink()
        # Stale restore markers must never permit --resume after a partial restore.
        config=json.loads((work/"frozen_configuration.json").read_text())
        if config["source_commit"]!=BASE_SHA:raise RuntimeError("Restored source differs.")
        (work/"restore_incomplete.json").unlink()
        folder=service.files().get(fileId=folder["id"],fields="id,webViewLink").execute()
        cp=DriveCheckpoint(service,work,folder,m);cp.latest_id=items[0]["id"]
        return work,folder,cp
