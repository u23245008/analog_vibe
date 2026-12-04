"""Read supplied Drive data into the Colab VM. Never changes source Drive files."""
from __future__ import annotations
import csv, hashlib, io, json, re, shutil, zipfile
from pathlib import Path, PurePosixPath
from bootstrap import checked_member, sha

FOLDER="application/vnd.google-apps.folder"
SHORTCUT="application/vnd.google-apps.shortcut"

def folder_id(value):
    value=value.strip()
    match=re.search(r"/folders/([A-Za-z0-9_-]+)",value)
    value=match[1] if match else value
    if not re.fullmatch(r"[A-Za-z0-9_-]{10,}",value): raise ValueError("Enter a Google Drive folder URL or ID.")
    return value

def paired_rows(text,expected_names):
    rows=list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))
    if len(rows)!=164: raise ValueError("Require all 164 Validation rows, not Train or another split.")
    names=[]
    for row in rows:
        for kind in ["noisy","clean"]:
            rel=checked_member(row[kind+"_path"])
            if len(rel.parts)!=3 or rel.parts[:2]!=("validation",kind) or rel.suffix.lower()!=".wav":
                raise ValueError("Unexpected paired Validation path.")
        names.append(PurePosixPath(row["noisy_path"]).name)
    if len(set(names))!=164 or set(names)!=set(expected_names):
        raise ValueError("Validation filenames differ from the published 164-file release.")
    return rows

class DriveDataset:
    def __init__(self,service,url,root,expected_names):
        self.service=service;self.id=folder_id(url);self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.expected=set(expected_names);self.rows=None;self.mapping={};self.archive=None

    def scan(self):
        root=self.service.files().get(fileId=self.id,fields="id,name,mimeType,shortcutDetails",supportsAllDrives=True).execute()
        if root["mimeType"]==SHORTCUT:self.id=root["shortcutDetails"]["targetId"]
        pending=[(self.id,"")];seen=set();files={}
        while pending:
            current,prefix=pending.pop()
            if current in seen:continue
            seen.add(current);token=None
            while True:
                response=self.service.files().list(q=f"'{current}' in parents and trashed = false",
                    fields="nextPageToken,files(id,name,mimeType,size,md5Checksum,shortcutDetails)",
                    pageSize=1000,pageToken=token,supportsAllDrives=True,includeItemsFromAllDrives=True).execute()
                for item in response.get("files",[]):
                    name=item["name"]
                    if "/" in name or "\\" in name or name in {".",".."}:raise ValueError("Unsafe Drive filename.")
                    rel=prefix+name;kind=item["mimeType"];identity=item["id"]
                    if kind==SHORTCUT:
                        detail=item["shortcutDetails"];kind=detail["targetMimeType"];identity=detail["targetId"]
                        item={**item,"id":identity,"mimeType":kind}
                    if kind==FOLDER:pending.append((identity,rel+"/"))
                    else:files[rel]=item
                    if len(files)>12000 or len(seen)>2000:raise ValueError("Dataset folder is too broad; select its dataset subfolder.")
                token=response.get("nextPageToken")
                if not token:break
        return files

    def download(self,item,destination,max_bytes=2_000_000_000):
        from googleapiclient.http import MediaIoBaseDownload
        size=int(item.get("size",0))
        if size>max_bytes:raise ValueError("Dataset file exceeds remote download limit.")
        destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
        part=destination.with_name(destination.name+".part")
        try:
            request=self.service.files().get_media(fileId=item["id"],supportsAllDrives=True)
            with part.open("wb") as f:
                reader=MediaIoBaseDownload(f,request,chunksize=8*1024*1024);done=False
                while not done:
                    _,done=reader.next_chunk()
                    if f.tell()>max_bytes:raise ValueError("Remote file exceeds limit.")
            if size and part.stat().st_size!=size:raise ValueError("Incomplete Drive download.")
            if item.get("md5Checksum"):
                with part.open("rb") as f:actual=hashlib.file_digest(f,"md5").hexdigest()
                if actual!=item["md5Checksum"]:raise ValueError("Drive checksum mismatch.")
            part.replace(destination)
        finally:
            if part.exists():part.unlink()

    def prepare_noisy(self):
        files=self.scan()
        # A supplied folder may itself be the Validation directory.
        if "samples.csv" in files and any(k.startswith("noisy/") for k in files):
            files={"validation/"+k:v for k,v in files.items()}
        candidates=[k for k in files if k.lower().endswith("validation/samples.csv")]
        if len(candidates)==1:
            key=candidates[0];prefix=key[:-len("validation/samples.csv")]
            self.mapping={k[len(prefix):].lower():v for k,v in files.items() if k.startswith(prefix)}
            self.download(files[key],self.root/"validation/samples.csv",max_bytes=2_000_000)
            self.rows=paired_rows((self.root/"validation/samples.csv").read_text(encoding="utf-8-sig"),self.expected)
            for i,row in enumerate(self.rows,1):
                rel=row["noisy_path"]
                if rel.lower() not in self.mapping:raise ValueError("Missing Noisy file in Drive.")
                self.download(self.mapping[rel.lower()],self.root/rel,max_bytes=2_000_000)
                if i%32==0 or i==164:print(json.dumps({"downloaded_noisy":i,"total":164}),flush=True)
        elif not candidates:
            archives=[(k,v) for k,v in files.items() if k.lower().endswith(".zip")]
            if len(archives)!=1:raise ValueError("Select a folder containing one dataset ZIP or validation/samples.csv.")
            self.archive=self.root/"dataset.zip";self.download(archives[0][1],self.archive)
            with zipfile.ZipFile(self.archive) as z:
                names={str(checked_member(i.filename)):i for i in z.infolist() if not i.is_dir()}
                csvs=[k for k in names if k.lower().endswith("validation/samples.csv")]
                if len(csvs)!=1:raise ValueError("ZIP must contain one validation/samples.csv.")
                key=csvs[0];prefix=key[:-len("validation/samples.csv")]
                self.mapping={k[len(prefix):].lower():v for k,v in names.items() if k.startswith(prefix)}
                if names[key].file_size>2_000_000:raise ValueError("Oversized metadata CSV.")
                data=z.read(names[key]);self.rows=paired_rows(data.decode("utf-8-sig"),self.expected)
                csvpath=self.root/"validation/samples.csv";csvpath.parent.mkdir(parents=True,exist_ok=True);csvpath.write_bytes(data)
                for row in self.rows:
                    rel=row["noisy_path"];item=self.mapping.get(rel.lower())
                    if item is None or item.file_size>2_000_000:raise ValueError("Missing/oversized Noisy WAV.")
                    target=self.root/rel;target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(item) as src,target.open("wb") as dst:shutil.copyfileobj(src,dst)
        else:raise ValueError("Multiple Validation datasets: select a more specific Drive folder.")
        if (self.root/"validation/clean").exists():raise RuntimeError("Use a fresh dataset workspace; Clean must be absent before inference.")
        return {"files":164,"noisy_csv_sha256":sha(self.root/"validation/samples.csv"),
                "noisy_sha256":{Path(r["noisy_path"]).name:sha(self.root/r["noisy_path"]) for r in self.rows},
                "clean_extracted":False}

    def prepare_clean_for_scoring(self,frozen_outputs):
        if not frozen_outputs.is_file() or not json.loads(frozen_outputs.read_text())["all_outputs_complete"]:
            raise RuntimeError("Clean is available only after the final outputs are frozen.")
        if self.rows is None:raise RuntimeError("No paired metadata.")
        if self.archive:
            with zipfile.ZipFile(self.archive) as z:
                for row in self.rows:
                    rel=row["clean_path"];item=self.mapping.get(rel.lower())
                    if item is None or item.file_size>2_000_000:raise ValueError("Missing/oversized Clean WAV.")
                    target=self.root/rel;target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(item) as src,target.open("wb") as dst:shutil.copyfileobj(src,dst)
        else:
            for row in self.rows:
                rel=row["clean_path"]
                if rel.lower() not in self.mapping:raise ValueError("Missing scoring reference.")
                self.download(self.mapping[rel.lower()],self.root/rel,max_bytes=2_000_000)
        return {"clean_files_for_scoring":164,"clean_used_for_noise_estimation":False}

def save_result_files(service,files,title,folder=None):
    """Create a private result folder; do not alter the supplied dataset folder."""
    from googleapiclient.http import MediaFileUpload
    result=folder or service.files().create(body={"name":title,"mimeType":FOLDER},fields="id,webViewLink").execute()
    saved=[]
    for path in map(Path,files):
        media=MediaFileUpload(str(path),resumable=path.stat().st_size>5_000_000)
        item=service.files().create(body={"name":path.name,"parents":[result["id"]]},media_body=media,fields="id,name,webViewLink").execute()
        saved.append(item)
    return {"folder":result,"files":saved,"source_dataset_modified":False,"sharing_permissions_changed":False}
