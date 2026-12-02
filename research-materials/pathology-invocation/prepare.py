"""Restore the two published digital-pathology executions by their Zenodo file checksums."""
import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request
from zipfile import ZipFile

ARCHIVES = {
    "cwltool": ("7774351","ml-predict-pipeline-cwltool-runcrate.crate.zip","b1d281c1f935f342882e5be6d22f49df"),
    "streamflow": ("7911906","ml-predict-pipeline-streamflow.crate.zip","a280dc9a41d88138a92273ea58b5eb9d"),
}


def restore(root, local):
    root.mkdir(parents=True,exist_ok=True)
    for engine,(record,name,expected) in ARCHIVES.items():
        source=local if engine=="cwltool" and local else root/name
        if not source.is_file():
            url=f"https://zenodo.org/api/records/{record}/files/{name}/content"
            request=urllib.request.Request(url,headers={"User-Agent":"workflow-report-reproduction/1.0"})
            partial=source.with_suffix(".part")
            with urllib.request.urlopen(request,timeout=150) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response,stream)
            with partial.open("rb") as stream:
                if hashlib.file_digest(stream,"md5").hexdigest()!=expected:
                    raise ValueError("download differs from published checksum")
            partial.replace(source)
        with source.open("rb") as stream:
            if hashlib.file_digest(stream,"md5").hexdigest()!=expected:
                raise ValueError("source differs from published checksum")
        folder=root/engine
        folder.mkdir(exist_ok=True)
        with ZipFile(source) as z:
            for item in z.infolist():
                if not (folder/item.filename).resolve().is_relative_to(folder.resolve()):
                    raise ValueError("unexpected archive path")
            z.extractall(folder)
        print(engine,record,source.stat().st_size,"verified",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--cwltool-archive",type=Path)
    args=ap.parse_args()
    restore(args.out,args.cwltool_archive)
