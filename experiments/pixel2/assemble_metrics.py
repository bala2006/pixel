"""Reconstruct chronological metrics from independently downloaded version folders.
No credentials or network calls: obtain each version using Kaggle and its exact note.
"""
import argparse,csv,json
from pathlib import Path
from pixel2.metric_segments import CATALOG,CSV,COLUMNS,sha,validate_catalog,validate_rows

def assemble(index,version_dirs,destination):
    catalog=index["segments"];validate_catalog(catalog)
    locations={}
    for folder in version_dirs:
        folder=Path(folder)
        p=folder/CATALOG
        if not p.is_file():continue
        records=json.loads(p.read_text())["segments"]
        if records:locations[records[-1]["checkpoint_sha256"]]=folder
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=destination.with_suffix(destination.suffix+".tmp")
    try:
        with tmp.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=COLUMNS);writer.writeheader()
            for record in catalog:
                folder=locations.get(record["checkpoint_sha256"])
                if folder is None:raise ValueError("Missing dataset version: "+record["version_note"])
                path=folder/record["file"]
                if sha(path)!=record["csv_sha256"]:raise ValueError("Segment checksum mismatch")
                with path.open() as source:rows=list(csv.DictReader(source))
                validate_rows(rows,record["first_step"],record["last_step"])
                writer.writerows(rows)
        tmp.replace(destination)
    finally:tmp.unlink(missing_ok=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--catalog",required=True,type=Path)
    parser.add_argument("--versions",nargs="+",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    assemble(json.loads(args.catalog.read_text()),args.versions,args.out)
