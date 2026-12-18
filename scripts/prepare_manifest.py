#!/usr/bin/env python
"""Validate a prepared manifest or map independent source-frame annotations."""
from __future__ import annotations
import argparse, bisect, json, math, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from physevent.common.data import read_manifest


def select_events(row,record):
    frames=row["source_frames"];candidates=[]
    for index,event in enumerate(record.get("events",[])):
        confidence=float(event.get("confidence",0))
        if event.get("usable") is not True or not math.isfinite(confidence) or confidence<.6:continue
        source=event["source_frame"]
        if type(source) is not int or source<0:raise ValueError("Annotation source_frame must be an integer")
        if not frames[0]<=source<=frames[-1]:continue
        point=bisect.bisect_left(frames,source)
        positions=[i for i in [point-1,point] if 0<=i<len(frames)]
        position=min(positions,key=lambda i:(abs(frames[i]-source),i))
        if not 6<=position<len(frames)-6:continue
        candidates.append(dict(position=position,source_frame=source,confidence=confidence,
                               event_id=str(event.get("event_id",index))))
    selected=[]
    for item in sorted(candidates,key=lambda x:(-x["confidence"],x["source_frame"],x["event_id"])):
        if len(selected)<3 and all(abs(item["position"]-x["position"])>=6 for x in selected):selected.append(item)
    return sorted(selected,key=lambda x:x["position"])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["validate","map"])
    p.add_argument("--input",required=True);p.add_argument("--annotations");p.add_argument("--output")
    a=p.parse_args()
    if a.action=="validate":
        rows=read_manifest(a.input);print(json.dumps(dict(windows=len(rows),with_events=sum(bool(r.get("keyframes")) for r in rows))))
        return
    if not a.annotations or not a.output:p.error("map requires --annotations and --output")
    annotations={}
    for line in Path(a.annotations).read_text().splitlines():
        if not line.strip():continue
        item=json.loads(line)
        if item["uuid"] in annotations:raise ValueError("Duplicate annotation UUID")
        annotations[item["uuid"]]=item
    rows=[];missing=0
    for line in Path(a.input).read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line);record=annotations.get(row["uuid"])
        if record is None:missing+=1
        row["keyframes"]=select_events(row,record or {})
        rows.append(row)
    output=Path(a.output)
    if output.exists():raise FileExistsError("Refusing to overwrite an existing manifest")
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name(output.name+".tmp")
    temporary.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    read_manifest(temporary)
    temporary.replace(output)
    print(json.dumps(dict(windows=len(rows),missing_annotations=missing,output=str(output))))


if __name__=="__main__":main()
