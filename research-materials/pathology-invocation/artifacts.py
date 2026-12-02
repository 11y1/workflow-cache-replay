"""Runcrate adapter and a separately implemented reader of the published JSON-LD evidence."""
import ast
import hashlib
import io
import json
from pathlib import Path

from rocrate.rocrate import ROCrate
from runcrate.report import dump_action, dump_crate_actions

FIELDS = ("invocation","times","inputs","outputs","mask")
KEYS = {"invocation":("action","step","instrument","types"),"times":("started","ended"),
        "inputs":("inputs",),"outputs":("outputs",)}
ENGINES = ("cwltool","streamflow")
STEPS = ("extract-tissue-low","extract-tissue-high","classify-tumor")


def encoded(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def as_list(value):
    return value if isinstance(value,list) else [value] if value is not None else []


def refs(node,key):
    return [v["@id"] for v in as_list(node.get(key))]


def read_graph(raw):
    return {r["@id"]:r for r in json.loads(raw)["@graph"]}


def parse_report(text):
    """Preserve the reported values, slot pointers, instrument types, times and action identities."""
    row={"step":None,"inputs":[],"outputs":[]}
    group=None
    for line in text.strip("\n").splitlines():
        if line.startswith("    "):
            if group not in ("inputs","outputs"):
                raise ValueError("unexpected value")
            value,*slots=line[4:].split(" <- ")
            row[group].append([value,sorted(slots)])
        else:
            key,_,value=line.strip().partition(":")
            value=value.strip()
            group=key
            if key=="instrument":
                tool,types=value.rsplit(" (",1)
                t=types[:-1]
                row.update(instrument=tool,types=sorted(ast.literal_eval(t) if t.startswith("[") else [t]))
            elif key in ("action","step","started","ended"):
                row[key]=value
            elif key not in ("inputs","outputs"):
                raise ValueError(f"unrecognized runcrate report field {key!r}")
    for key in ("inputs","outputs"):
        row[key].sort()
    expected=set(sum((list(t) for t in KEYS.values()),[]))
    if set(row)!=expected:
        raise ValueError("missing report field")
    return row


def graph_fields(idx,action,control,field):
    """Evaluate only the requested part of the archived action."""
    a=idx[action]
    if field=="times":
        return dict(started=a["startTime"],ended=a["endTime"])
    tool_id=refs(a,"instrument")[0]
    tool=idx[tool_id]
    if field=="invocation":
        return dict(action=action,step=refs(idx[control],"instrument")[0] if control else None,
                    instrument=tool_id,types=sorted(as_list(tool["@type"])))
    pred,slots={"inputs":("object","input"),"outputs":("result","output")}[field]
    allowed=set(refs(tool,slots))
    values=[]
    for key in refs(a,pred):
        obj=idx[key]
        values.append([str(obj.get("value",key)),sorted(allowed.intersection(refs(obj,"exampleOfWork")))])
    return {field:sorted(values)}


def graph_report(idx,action,control):
    """Independent full projection of the deposited graph, without the runcrate formatter."""
    return {k:v for field in KEYS for k,v in graph_fields(idx,action,control,field).items()}


def requests_for(folder,engine):
    meta=(folder/"ro-crate-metadata.json").read_bytes()
    idx=read_graph(meta)
    controls=[n for n in idx.values() if "ControlAction" in as_list(n.get("@type"))]
    parent=next(n["@id"] for n in idx.values() if "CreateAction" in as_list(n.get("@type"))
                and not any(n["@id"] in refs(c,"object") for c in controls))
    answer={}
    for role in STEPS:
        control=next(c for c in controls if refs(c,"instrument")[0].endswith(role))
        action=refs(control,"object")[0]
        obj,=refs(idx[action],"result")
        if idx[obj].get("sha1")!=obj or Path(obj).name!=obj:
            raise ValueError("expected content-addressed output")
        raw=(folder/obj).read_bytes()
        if hashlib.sha1(raw).hexdigest()!=obj: raise ValueError("published mask digest mismatch")
        if role!=STEPS[0] and obj not in refs(idx[parent],"result"):
            raise ValueError("published parent does not identify the same mask")
        answer[role]=dict(engine=engine,step=role,action=action,control=control["@id"],parent=parent,
                          file=obj,size=len(raw),graph_sha256=sha(meta),mask_sha256=sha(raw))
    return answer


def official(folder,req):
    raw=(folder/"ro-crate-metadata.json").read_bytes()
    if sha(raw)!=req["graph_sha256"]: raise ValueError("archive graph changed")
    crate=ROCrate(folder)
    stream=io.StringIO()
    dump_action(crate.get(req["action"]),control_action=crate.get(req["control"]),f=stream)
    return encoded(parse_report(stream.getvalue()))


def whole_report(folder):
    stream=io.StringIO()
    dump_crate_actions(folder,f=stream)
    return {r["action"]:r for part in stream.getvalue().strip().split("\n\n")
            if (r:=parse_report(part))}


def native_pair(folder,req):
    report=official(folder,req)
    mask=(folder/req["file"]).read_bytes()
    if sha(mask)!=req["mask_sha256"]: raise ValueError("changed source mask")
    return report,mask


def deliver(report,mask,out):
    out.mkdir(parents=True,exist_ok=False)
    (out/"invocation.json").write_bytes(report)
    (out/"mask.zip").write_bytes(mask)
    # The downstream client opens the two delivered files and consumes all their bytes.
    raw=(out/"invocation.json").read_bytes()
    obj=json.loads(raw)
    payload=(out/"mask.zip").read_bytes()
    return dict(action=obj["action"],step=obj["step"],report_sha256=sha(raw),mask_sha256=sha(payload),bytes=len(payload))


class Evidence:
    def __init__(self,folder,req,report_path,mask_path):
        self.folder,self.req,self.report_path,self.mask_path=folder,req,report_path,mask_path
        self.candidate=self.expected=self.raw_report=self.raw_mask=None
        self.read_bytes=0

    def prime(self):
        if self.expected is None:
            raw=(self.folder/"ro-crate-metadata.json").read_bytes()
            if sha(raw)!=self.req["graph_sha256"]: raise ValueError("changed source graph")
            self.raw_report=self.report_path.read_bytes()
            self.read_bytes+=len(raw)+len(self.raw_report)
            self.candidate=json.loads(self.raw_report)
            self.expected=read_graph(raw)

    def perform(self,action):
        if action=="mask":
            self.raw_mask=self.mask_path.read_bytes()
            self.read_bytes+=len(self.raw_mask)
            h=sha(self.raw_mask)
            return h==self.req["mask_sha256"],h
        self.prime()
        fields=graph_fields(self.expected,self.req["action"],self.req["control"],action)
        valid=all(self.candidate.get(k)==v for k,v in fields.items())
        if action=="invocation":
            valid &= self.candidate.keys()=={k for keys in KEYS.values() for k in keys}
        return bool(valid),sha(self.raw_report)
