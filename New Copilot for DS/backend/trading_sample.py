"""Install the supplied trading reference as an independent, reopenable example session."""
import csv
import html
import io
import json

from . import edits, storage
from .agent import Artifact
from .data import profile


def seed(user_id: str = storage.LOCAL_USER_ID):
    sid = "trading-reference" if user_id == storage.LOCAL_USER_ID else f"trading-{user_id[:16]}"
    folder = storage.ROOT/"example"/"trading"
    with storage.connect() as db:
        db.execute("begin immediate")
        if db.execute("select id from sessions where id=?", (sid,)).fetchone():
            return
        raw = (folder/"trades.csv").read_bytes()
        table = csv.DictReader(io.StringIO(raw.decode("utf-8")))
        columns = table.fieldnames
        records = [{**r,"profit_inr":float(r["profit_inr"]),"lots":float(r["lots"])} for r in table]
        rows = [[r[c] for c in columns] for r in records]
        db.execute("insert into sessions(id,name,user_id) values(?,?,?)",(sid,f"Trading Log Analysis ({len(rows)} trades)",user_id))
        did,v1 = storage.add_data(db,sid,"01_01_2007-03_07_2025.csv",raw,columns,rows,profile(columns,rows))
        original = storage.version(db,sid,did,v1)
        first = storage.snapshot(db,original)
        after = first.clone()
        after.rows = {key:r for key,r in after.rows.items() if not (r[4]=="sl" and r[6]<-100)}
        v2 = storage.save_version(db,{"title":"Filtered SL"},original,after,json.dumps(edits.delta(first,after)))
        session = json.loads((folder/"session.json").read_text(encoding="utf-8"))
        markup = (folder/"dashboard.html").read_text(encoding="utf-8")
        css = (folder/"dashboard.css").read_text(encoding="utf-8")
        script = (folder/"dashboard.js").read_text(encoding="utf-8")
        baseline = json.dumps([{k:r[k] for k in ("type","profit_inr")} for r in records],separators=(",",":"))
        revisions = {}
        base = None
        for i,art in enumerate(session["artifacts"],1):
            spec = Artifact(type="artifact",intent="create" if i==1 else "revise",title=art["title"],markdown=art["subtitle"],
                            css=css,html=markup.replace("ART_TITLE",html.escape(art["title"])),
                            javascript=script.replace("ART_MODE",json.dumps(art["mode"])).replace("ART_VERSION",json.dumps(art["datasetVersion"])).replace("ORIGINAL",baseline))
            rid=storage.create_revision(db,sid,v1 if art["datasetVersion"]=="v1" else v2,spec,base)
            db.execute("update revisions set state='ready',version=?,code=json_set(code,'$.display_label',?) where id=?",
                       (i,art["label"],rid))
            base=storage.revision(db,sid,rid)
            revisions[art["id"]]=rid
        for m in session["messages"]:
            storage.message(db,sid,m["role"],m["body"],revisions.get(m["artifact"]))
