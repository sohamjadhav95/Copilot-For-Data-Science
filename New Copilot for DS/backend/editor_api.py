"""Review and commit a dataset change against a specific base revision."""
import json

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from . import auth, edits, storage
from .data import DataError

router = APIRouter(prefix="/api/sessions/{sid}")


def _check_owner(db, sid: str, user_id: str) -> None:
    if not db.execute("select 1 from sessions where id=? and user_id=?", (sid, user_id)).fetchone():
        raise HTTPException(404, "Workspace not found.")


def require_version(db, sid, did, vid=None):
    v = storage.version(db,sid,did,vid)
    if not v:
        raise HTTPException(404,"Dataset version not found in this workspace.")
    return v


def proposal(db, sid, pid):
    row = db.execute("""select p.* from proposals p join datasets d on p.dataset_id=d.id
                        where d.session_id=? and p.id=?""",(sid,pid)).fetchone()
    if not row:
        raise HTTPException(404,"Edit proposal not found.")
    return row


def prepare(db, sid, did, base, title, operations=None, restore=None):
    current = require_version(db,sid,did)
    if current["id"] != base:
        raise HTTPException(409,"The sheet has a newer version. Reopen Current and review the edit again.")
    before = storage.snapshot(db,current)
    after = storage.snapshot(db,require_version(db,sid,did,restore)) if restore else edits.execute(before,operations)
    patch = edits.delta(before,after)
    if not any(patch.values()):
        raise DataError("No values or row positions would change. Check the target and requested value.")
    count = edits.differences(before,after,limit=0)["affected"]
    pid = storage.uid()
    db.execute("""insert into proposals(id,dataset_id,base,title,patch,affected,state)
                  values(?,?,?,?,?,?,'pending')""",(pid,did,base,title,json.dumps(patch,allow_nan=False),count))
    storage.message(db,sid,"proposal",title,pid)
    return {"type":"edit","proposal":pid}


class ManualEdit(BaseModel):
    base: str
    plan: edits.Plan


class Restore(BaseModel):
    base: str
    target: str


@router.post("/datasets/{did}/proposals")
def preview_manual(sid:str, did:str, body:ManualEdit, user:dict=Depends(auth.current_user)):
    with storage.connect() as db:
        db.execute("begin immediate")
        _check_owner(db, sid, user["id"])
        return prepare(db,sid,did,body.base,body.plan.title,body.plan.operations)


@router.post("/datasets/{did}/restore")
def preview_restore(sid:str, did:str, body:Restore, user:dict=Depends(auth.current_user)):
    with storage.connect() as db:
        db.execute("begin immediate")
        _check_owner(db, sid, user["id"])
        target = require_version(db,sid,did,body.target)
        return prepare(db,sid,did,body.base,f"Restore dataset v{target['number']}",restore=body.target)


@router.get("/datasets/{did}/compare")
def compare(sid:str, did:str, before:str, after:str, offset:int=Query(0,ge=0), limit:int=Query(60,ge=1,le=200), changes_only:bool=False, user:dict=Depends(auth.current_user)):
    with storage.connect() as db:
        _check_owner(db, sid, user["id"])
        left = storage.snapshot(db,require_version(db,sid,did,before))
        right = storage.snapshot(db,require_version(db,sid,did,after))
    return edits.differences(left,right,offset,limit,not changes_only)


@router.get("/proposals/{pid}")
def preview(sid:str, pid:str, offset:int=Query(0,ge=0), limit:int=Query(30,ge=1,le=100), user:dict=Depends(auth.current_user)):
    with storage.connect() as db:
        _check_owner(db, sid, user["id"])
        p = proposal(db,sid,pid)
        base = require_version(db,sid,p["dataset_id"],p["base"])
        current = require_version(db,sid,p["dataset_id"])
        if p["state"] == "discarded":
            raise HTTPException(409,"This proposal was discarded.")
        before = storage.snapshot(db,base)
        if p["saved_version"]:
            after = storage.snapshot(db,require_version(db,sid,p["dataset_id"],p["saved_version"]))
        else:
            after = edits.replay(before.clone(),json.loads(p["patch"]))
        return {**edits.differences(before,after,offset,limit),"title":p["title"],"base_number":base["number"],
                "name":base["name"],"state":p["state"],"stale":p["base"]!=current["id"],"dataset_id":p["dataset_id"]}


@router.post("/proposals/{pid}/discard")
def discard(sid:str,pid:str, user:dict=Depends(auth.current_user)):
    with storage.connect() as db:
        db.execute("begin immediate")
        _check_owner(db, sid, user["id"])
        p = proposal(db,sid,pid)
        if p["state"] == "applied":
            raise HTTPException(409,"This change has already been saved.")
        db.execute("update proposals set state='discarded', patch=null where id=?",(pid,))
        return {"state":"discarded"}


@router.post("/proposals/{pid}/apply")
def apply(sid:str,pid:str, user:dict=Depends(auth.current_user)):
    with storage.connect() as db:
        db.execute("begin immediate")
        _check_owner(db, sid, user["id"])
        p = proposal(db,sid,pid)
        if p["state"] == "applied":
            return {"state":"applied","revision":p["saved_version"]}
        if p["state"] != "pending":
            raise HTTPException(409,"This proposal was discarded.")
        current = require_version(db,sid,p["dataset_id"])
        if current["id"] != p["base"]:
            raise HTTPException(409,"This preview is out of date. Review a new edit against the current sheet.")
        sheet = edits.replay(storage.snapshot(db,current),json.loads(p["patch"]))
        vid = storage.save_version(db,p,current,sheet,p["patch"])
        db.execute("update proposals set state='applied',saved_version=?,patch=null where id=?",(vid,pid))
    storage.log_event(user["id"], "dataset_edit_applied", session_id=sid, detail=p["title"])
    return {"state":"applied","revision":vid}
