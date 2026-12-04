import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import agent, edits, storage
from backend.main import app


class Editing(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, {"COPILOT_STORAGE":temp.name,"LLM_API_KEY":""})
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
        self.client.headers.update({"X-Workspace-Request":"1"})
        self.sid = self.client.post("/api/sessions",json={"name":"Edits"}).json()["id"]
        self.base = "/api/sessions/"+self.sid
        self.raw = b"Product,Category,Revenue,Units\nDock,Accessories,100,2\nDisplay,Hardware,200,4\nCable,Accessories,50,1\n"
        self.did = self.client.post(self.base+"/datasets?name=store.csv",content=self.raw).json()["id"]
        self.ds = self.base+"/datasets/"+self.did
        self.original = self.head()["revision"]

    def head(self):
        return self.client.get(self.base).json()["datasets"][0]

    def preview(self,ops,base=None):
        return self.client.post(self.ds+"/proposals",json={"base":base or self.head()["revision"],
                                                         "plan":{"title":"Store update","operations":ops}})

    def apply(self,pid):
        return self.client.post(self.base+"/proposals/"+pid+"/apply")

    def values(self,revision=None):
        page=self.client.get(self.ds+"/rows",params={"revision":revision} if revision else {}).json()
        return [row["cells"] for row in page["rows"]]

    def test_compound_delta_apply_restore(self):
        operations=[{"action":"multiply","column":"Revenue","value":1.1,"where":{"column":"Category","value":"Accessories"}},
                    {"action":"delete","where":{"column":"Product","value":"Display"}},
                    {"action":"append","values":{"Product":"Pen","Revenue":12,"Units":1,"Category":"Accessories"}},
                    {"action":"derive","column":"Price","left":"Revenue","operator":"/","right":"Units"}]
        pid=self.preview(operations).json()["proposal"]
        self.assertEqual(self.head()["number"],1)
        self.assertEqual(self.values()[0][2],100)
        result=self.apply(pid).json()
        self.assertEqual(self.apply(pid).json(),result)
        self.assertEqual(self.values(),[["Dock","Accessories",110,2,55],["Cable","Accessories",55,1,55],["Pen","Accessories",12,1,12]])
        original_rows=self.values(self.original)
        self.assertEqual(original_rows[1][0],"Display")
        diff=self.client.get(self.ds+"/compare",params={"before":self.original,"after":result["revision"]}).json()
        self.assertEqual([r["status"] for r in diff["rows"]],["changed","removed","changed","added"])
        only=self.client.get(self.ds+"/compare",params={"before":self.original,"after":result["revision"],"changes_only":True}).json()
        self.assertEqual(len(only["rows"]),4)
        undo=self.client.post(self.ds+"/restore",json={"base":result["revision"],"target":self.original}).json()["proposal"]
        self.apply(undo).raise_for_status()
        self.assertEqual(self.values(),original_rows)
        self.assertEqual(self.head()["number"],3)
        self.assertEqual(self.values(result["revision"])[0][2],110)
        with storage.connect() as db:
            self.assertEqual(db.execute("select original from datasets where id=?",(self.did,)).fetchone()[0],self.raw)

    def test_stale_and_discarded_proposals(self):
        action=[{"action":"set","row":1,"column":"Revenue","value":120}]
        p,q,discard=[self.preview(action).json()["proposal"] for _ in range(3)]
        self.client.post(self.base+"/proposals/"+discard+"/discard").raise_for_status()
        self.assertEqual(self.apply(discard).status_code,409)
        self.apply(p).raise_for_status()
        self.assertEqual(self.apply(q).status_code,409)
        self.assertEqual(self.preview(action,self.original).status_code,409)
        self.assertEqual(self.head()["number"],2)

    def test_invalid_batch_does_not_commit(self):
        for bad in [{"action":"set","all":True,"column":"Revenue","value":"oops"},
                    {"action":"derive","column":"Ratio","left":"Revenue","operator":"/","right":0},
                    {"action":"delete"},{"action":"set","row":99,"column":"Revenue","value":1},
                    {"action":"set","all":True,"where":{"column":"Product","value":"Dock"},"column":"Units","value":9}]:
            with self.subTest(bad=bad):
                r=self.preview([{"action":"add","column":"Revenue","value":4,"all":True},bad])
                self.assertEqual(r.status_code,422,r.text)
        self.assertEqual(self.values()[0][2],100)
        self.assertEqual(self.head()["number"],1)

    def test_sort_filter_null_fill_and_stable_comparison(self):
        pid=self.preview([{"action":"sort","column":"Revenue","descending":True}]).json()["proposal"]
        vid=self.apply(pid).json()["revision"]
        diff=self.client.get(self.ds+"/compare",params={"before":self.original,"after":vid}).json()
        self.assertEqual([r["status"] for r in diff["rows"]],["moved","moved","unchanged"])
        only=self.client.get(self.ds+"/compare",params={"before":self.original,"after":vid,"changes_only":True}).json()
        self.assertEqual([r["status"] for r in only["rows"]],["moved","moved"])
        ops=[{"action":"keep","where":{"column":"Revenue","op":"gte","value":100}},
             {"action":"set","row":2,"column":"Revenue","value":None},
             {"action":"set","where":{"column":"Revenue","op":"missing"},"column":"Revenue","value":90}]
        self.apply(self.preview(ops).json()["proposal"]).raise_for_status()
        self.assertEqual([r[2] for r in self.values()],[200,90])

    def test_provider_proposes_and_dashboard_pins_exact_data(self):
        plan=edits.Plan.model_validate({"title":"Increase row one","operations":[{"action":"multiply","column":"Revenue","row":1,"value":1.1}]})
        with patch.object(agent,"respond",return_value=plan):
            response=self.client.post(self.base+"/chat",json={"prompt":"Increase revenue in row 1 by 10%","dataset_id":self.did}).json()
        update=self.apply(response["proposal"]).json()["revision"]
        art=agent.Artifact(type="artifact",intent="create",title="Data",markdown="Data",html="<p>Data</p>",css="",javascript="")
        with storage.connect() as db:
            first=storage.create_revision(db,self.sid,self.original,art,published=True)
            second=storage.create_revision(db,self.sid,update,art,published=True)
        import json,re
        for rid,want in [(first,100),(second,110)]:
            html=self.client.get(self.base+"/frames/"+rid).text
            payload=json.loads(re.search(r'id="ds-source">(.*?)</script>',html).group(1))
            self.assertEqual(payload["rows"][0][2],want)
        other=self.client.get("/api/sessions").json()[-1]["id"]
        self.assertEqual(self.client.post("/api/sessions/"+other+"/proposals/"+response["proposal"]+"/apply").status_code,404)

    def test_dashboard_refresh_keeps_logical_identity(self):
        art=agent.Artifact(type="artifact",intent="create",title="Sales",markdown="Sales",html="<p>Sales</p>",css="",javascript="")
        with storage.connect() as db:
            rid=storage.create_revision(db,self.sid,self.original,art,published=True)
        vid=self.apply(self.preview([{"action":"add","column":"Revenue","row":1,"value":10}]).json()["proposal"]).json()["revision"]
        request={"prompt":"Update the dashboard","dataset_id":self.did,"dataset_revision":vid,"revision_id":rid,"refresh_output":True}
        with patch.object(agent,"respond",return_value=art):
            new=self.client.post(self.base+"/chat",json=request).json()["revision"]
        self.client.post(self.base+"/frames/"+new+"/ready").raise_for_status()
        revisions=self.client.get(self.base).json()["revisions"]
        self.assertEqual(len({r["artifact_id"] for r in revisions}),1)
        self.assertEqual(revisions[-1]["data_revision"],vid)
        self.assertEqual(self.client.post(self.base+"/chat",json=request).status_code,409)

    def test_checkpoint_and_old_draft_after_restart(self):
        for _ in range(25):
            pid=self.preview([{"action":"add","row":1,"column":"Revenue","value":1}]).json()["proposal"]
            self.apply(pid).raise_for_status()
        storage.init()
        self.assertEqual(self.head()["number"],26)
        self.assertEqual(self.values()[0][2],125)
        self.assertEqual(self.values(self.original)[0][2],100)
        checkpoint=self.head()["history"][1]["id"]
        self.assertEqual(self.values(checkpoint)[0][2],124)

    def test_existing_p1_database_upgrades_twice(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{"COPILOT_STORAGE":tmp}):
            db=sqlite3.connect(Path(tmp)/"workspace.sqlite3")
            with db:
                db.executescript("""
                create table sessions(id text primary key,name text,created text);
                create table datasets(id text primary key,session_id text,revision text unique,name text,original blob,
                    columns_json text,rows_json text,profile_json text,row_count int,created text);
                create table revisions(id text primary key,artifact_id text,session_id text,data_revision text,title text,
                    code text,explanation text,base text,version int,state text,created text);
                insert into sessions values('s','Old session','');
                insert into datasets values('d','s','v','legacy.csv',X'41','["A"]','[[42]]','[{"name":"A","type":"number"}]',1,'');
                insert into revisions values('r','a','s','v','Legacy','{"html":"<p>42</p>","css":"","javascript":""}','ok',null,1,'ready','');
                """)
            db.close()
            storage.init();storage.init()
            ws=self.client.get("/api/sessions/s").json()
            self.assertEqual(ws["revisions"][0]["data_revision"],"v")
            self.assertEqual(len(ws["datasets"][0]["history"]),1)
            self.assertIn("[[42]]",self.client.get("/api/sessions/s/frames/r").text)
