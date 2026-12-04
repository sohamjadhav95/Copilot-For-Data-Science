import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from openpyxl import Workbook

from backend import data, storage
from backend.main import app


class WorkspaceAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {"COPILOT_STORAGE": self.tmp.name, "LLM_API_KEY": ""})
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.client.headers.update({"X-Workspace-Request": "1"})
        sid = self.client.post("/api/sessions", json={"name": "Verification"}).json()["id"]
        self.base = "/api/sessions/" + sid

    def upload(self, name, raw):
        return self.client.post(self.base+"/datasets", params={"name": name}, content=raw)

    def test_csv_without_provider_preserves_original_and_ids(self):
        raw = b'\xef\xbb\xbfID,City,Amount\r\n001,"New York, NY",10.5\r\n002,London,\r\n'
        did = self.upload("sales.csv", raw).json()["id"]
        result = self.client.get(self.base+f"/datasets/{did}/rows").json()
        self.assertEqual(result["rows"][0], {"index": 1, "cells": ["001", "New York, NY", 10.5]})
        self.assertIsNone(result["rows"][1]["cells"][2])
        with storage.connect() as db:
            self.assertEqual(db.execute("select original from datasets where id=?", (did,)).fetchone()[0], raw)

    def test_excel_and_json(self):
        book = Workbook()
        book.active.append(["Region", "Sales"])
        book.active.append(["West", 125])
        stream = io.BytesIO()
        book.save(stream)
        xls = (Path(__file__).parent / "fixtures" / "regional.xls").read_bytes()
        for name, raw in [("sheet.xls", xls), ("sheet.xlsx", stream.getvalue()), ("sheet.json", b'[{"Region":"West","Sales":125}]')]:
            with self.subTest(name=name):
                did = self.upload(name, raw).json()["id"]
                self.assertEqual(self.client.get(self.base+f"/datasets/{did}/rows").json()["rows"][0]["cells"], ["West",125])

    def test_invalid_import_atomic(self):
        for name, raw in [("bad.csv",b"A,A\n1,2"),("bad.csv",b"A,B\n1,2,3"),("empty.csv",b""),
("invalid.json",b'[{"A":[1,2]}]'),("duplicate.json",b'[{"A":1,"A":2}]'),
                          ("bad.xlsx",b"broken"),("big.csv",b"0"*(data.MAX_BYTES+1))]:
            with self.subTest(name=name):
                self.assertIn(self.upload(name,raw).status_code,[413,422])
        self.assertEqual(self.client.get(self.base).json()["datasets"],[])

    def test_sort_search_and_page(self):
        did = self.upload("a.csv",b"A,B\nwest,30\neast,100\nwest,15\nwest,\n").json()["id"]
        rows = self.client.get(self.base+f"/datasets/{did}/rows",params={"search":"weSt","sort":"B","limit":2}).json()
        self.assertEqual(rows["total"],3)
        self.assertEqual([r["index"] for r in rows["rows"]],[3,1])

    def test_provider_failure_keeps_work(self):
        did = self.upload("a.csv",b"A\n3\n").json()["id"]
        response = self.client.post(self.base+"/chat",json={"dataset_id":did,"prompt":"Make a dashboard"})
        self.assertEqual(response.status_code,503)
        self.assertEqual(self.client.get(self.base).json()["messages"][-1]["role"],"error")
        self.assertEqual(self.client.get(self.base+f"/datasets/{did}/rows").json()["total"],1)

    def test_session_scoping_and_request_origin(self):
        other = self.client.get("/api/sessions").json()[-1]["id"]
        saved = self.client.get("/api/sessions/"+other).json()
        self.assertEqual(self.client.get(self.base+"/datasets/"+saved["datasets"][0]["id"]+"/rows").status_code,404)
        self.assertEqual(self.client.get(self.base+"/frames/"+saved["revisions"][0]["id"]).status_code,404)
        self.assertEqual(self.client.post(self.base+"/datasets?name=a.csv",headers={"origin":"null"},content=b"A\n1").status_code,403)

    def test_source_calculations(self):
        cols, rows = data.parse_file("a.csv",b"Region,Sales\nWest,100\nEast,75\nWest,50\n")
        result=data.calculate(cols,rows,data.Calculation(operation="sum",column="Sales",group_by="Region"))
        self.assertEqual(result["groups"],[{"group":"West","value":150},{"group":"East","value":75}])
        with self.assertRaises(data.DataError):
            data.calculate(cols,rows,data.Calculation(operation="mean",column="Region"))

    def test_multicolumn_and_fuzzy_calculations(self):
        cols, rows = data.parse_file(
            "orders.csv",
            b"Country,Payment_Method,Revenue\nIndia,UPI,100\nIndia,Card,50\nIndia,UPI,25\nUSA,Card,200\n",
        )
        multi = data.calculate(cols, rows, data.Calculation(operation="sum", column="revenue", group_by=["country", "payment method"]))
        self.assertEqual(multi["group_by"], ["Country", "Payment_Method"])
        self.assertEqual(
            multi["groups"],
            [
                {"group": {"Country": "India", "Payment_Method": "UPI"}, "value": 125.0},
                {"group": {"Country": "India", "Payment_Method": "Card"}, "value": 50.0},
                {"group": {"Country": "USA", "Payment_Method": "Card"}, "value": 200.0},
            ],
        )
        csv_group = data.calculate(cols, rows, data.Calculation(operation="count", group_by="Country, Payment_Method"))
        self.assertEqual(csv_group["groups"][0]["value"], 2)
        with self.assertRaisesRegex(data.DataError, "Available columns"):
            data.calculate(cols, rows, data.Calculation(operation="sum", column="Nonexistent"))


if __name__ == "__main__":
    unittest.main()
