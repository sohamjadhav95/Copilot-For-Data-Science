"""Run with python -m tests.e2e [--live] [--results PATH] [--save-workspace PATH]."""
import argparse
import json
import os
import re
import socket
import sqlite3
import tempfile
import threading
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import uvicorn
from playwright.sync_api import expect, sync_playwright

from backend.main import app

SALES = b"Region,Product,Revenue\nWest,Atlas,100\nEast,Atlas,75\nWest,Leaf,50\n"
DASHBOARD = ("Create an interactive sales dashboard with a revenue-by-region chart and a Region dropdown "
             "for All, West and East. Show total revenue as USD and recompute it when the region changes. "
             "Give the region dropdown the id region-filter and the total display the id total-revenue.")
MODIFY = ("Revise this dashboard. Add a product comparison chart with the heading Product comparison. "
          "Keep the region dropdown, total, chart, and existing element IDs.")


class Fixture(BaseHTTPRequestHandler):
    calls = []
    def log_message(self, *_args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fixture.calls.append(request["messages"])
        messages = request["messages"]
        context = json.loads(messages[1]["content"])
        prompt = context.get("current_request","Make a broken output" if "error" in context else "")
        if "unavailable" in prompt:
            self.send_response(503); self.end_headers(); return
        if "sql_schema" in context:
            result={"title":"Sales dashboard","design":"Compare revenue by region.",
                    "queries":[{"name":"sales","sql":"SELECT Region, Product, SUM(Revenue) AS Revenue FROM data GROUP BY Region,Product"}]}
        elif "analysis_results" in context:
            result={"html":'<h1>Sales</h1><select id="region-filter"><option>All</option><option>West</option><option>East</option></select><output id="total-revenue"></output>'
                    + ('<h2>Product comparison</h2>' if "Revise" in prompt else ''),"css":"output{font-weight:bold}",
                    "javascript":"const p=document.querySelector('select'); function show(){document.querySelector('output').textContent=ANALYSIS.tables.sales.filter(r=>p.value==='All'||r.Region===p.value).reduce((s,r)=>s+r.Revenue,0)}p.onchange=show;show();"}
            if "broken output" in prompt:result["javascript"]="throw new Error('Fixture initialization failure')"
        elif "combined revenue" in prompt:
            result = {"type":"calculate","queries":[{"operation":"sum","column":"Revenue"}]}
            if len(messages)>2:
                total = json.loads(messages[-1]["content"])["computed_results"][0]["value"]
                result = {"type":"markdown","markdown":f"The combined revenue is **\u0024{total:,.2f}**."}
        else:
            revised = "Revise" in prompt
            result = {"type":"artifact","intent":"revise" if revised else "create","title":"Sales dashboard",
                "markdown":"The dashboard shows the revenue for the selected region.",
                "html":'<h1>Sales</h1><select id="region-filter"><option>All</option><option>West</option><option>East</option></select><output id="total-revenue"></output>'
                    + ('<h2>Product comparison</h2>' if revised else ''),
                "css":"body{background:rgb(225,240,229)}button{color:purple}",
                "javascript":"""const pick=document.querySelector('select'); function draw(){
                const rows=DATA.rows.filter(r=>pick.value==='All'||r[0]===pick.value);
                document.querySelector('output').textContent='$'+rows.reduce((sum,r)=>sum+r[2],0).toFixed(2)}
                pick.onchange=draw;draw();"""}
            if "broken output" in prompt:
                result["javascript"]="throw new Error('Fixture initialization failure')"
        raw=json.dumps({"choices":[{"finish_reason":"stop","message":{"content":json.dumps(result)}}]}).encode()
        self.send_response(200);self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)


@contextmanager
def local_server(port=0):
    sock=socket.socket()
    sock.bind(("127.0.0.1",port))
    port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(app,log_level="error",ws="none"))
    thread=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
    thread.start()
    try:
        for _ in range(150):
            if server.started: break
            sleep(.04)
        if not server.started: raise RuntimeError("The test server could not start.")
        yield port
    finally:
        server.should_exit=True;thread.join(8);sock.close()


def run(args):
    started=monotonic()
    checks=[]
    def passed(label, detail=""):
        checks.append({"scenario":label,"observed":detail})
        print("PASS",label,detail,flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        env={"COPILOT_STORAGE":tmp}
        fixture=None
        if args.live:
            if not os.environ.get("LLM_API_KEY"):
                raise RuntimeError("Set LLM_API_KEY in .env before the live test.")
        else:
            Fixture.calls.clear()
            fixture=ThreadingHTTPServer(("127.0.0.1",0),Fixture)
            threading.Thread(target=fixture.serve_forever,daemon=True).start()
            env.update(LLM_BASE_URL=f"http://127.0.0.1:{fixture.server_port}/v1",LLM_API_KEY="local-test",LLM_MODEL="fixture")
        try:
            with patch.dict(os.environ,env), sync_playwright() as pw:
                launch={"headless":True}
                if os.getenv("DS_BROWSER"):launch["executable_path"]=os.environ["DS_BROWSER"]
                browser=pw.chromium.launch(**launch)
                page=browser.new_page(viewport={"width":1440,"height":970},device_scale_factor=1)
                page.set_default_timeout(12000)
                errors=[]
                page.on("pageerror",lambda error:errors.append(str(error)))
                with local_server() as port:
                    url=f"http://127.0.0.1:{port}"
                    page.goto(url)
                    page.locator("#workspaces").click()
                    page.locator("#session-list").get_by_role("button",name="Retail exploration").click()
                    if page.locator("#rail").is_visible():page.locator("#close-rail").click()
                    sample=page.frame_locator("#stage iframe")
                    expect(sample.locator("#revenue")).to_contain_text("$")
                    full=sample.locator("#revenue").inner_text()
                    sample.locator("#region").select_option(label="West")
                    expect(sample.locator("#revenue")).not_to_have_text(full)
                    sample.get_by_role("button",name="Quarter",exact=True).click()
                    expect(sample.locator("#trend-period")).to_have_text("Quarterly gross sales")
                    passed("Bundled sample boots and filters",full)
                    if args.results:
                        args.results.mkdir(exist_ok=True,parents=True)
                        page.screenshot(path=args.results/"sample-workspace.png")
                    page.locator("#workspaces").click()
                    page.locator("#new-workspace").click()
                    page.get_by_label("Workspace name",exact=True).fill("Regional sales analysis")
                    page.get_by_role("button",name="Create workspace").click()
                    expect(page.locator("#workspace-name")).to_have_text("Regional sales analysis")
                    page.locator("#file").set_input_files({"name":"regional_sales.csv","mimeType":"text/csv","buffer":SALES})
                    expect(page.locator("#sheet-size")).to_have_text("3 rows · 3 columns")
                    page.locator("#search").fill("West")
                    expect(page.locator("#grid tbody tr")).to_have_count(2)
                    page.get_by_role("button",name="Revenue",exact=True).click()
                    expect(page.locator("#grid tbody tr").first).to_contain_text("50")
                    page.locator("#search").fill("")
                    if fixture: assert not Fixture.calls
                    passed("CSV import, numeric sorting and filtering","3 rows; West amounts 50 and 100")
                    def ask(text):
                        for attempt in range(2):
                            page.locator("#prompt").fill(text)
                            page.locator("#send").click()
                            expect(page.locator("#new-workspace")).to_be_enabled(timeout=300000)
                            notice = page.locator("#notice")
                            if not args.live or attempt or not notice.is_visible():
                                break
                            cooldown = re.search(r"rate limit\. Try again in (\d+) seconds", notice.inner_text())
                            if not cooldown or int(cooldown[1]) > 60:
                                break
                            print("Groq cooldown; retrying the same request once.", flush=True)
                            sleep(int(cooldown[1]) + 2)
                    def successful():
                        if page.locator("#notice").is_visible():
                            raise AssertionError(page.locator("#notice").inner_text())
                    ask("What is the combined revenue across all rows? Use the calculation tool to get the sum.")
                    successful()
                    expect(page.locator(".markdown-output")).to_contain_text("225")
                    passed("Markdown analysis","Computed total 225")
                    parent_background = page.evaluate("getComputedStyle(document.body).backgroundColor")
                    ask(DASHBOARD);successful()
                    frame=page.frame_locator("#stage iframe")
                    total=frame.locator("#total-revenue")
                    expect(total).to_contain_text("225")
                    # The visible label may differ from the option value.
                    west=frame.locator("#region-filter option").filter(has_text=re.compile("West",re.I)).first.get_attribute("value")
                    if west is None: frame.locator("#region-filter").select_option(label="West")
                    else: frame.locator("#region-filter").select_option(value=west)
                    expect(total).to_contain_text("150")
                    east = frame.locator("#region-filter option").filter(has_text=re.compile("East",re.I)).first
                    frame.locator("#region-filter").select_option(value=east.get_attribute("value") or east.inner_text())
                    expect(total).to_contain_text("75")
                    if args.live:
                        assert frame.locator("svg,canvas,[role=img]").count() or frame.get_by_text(re.compile("revenue chart",re.I)).count()
                    passed("Generated dashboard and region filter","All = 225; West = 150; East = 75")
                    element=page.locator("#stage iframe")
                    assert element.get_attribute("sandbox")=="allow-scripts"
                    rev_url=element.get_attribute("src")
                    policy=page.request.get(url+rev_url).headers["content-security-policy"]
                    assert "connect-src 'none'" in policy and "sandbox allow-scripts" in policy
                    assert page.evaluate("getComputedStyle(document.body).backgroundColor")==parent_background
                    opaque=frame.locator("body").evaluate("(b)=>{try{return window.parent.document.title}catch(e){return e.name}}")
                    assert opaque=="SecurityError"
                    passed("Browser iframe isolation","Opaque origin; parent DOM access denied")
                    ask(MODIFY);successful()
                    expect(page.frame_locator("#stage iframe").get_by_text("Product comparison",exact=True).first).to_be_visible()
                    expect(page.locator('#revision-picker option[value]:not([value^="m"])')).to_have_count(2)
                    expect(page.locator("#revision-picker option:checked")).to_contain_text("v2 ·")
                    page.locator("#revision-picker").select_option(index=1)
                    expect(page.frame_locator("#stage iframe").locator("#total-revenue")).to_contain_text("225")
                    expect(page.frame_locator("#stage iframe").get_by_text("Product comparison",exact=True)).to_have_count(0)
                    page.locator("#revision-picker").select_option(index=0)
                    restored = page.frame_locator("#stage iframe")
                    expect(restored.get_by_text("Product comparison",exact=True).first).to_be_visible()
                    expect(restored.locator("#total-revenue")).to_contain_text("225")
                    passed("Revision and historical reopening","One dashboard, two versions")
                    if args.results:
                        page.screenshot(path=args.results/"generated-dashboard.png")
                    # Import a different file and reopen the prior output. Changing the active
                    # spreadsheet must not replace the data bound to a saved dashboard.
                    page.locator("#file").set_input_files({"name":"second.json","mimeType":"application/json","buffer":b'[{"Region":"West","Revenue":999}]'})
                    expect(page.locator("#sheet-size")).to_have_text("1 row · 2 columns")
                    page.locator("#output-tab").click()
                    expect(page.frame_locator("#stage iframe").locator("#total-revenue")).to_contain_text("225")
                    expect(page.locator("#output-foot")).to_contain_text("regional_sales.csv")
                    page.locator("#dataset-tab").click()
                    page.locator("#workspaces").click()
                    page.locator("#dataset-select").select_option(label="regional_sales.csv")
                    page.locator("#close-rail").click()
                    expect(page.locator("#sheet-size")).to_contain_text("3 rows")
                    page.locator("#output-tab").click()
                    passed("Historical data binding","Saved report keeps 225 after importing a second dataset worth 999")
                    if fixture:
                        original=page.locator("#stage iframe").get_attribute("src")
                        ask("Make a broken output")
                        expect(page.locator("#notice")).to_contain_text("failed to initialize")
                        assert page.locator("#stage iframe").get_attribute("src")==original
                        ask("Simulate unavailable provider")
                        expect(page.locator("#notice")).to_contain_text("503")
                        expect(page.locator('#revision-picker option[value]:not([value^="m"])')).to_have_count(2)
                        page.locator("#dataset-tab").click()
                        expect(page.locator("#grid tbody tr")).to_have_count(3)
                        passed("Failed generation and provider outage","Last good version and spreadsheet still available")
                    else:
                        assert not errors, errors
                    page.set_viewport_size({"width":390,"height":844})
                    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                    page.locator("#dataset-tab").click()
                    expect(page.locator("#sheet-size")).to_contain_text("3 rows")
                    passed("Mobile layout","390px viewport; data tab works")
                with local_server(port):
                    page.reload()
                    expect(page.locator("#workspace-name")).to_have_text("Regional sales analysis")
                    expect(page.locator('#revision-picker option[value]:not([value^="m"])')).to_have_count(2)
                    expect(page.frame_locator("#stage iframe").locator("#total-revenue")).to_contain_text("225")
                    passed("Reopen after server restart","Session, data and dashboard history persisted")
                browser.close()
            if args.save_workspace:
                args.save_workspace.parent.mkdir(parents=True,exist_ok=True)
                with args.save_workspace.open("xb"):
                    pass
                with closing(sqlite3.connect(Path(tmp)/"workspace.sqlite3")) as src, closing(sqlite3.connect(args.save_workspace)) as dest:
                    src.backup(dest)
        finally:
            if fixture:fixture.shutdown();fixture.server_close()
    if args.results:
        (args.results/"results.json").write_text(json.dumps({"live_provider":args.live,"elapsed_seconds":round(monotonic()-started,1),"checks":checks},indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--results",type=Path)
    parser.add_argument("--save-workspace",type=Path)
    run(parser.parse_args())
