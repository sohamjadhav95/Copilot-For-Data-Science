"""Exercise Phase 2 in Chromium against an isolated workspace or the live Groq endpoint."""
import argparse
import json
import os
import tempfile
from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

from backend import agent, edits
from .e2e import local_server


async def fixture(prompt,dataset,selected,recent,refresh_output=False):
    if "Increase" in prompt:
        return edits.Plan.model_validate({"title":"Increase Accessories revenue by 15%","operations":[
            {"action":"multiply","column":"Revenue","value":1.15,"where":{"column":"Category","value":"Accessories"}}]})
    return agent.Artifact(type="artifact",intent="revise",title=selected["title"],markdown="Updated the dashboard to the current data.",**json.loads(selected["code"]))


def run(live,results):
    notes=[]
    def passed(note):
        notes.append(note)
        print("PASS",note,flush=True)
    with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{"COPILOT_STORAGE":tmp}):
        with (nullcontext() if live else patch.object(agent,"respond",side_effect=fixture)),sync_playwright() as pw:
            executable=os.getenv("DS_BROWSER")
            browser=pw.chromium.launch(executable_path=executable or None)
            page=browser.new_page(viewport={"width":1440,"height":900},device_scale_factor=1)
            errors=[]
            page.on("pageerror",lambda err:errors.append(str(err)))
            if results: results.mkdir(parents=True,exist_ok=True)
            with local_server() as port:
                url=f"http://127.0.0.1:{port}"
                page.goto(url)
                page.locator("#workspaces").click()
                page.locator("#session-list").get_by_role("button",name="Retail exploration").click()
                if page.locator("#rail").is_visible():page.locator("#close-rail").click()
                frame=page.frame_locator("#stage iframe")
                expect(frame.locator("#revenue")).to_contain_text("$")
                original_display=frame.locator("#revenue").inner_text()
                raw=frame.locator("#ds-source").text_content()
                original=json.loads(raw)
                cat=original["columns"].index("Category")
                rev=original["columns"].index("Revenue")
                expected=[float(Decimal(str(r[rev]))*Decimal("1.15")) if r[cat]=="Accessories" else r[rev] for r in original["rows"]]
                sid=next(s["id"] for s in page.request.get(url+"/api/sessions").json() if s["name"]=="Retail exploration")
                session=url+"/api/sessions/"+sid
                def workspace():return page.request.get(session).json()
                def data():return workspace()["datasets"][0]
                dsid=data()["id"]
                def revision_values(vid):
                    return [r["cells"][rev] for r in page.request.get(session+f"/datasets/{dsid}/rows",params={"revision":vid,"limit":200}).json()["rows"]]
                first=data()["revision"]
                page.locator("#prompt").fill("Increase Revenue by 15% for every row where Category equals Accessories. Leave the other categories unchanged.")
                page.locator("#send").click()
                expect(page.locator("#new-workspace")).to_be_enabled(timeout=240000)
                if page.locator("#notice").is_visible():raise AssertionError(page.locator("#notice").inner_text())
                dialog=page.locator("#dialog")
                expect(dialog).to_be_visible()
                expect(dialog.locator(".review-meta")).to_contain_text("48 affected rows")
                assert data()["revision"]==first
                expect(dialog.locator("del").first).to_be_visible()
                dialog.get_by_role("button",name="Next changes").click()
                expect(dialog.locator(".review-page")).to_contain_text("31–48")
                dialog.get_by_role("button",name="Previous changes").click()
                expect(dialog.locator(".review-page")).to_contain_text("1–30")
                if results:page.screenshot(path=results/"Review changes.png")
                dialog.get_by_role("button",name="Apply changes").click()
                expect(page.locator("#update-output")).to_have_text("Update to v2")
                second=data()["revision"]
                assert revision_values(second)==expected
                assert revision_values(first)==[r[rev] for r in original["rows"]]
                expect(frame.locator("#revenue")).to_have_text(original_display)
                passed("Reviewed 48 proposed edits, applied exactly 15%, and kept the original dashboard on v1")
                page.locator("#dataset-tab").click()
                page.locator("#show-compare").click()
                expect(page.locator("#diff-count")).to_contain_text("48 affected rows")
                expect(page.locator("#grid tbody tr")).to_have_count(60)
                assert page.locator("#grid del").count()==15
                if results:page.screenshot(path=results/"Dataset comparison.png")
                passed("Full-sheet comparison shows changed and unchanged records with original and revised values")
                page.locator("#show-sheet").click()
                page.locator("#search").fill("Accessories")
                expect(page.locator("#grid tbody tr")).to_have_count(48)
                page.get_by_role("button",name="Revenue",exact=True).click()
                first_row=page.locator("#grid tbody tr").first
                first_row.locator("td").nth(rev).dblclick()
                expect(page.locator("#cell-value")).to_be_focused()
                row_no=int(first_row.locator("th").inner_text())
                page.locator("#cell-value").fill("999")
                page.locator("#review-cell").click()
                expect(dialog).to_be_visible()
                expect(dialog.locator("h2")).to_have_text("Edit Revenue in row "+str(row_no))
                expect(dialog.locator("ins")).to_have_text("999")
                dialog.get_by_role("button",name="Discard",exact=True).click()
                expect(dialog).not_to_be_visible()
                assert data()["revision"]==second
                passed("Edited a filtered and sorted cell at source row "+str(row_no)+" and discarded the preview")
                page.locator("#output-tab").click()
                page.locator("#history-tab").click()
                page.locator("#update-output").click()
                expect(page.locator("#new-workspace")).to_be_enabled(timeout=240000)
                if page.locator("#notice").is_visible():raise AssertionError(page.locator("#notice").inner_text())
                expect(page.locator("#lineage")).to_have_text("Dataset v2")
                expect(page.locator("#revision-picker option")).to_have_count(2)
                new_data=json.loads(frame.locator("#ds-source").text_content())
                assert [r[rev] for r in new_data["rows"]]==expected
                page.locator("#show-code").click()
                expect(page.locator("#source-view")).to_contain_text("JavaScript")
                page.locator("#show-preview").click()
                page.locator("#revision-picker").select_option(index=1)
                expect(frame.locator("#revenue")).to_have_text(original_display)
                page.locator("#revision-picker").select_option(index=0)
                expect(page.locator("#lineage")).to_have_text("Dataset v2")
                expect(frame.locator("body")).to_be_visible()
                if results:page.screenshot(path=results/"Dashboard workspace.png")
                passed("Updated the dashboard to v2, inspected its source, and reopened its v1 output")
                page.locator("#dataset-tab").click()
                page.locator("#revision-picker").select_option(value=first)
                expect(page.locator("#restore")).to_be_visible()
                page.locator("#restore").click()
                expect(dialog).to_be_visible()
                expect(dialog.locator(".review-meta")).to_contain_text("48 affected rows")
                dialog.get_by_role("button",name="Apply changes").click()
                expect(page.locator("#revision-picker option:checked")).to_contain_text("v3")
                assert revision_values(data()["revision"])==revision_values(first)
                page.locator("#theme").click()
                expect(page.locator("html")).to_have_attribute("data-theme","dark")
                page.locator("#workspaces").click()
                expect(page.locator("#rail")).to_be_visible()
                page.locator("#close-rail").click()
                page.set_viewport_size({"width":390,"height":844})
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                passed("Restored v1 as v3 and checked session navigation, dark theme and a 390px viewport")
            with local_server(port):
                page.reload()
                expect(page.locator("#output-tab")).to_be_visible()
                page.locator("#dataset-tab").click()
                expect(page.locator("#revision-picker option")).to_have_count(3)
                expect(page.locator("#revision-picker option:checked")).to_contain_text("v3")
                expect(page.locator("#grid tbody tr")).to_have_count(60)
                passed("All three data versions and two dashboard versions survived server restart")
            assert not errors,errors
            browser.close()
    if results:(results/"phase2-results.json").write_text(json.dumps({"live":live,"checks":notes},indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--results",type=Path)
    options=parser.parse_args()
    run(options.live,options.results)
