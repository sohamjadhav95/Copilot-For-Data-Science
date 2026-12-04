"""Run live Groq dashboard checks in disposable workspaces using synthetic records."""
import argparse
import csv
import io
import json
import os
import re
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

from .e2e import local_server

SALES = """Region,Product,Revenue_USD,Units
North,Desk lamp,2480,62
West,Desk lamp,2160,54
East,Desk lamp,1720,43
North,Notebook,480,80
West,Notebook,576,96
East,Notebook,408,68
North,Pen case,760,38
West,Pen case,920,46
East,Pen case,520,26
North,Monitor stand,3060,51
West,Monitor stand,2340,39
East,Monitor stand,1860,31
"""
SUPPORT = """Team,Priority,Ticket_ID,Resolution_hours
Platform,High,901,5
Product,Normal,902,18
Billing,Normal,903,26
Product,High,904,3
Platform,Low,905,42
Billing,High,906,8
Platform,Normal,907,16
Product,Low,908,32
Billing,Low,909,35
Platform,High,910,7
Product,Normal,911,20
Billing,High,912,
"""
CASES = {"sales":("Merchandising review","regional_sales.csv",SALES),
         "support":("Support operations","support_tickets.csv",SUPPORT)}


def send(page, prompt):
    page.locator("#prompt").fill(prompt)
    for attempt in range(3):
        page.locator("#send").click()
        expect(page.locator("#workspaces")).to_be_enabled(timeout=300000)
        notice = page.locator("#notice")
        if not notice.is_visible():
            return
        detail = notice.inner_text()
        retry = re.search(r"rate limit\. Try again in (\d+) seconds", detail)
        if not retry or int(retry[1]) > 120 or attempt == 2:
            raise AssertionError(detail)
        time.sleep(int(retry[1]) + 1)


def check_case(page, url, key, results):
    title, filename, content = CASES[key]
    page.goto(url)
    page.locator("#workspaces").click()
    page.locator("#new-workspace").click()
    page.get_by_label("Workspace name", exact=True).fill(title)
    page.get_by_role("button", name="Create workspace").click()
    expect(page.locator("#workspace-name")).to_have_text(title)
    page.locator("#file").set_input_files({"name": filename, "mimeType": "text/csv", "buffer": content.encode()})
    expect(page.locator("#grid tbody tr")).to_have_count(12)

    if key == "sales":
        task = "Build a light editorial sales dashboard. Show total revenue in dollars and total units. Filter by Region."
        group, choice, attribute = "Region", "West", "Revenue_USD"
        measure = "total revenue in whole dollars"
    else:
        task = "Build a light editorial support dashboard. Show ticket counts and average resolution hours. Filter by Team."
        group, choice, attribute = "Team", "Product", None
        measure = "ticket count"
    # The selectors are explicit acceptance criteria for this test request, never global page constraints.
    prompt = f"{task} Include a native {group} dropdown with id scope and put the selected {measure} in an element with id total."
    rows = list(csv.DictReader(io.StringIO(content)))

    def expected(records):
        return sum(int(row[attribute]) for row in records) if attribute else len(records)

    def check_display(frame, selected):
        total = frame.locator("#total")
        expect(total).to_be_visible()
        pattern = "".join(f"{digit},?" for digit in str(expected(selected)))
        expect(total).to_have_text(re.compile(rf"(?<![\d.,]){pattern}(?:\.00)?(?![\d.])"))

    send(page, prompt)
    frame = page.frame_locator("#stage iframe")
    initial = json.loads(frame.locator("#analysis-results").text_content())
    assert initial["source_rows"] == len(rows)
    check_display(frame, rows)
    scope = frame.locator("select#scope")
    all_value = scope.input_value()
    choice_option = scope.locator("option").filter(has_text=choice).first
    scope.select_option(value=choice_option.get_attribute("value") or choice_option.inner_text())
    check_display(frame, [r for r in rows if r[group] == choice])
    scope.select_option(value=all_value)
    check_display(frame, rows)
    page.screenshot(path=results / f"{key}-light.png")
    first = page.locator("#stage iframe").get_attribute("src")

    send(page, "Redesign this as a dark operations console. Keep the same numbers and give it a different layout.")
    frame = page.frame_locator("#stage iframe")
    assert json.loads(frame.locator("#analysis-results").text_content()) == initial
    backgrounds = frame.locator("body").evaluate("""b => [b,...b.querySelectorAll('main,section,header,div')]
        .filter(e => e.getBoundingClientRect().width > 300 && e.getBoundingClientRect().height > 90)
        .map(e => getComputedStyle(e).backgroundColor)""")
    colors = [re.fullmatch(r"rgb\((\d+), (\d+), (\d+)\)", value) for value in backgrounds]
    assert any(sum(map(int, c.groups())) < 295 for c in colors if c), backgrounds
    page.screenshot(path=results / f"{key}-dark.png")
    picker = page.locator("#revision-picker")
    expect(picker.locator("option")).to_have_count(2)
    picker.select_option(index=1)
    expect(page.locator("#stage iframe")).to_have_attribute("src", first)
    check_display(page.frame_locator("#stage iframe"), rows)
    page.locator("#history-tab").click()
    page.locator(".measure-link").filter(has_text="Calculations").click()
    expect(page.locator("#dialog")).to_contain_text("12 source rows")

    source = page.request.get(url + first.replace("/frames/", "/outputs/") + "/code").json()
    (results / f"{key}-checks.json").write_text(json.dumps({
        "prompt": prompt, "plan": source["analysis"]["plan"], "results": initial,
        "all": expected(rows), choice: expected([r for r in rows if r[group] == choice])
    }, indent=2), encoding="utf-8")
    print(f"PASS {key}: aggregate, {choice} filter, redesign, saved version and calculations", flush=True)


def run(which, results):
    results.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"COPILOT_STORAGE": tmp}), sync_playwright() as pw, local_server() as port:
        browser = pw.chromium.launch(executable_path=os.getenv("DS_BROWSER") or None)
        for key in which:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            check_case(page, f"http://127.0.0.1:{port}", key, results)
            page.close()
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=list(CASES), action="append")
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    run(args.case or list(CASES), args.results)
