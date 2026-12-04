"""Wrap untrusted artifact components in an opaque-origin browser document."""
import html
import json
import re
from html.parser import HTMLParser
from secrets import token_urlsafe

from .storage import ROOT
from . import reports, analysis


class MarkupCheck(HTMLParser):
    forbidden = {"html", "head", "body", "base", "script", "style", "meta", "link", "iframe", "frame",
                 "frameset", "embed", "object", "form", "a", "foreignobject", "portal"}
    def __init__(self):
        super().__init__()
        self.metrics = set()
        self.filters = 0
        self.groups = set()
        self.has_bar = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "data-report-rows" in attributes:
            self.groups.add(attributes["data-report-rows"])
        if "data-bar" in attributes:
            self.has_bar = True
        if "data-metric" in attributes:
            self.metrics.add(attributes["data-metric"])
        if "data-report-filter" in attributes:
            self.filters += 1
        if tag in self.forbidden or any(k.startswith("on") or k in {"srcdoc", "action", "formaction", "href", "src", "xlink:href"} for k, v in attrs):
            raise ValueError("The generated markup contains an unsupported element or external resource.")


def validate(artifact):
    check = MarkupCheck()
    check.feed(artifact.html)
    if getattr(artifact, "report", None):
        expected = {m.key for m in artifact.report.metrics}
        if check.metrics != expected:
            raise ValueError("Static data-metric attributes must match these metric keys: " + ", ".join(sorted(expected)))
        if artifact.report.bound_groups and (set(artifact.report.groups) != check.groups or (check.groups and not check.has_bar)):
            raise ValueError(f"Use exactly these data-report-rows columns: {artifact.report.groups!r}. Received {sorted(check.groups)!r}. Include a data-bar chart.")
        if artifact.report.filter and not check.filters:
            raise ValueError("The filter needs a select or div with data-report-filter.")

    if re.search(r"</(?:style|script)\b", artifact.css + "\n" + artifact.javascript, re.I):
        raise ValueError("The generated CSS or JavaScript contains an invalid closing tag.")
    js_trimmed = (artifact.javascript or "").rstrip()
    if js_trimmed and re.search(r"[,(\[{+:=`]$", js_trimmed):
        raise ValueError("The generated JavaScript is incomplete (truncated at the end). Return complete JavaScript.")


def clean_script(js: str) -> str:
    # Strip a duplicate trailing `})();` occasionally emitted at the end of an IIFE.
    s = (js or "").rstrip()
    while re.search(r"\}\)\(\);?\s*\}\)\(\);?$", s) and s.count("{") < s.count("}"):
        s = re.sub(r"\s*\}\)\(\);?$", "", s)
    return s


def safe_json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def document(rev, dataset, original=None):
    code = json.loads(rev["code"])
    nonce = token_urlsafe(20)
    policy = (f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; img-src data:; "
              "connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'; sandbox allow-scripts")
    data = {"columns": json.loads(dataset["columns_json"]), "rows": json.loads(dataset["rows_json"])} if dataset else {"columns": [], "rows": []}
    theme = (ROOT / "frontend" / "theme.css").read_text(encoding="utf-8")
    classic = code.get("styling","classic") == "classic"
    # Older revisions were published with the studio stylesheet as their final cascade.
    stylesheet = "report.css" if classic else "report_bindings.css"
    report_css = (ROOT / "backend" / stylesheet).read_text(encoding="utf-8")
    kit_css = (ROOT / "backend" / "ds_kit.css").read_text(encoding="utf-8") if code.get("execution") == "analysis" else ""
    frame_class = ' class="analytical"' if classic else ""
    runtime = ""
    if code.get("report"):
        spec = reports.ReportSpec.model_validate(code["report"])
        evidence = reports.compile_views(spec, dataset, original)
        source = (ROOT / "backend" / "report_runtime.js").read_text(encoding="utf-8")
        runtime = f'<script type="application/json" id="ds-report">{safe_json(evidence)}</script><script nonce="{nonce}">{source}</script>'
    if code.get("execution") == "analysis":
        data = None
        payload = analysis.Results.model_validate(code["analysis"]["data"]).for_page()
        verifier = (ROOT / "backend" / "page_runtime.js").read_text(encoding="utf-8")
        d3 = (ROOT/"backend"/"vendor"/"d3-7.9.0.min.js").read_text(encoding="utf-8")
        kit_js = (ROOT / "backend" / "ds_kit.js").read_text(encoding="utf-8")
        runtime = (f'<script type="application/json" id="analysis-results">{safe_json(payload)}</script>'
                   f'<script nonce="{nonce}">{d3}</script>'
                   f'<script nonce="{nonce}">{kit_js}</script>'
                   f'<script nonce="{nonce}">{verifier}</script>')
    javascript = clean_script(code["javascript"])
    if code.get("execution") == "draw":
        if not re.search(r"(?:\bfunction\s+draw\s*\(|\b(?:const|let)\s+draw\s*=)", javascript):
            javascript = "function draw(view,format,label){\n" + javascript + "\n}"
        javascript = "(() => {\n" + javascript + "\nwindow.REPORT.onChange(v=>draw(v,window.REPORT.format,window.REPORT.label));\n})();"
    elif code.get("execution") == "analysis":
        javascript = "(function(){\n\"use strict\";\n" + javascript + "\n})();"
    state_name = rev["state"] if "state" in rev.keys() else "ready"
    boot = """
    (() => {
    window.__DS_STATE = STATE_NAME;
    let frameFailed = false;
    const report = (status,detail="") => parent.postMessage({channel:"ds-frame",revision:REVISION,status,detail}, "*");
    addEventListener("message", e => {
      if (e.source === parent && e.data?.channel === "ds-theme" && ["dark","light"].includes(e.data.theme))
        document.documentElement.dataset.theme = e.data.theme;
    });
    addEventListener("error", e => {frameFailed=true;report("error",String(e.message).slice(0,200))});
    addEventListener("unhandledrejection", () => {frameFailed=true;report("error")});
    addEventListener("load", () => setTimeout(() => {
      if(frameFailed) return;
      try {if(window.verifyReport) window.verifyReport(CHECK_FILTER); report("ready")}
      catch (e) {report("error",String(e.message).slice(0,200))}
    }, 100));
    window.DATA = JSON.parse(document.getElementById("ds-source").textContent);
    })();
    """.replace("REVISION", safe_json(rev["id"])).replace("STATE_NAME", safe_json(state_name)).replace("CHECK_FILTER", "true" if state_name in ("pending","retry") else "false")
    page = f"""<!doctype html><html lang="en"{frame_class}><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{html.escape(rev['title'])}</title><style>{theme}
    *{{box-sizing:border-box}}body{{margin:0;color:var(--ink);background:var(--paper);font-family:var(--sans)}}button,select,input{{font:inherit}}
    {report_css if not classic else ''}
    {kit_css}
    {code['css']}
    {report_css if classic else ''}
    </style></head><body>
    <script type="application/json" id="ds-source">{safe_json(data)}</script><script nonce="{nonce}">{boot}</script>
    {code['html']}{runtime}<script nonce="{nonce}">"use strict";\n{javascript}</script></body></html>"""
    return page, policy
