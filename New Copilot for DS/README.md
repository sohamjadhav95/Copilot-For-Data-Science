# Copilot for DS

A local data workspace with a spreadsheet or interactive dashboard on the canvas and conversation and history in the side panel. Open the [trading session](http://127.0.0.1:8765/?workspace=trading-reference) to explore five saved dashboard revisions, two dataset versions and the original conversation. Both the trading and retail examples open without an AI connection.

## Start on Windows

From this project directory, run:

~~~powershell
.\start.ps1
~~~

Open **http://127.0.0.1:8765**. Keep the terminal open while using the app. To select a different port, use `.\start.ps1 -Port 8766`. The launcher creates a virtual environment and installs runtime dependencies on first use. Python 3.12+ is recommended. If local PowerShell script execution is restricted, use the equivalent commands:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8765
~~~

## Connect Groq

Copy `.env.example` to `.env` on a new installation. Set `LLM_API_KEY` locally and restart the server. The configured endpoint is Groq's OpenAI-compatible Chat Completions API and the model is `openai/gpt-oss-120b`. The endpoint, model and credential are backend settings. The browser receives configuration status and model name only.

Groq supports the JSON object response format used by this app. The backend validates every response against its own schema. Groq quotas depend on the account and model. A different compatible endpoint can be selected through the same settings. [Groq compatibility](https://console.groq.com/docs/openai) · [Groq rate limits](https://console.groq.com/docs/rate-limits)

## Use the workspace

1. Click **Copilot for DS** in the top bar to open the workspace menu. Choose **New workspace** to start with your own data, or select a saved session.
2. Choose **Import data** in that menu and select a CSV, Excel workbook or JSON array of objects. The Dataset view supports filtering, header sorting, pagination and selecting cells.
3. Ask a question, for example “What is the sum of Revenue by Region?” Numerical questions can use the backend calculation tool. Results appear as Markdown in the conversation and Output view.
4. Ask “Sales by region. Build an interactive dashboard in a light editorial style.” The backend executes the analysis for the selected dataset version. The model receives the resulting tables and writes the page. Inspect the saved queries and values under **History → Calculations**.
5. Ask “Redesign this as a dark operations console” to try another presentation of those results. Use the output version picker to reopen either design.

## Edit and review data

- Ask “Increase Revenue by 15% where Category equals Accessories.” Review the highlighted old and new values, page through all affected rows and choose **Apply changes** or **Discard**. Closing the review keeps the proposal available in the conversation.
- For a direct edit, select a cell in **Dataset → Sheet**, edit the value bar and press Enter. Double-clicking a cell or pressing F2 focuses the value bar. Use the arrow keys to move between visible cells.
- A request can combine value replacements, arithmetic, row additions and removals, missing-value fills, filtering, sorting and calculated columns. A calculated column supports two operands and one arithmetic operator. Each approved batch creates one revision. A stale preview requires a fresh review.
- Choose a saved dataset version and **Compare** to inspect changes in the full sheet. **Restore this version** previews the restoration and saves it as a new revision. Previous data and outputs stay accessible.
- A dashboard shows the version it used. **Update to vN** asks the configured model to revise it using the current data. The saved output switches only after the new dashboard initializes successfully.

## Implementation and data flow

- **Frontend.** The static HTML, CSS and ES modules live in `frontend/`. The fixed spreadsheet renderer requests pages of rows. The application theme also supplies CSS variables to every generated frame.
- **Upload.** FastAPI streams the file with a 10 MiB limit. Python validates CSV, flat JSON, XLSX or XLS data. Excel imports its first sheet and uses cached formula values. CSV uses UTF-8 with optional BOM. Each import needs unique headers and supports up to 30,000 rows, 120 columns and 600,000 cells. Empty cells remain missing. Text identifiers with leading zeros are preserved.
- **Analysis.** For dashboards, Groq plans up to six named SQL queries from the request, schema and sample data. The backend runs them read-only against the selected snapshot. It sends the complete resulting tables and design brief to the page generator. These tables can include individual records when the analysis calls for them. Oversized results trigger a request for a more compact plan. Other numerical chat questions can use deterministic calculation tools.
- **Rendering.** The model returns typed JSON containing Markdown or an artifact with markup, styles and JavaScript. The server validates the structure and wraps the output in an isolated, opaque-origin document with a restrictive CSP. The parent verifies the frame's origin, identity and message. An initialization failure keeps the last published result available.
- **Persistence.** SQLite stores sessions, chat, original file bytes, normalized rows and artifact revisions in `storage/workspace.sqlite3`. Each new generated dashboard saves the dataset version, SQL plan, executed tables and page code. Reopening it uses those stored values. Back up the storage directory with the server stopped.
- **Edits.** The backend validates a restricted operation list, computes a row-level preview and commits the accepted changeset and its history entry in one SQLite transaction. Stable internal row IDs preserve comparisons across sorting and deletion. The original import and sparse changesets reconstruct historical sheets. Every 25th revision includes a checkpoint. Existing Phase 1 artifacts resolve to the original import they used.
- **Scope.** This release serves one user on loopback. Spreadsheet header sorting and the search field change the view. A reviewed chat request can persist a sort or filter as a new revision. Cross-session retrieval remains a later milestone.

## Verification

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe -m tests.e2e
.\.venv\Scripts\python.exe -m tests.e2e --live
.\.venv\Scripts\python.exe -m tests.e2e_edits
.\.venv\Scripts\python.exe -m tests.e2e_edits --live
.\.venv\Scripts\python.exe -m tests.e2e_studio --case sales --results .\qa-results
~~~

The default browser test starts temporary local FastAPI and provider servers. It exercises successful responses, outages and a broken generated script. The live test uses the configured Groq account and synthetic records. Both use temporary databases and independently check revenue totals, filters, output versions and reopening after a server restart. Set `DS_BROWSER` to use an installed Chromium executable. Pass `--results <directory>` to save screenshots and a JSON results file.
