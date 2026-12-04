"""A labelled, reproducible example for exploring the workspace without credentials."""
import csv
import io

from . import storage
from .agent import Artifact
from .data import parse_file, profile


def seed(user_id: str = storage.LOCAL_USER_ID):
    with storage.connect() as db:
        db.execute("begin immediate")
        if db.execute("select 1 from sessions where user_id=? limit 1", (user_id,)).fetchone():
            return
        folder = storage.ROOT / "example"
        sid = storage.uid()
        db.execute("insert into sessions(id,name,user_id) values(?,?,?)", (sid, "Retail exploration", user_id))
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(["Month", "Region", "Category", "Revenue", "Orders"])
        seasonal = [78, 83, 79, 95, 91, 110, 103, 117, 107, 125, 120, 141]
        for month, weight in enumerate(seasonal, 1):
            for region, factor in [("North", 1.2), ("West", 1.02), ("East", .89), ("South", .71)]:
                for cat, share in [("Home", .42), ("Apparel", .31), ("Accessories", .18), ("Other", .09)]:
                    revenue = round(weight * factor * share * 105 + month * 5, 2)
                    writer.writerow([f"2025-{month:02}", region, cat, revenue, round(revenue / (55 + month % 3))])
        raw = buffer.getvalue().encode()
        name = "retail_sales.csv"
        cols, rows = parse_file(name, raw)
        _, data_revision = storage.add_data(db, sid, name, raw, cols, rows, profile(cols, rows))
        output = Artifact(type="artifact", intent="create", title="Retail performance", styling="classic",
            markdown="This **sample dashboard** is ready to explore. Filter by region or switch the revenue chart between months and quarters.",
            html=(folder / "dashboard.html").read_text(encoding="utf-8"),
            css=(folder / "dashboard.css").read_text(encoding="utf-8"),
            javascript=(folder / "dashboard.js").read_text(encoding="utf-8"))
        rid = storage.create_revision(db, sid, data_revision, output, published=True)
        storage.message(db, sid, "event", "Imported retail_sales.csv · 192 rows")
        storage.message(db, sid, "assistant", output.markdown, rid)
