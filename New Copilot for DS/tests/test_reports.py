import json
import unittest
from unittest.mock import AsyncMock, patch

from backend import agent, data, frames, reports


def dataset(columns, rows, version=1):
    return {"name":"checks.csv","columns_json":json.dumps(columns),"rows_json":json.dumps(rows),
            "profile_json":json.dumps(data.profile(columns,rows)),"row_count":len(rows),"version":version}


class ReportChecks(unittest.TestCase):
    def setUp(self):
        self.columns=["Area","Product","Sales","Cost","Rate"]
        self.source=dataset(self.columns,[["A","lamp",120,60,.5],["A","lamp",80,20,.75],
                                          ["B","desk",-25,0,None],[None,None,None,99,.2]])
        self.spec=reports.ReportSpec.model_validate({"metrics":[
            {"key":"sales","label":"Sales","op":"sum","column":"Sales"},
            {"key":"count","label":"Rows","op":"count"},
            {"key":"items","label":"Products","op":"distinct","column":"Product"},
            {"key":"ratio","label":"Sales to cost","op":"ratio","column":"Sales","denominator":"Cost"},
            {"key":"weighted","label":"Weighted rate","op":"weighted_mean","column":"Rate","denominator":"Sales"},
            {"key":"median","label":"Median sale","op":"median","column":"Sales"}],
            "filter":"Area","groups":["Product"]})

    def test_full_data_and_filter_results(self):
        result=reports.compile_views(self.spec,self.source)
        v=result["all"]
        self.assertIsNone(v["baseline"])
        self.assertEqual(v["values"],{"sales":175,"count":4,"items":2,"ratio":175/80,
                                     "weighted":.6,"median":80})
        a,b,missing=result["options"]
        self.assertEqual(a["view"]["values"]["sales"],200)
        self.assertEqual(v["groups"]["Product"]["items"][0]["values"],a["view"]["values"])
        self.assertEqual(b["view"]["values"]["sales"],-25)
        self.assertIsNone(b["view"]["values"]["ratio"])
        self.assertIsNone(missing["label"])
        self.assertIsNone(missing["view"]["values"]["sales"])
        self.assertEqual(missing["view"]["values"]["items"],0)

    def test_baseline_uses_same_filter_and_column_names(self):
        current=dataset(self.columns,[["A","lamp",220,80,.4],["C","desk",10,8,.5]],2)
        v=reports.compile_views(self.spec,current,self.source)
        self.assertEqual(v["all"]["baseline"]["sales"],175)
        self.assertEqual(v["options"][0]["view"]["baseline"]["sales"],200)
        self.assertIsNone(v["options"][1]["view"]["baseline"])
        old=dataset(["Area","Product","Cost"],[["A","lamp",12]])
        self.assertIsNone(reports.compile_views(self.spec,current,old)["all"]["baseline"]["sales"])

    def test_truncation_preserves_total_and_filter_distinguishes_missing(self):
        rows=[[str(n),n] for n in range(34)]+[[None,0],["(Missing)",0]]
        d=dataset(["Group","N"],rows)
        spec=reports.ReportSpec(metrics=[reports.Metric(key="n",label="N",op="sum",column="N")],groups=["Group"])
        view=reports.compile_views(spec,d)["all"]
        self.assertEqual(view["groups"]["Group"]["totalGroups"],36)
        self.assertEqual(len(view["groups"]["Group"]["items"]),30)
        self.assertEqual(view["values"]["n"],sum(range(34)))
        with self.assertRaisesRegex(ValueError,"32"):
            reports.compile_views(spec.model_copy(update={"filter":"Group"}),d)

    def test_invalid_column_type_key_or_filter_is_rejected(self):
        for change in ({"column":"Product"},{"column":"Fake"}):
            bad=self.spec.metrics[0].model_copy(update=change)
            with self.assertRaises(ValueError): reports.validate(self.spec.model_copy(update={"metrics":[bad]}),self.source)
        with self.assertRaisesRegex(ValueError,"unique"):
            reports.validate(self.spec.model_copy(update={"metrics":[self.spec.metrics[0]]*2}),self.source)
        with self.assertRaisesRegex(ValueError,"Unknown grouping"):
            reports.validate(self.spec.model_copy(update={"groups":["Bad"]}),self.source)

    def test_unsafe_markup_and_unbound_metrics_fail(self):
        artifact=agent.Artifact(type="artifact",intent="create",title="Sales",markdown="Sales summary.",
                                html="<h1>Sales</h1>",css="",javascript="",report=self.spec)
        with self.assertRaisesRegex(ValueError,"data-metric"): frames.validate(artifact)
        with self.assertRaisesRegex(ValueError,"unsupported"): frames.validate(artifact.model_copy(update={"html":"<iframe></iframe>"}))


class PipelineChecks(unittest.IsolatedAsyncioTestCase):
    async def test_complete_executed_results_reach_designer(self):
        d=dataset(["Region","Sales"],[["East",30],["West",90],["East",5]])
        query=agent.analysis.Query(name="regions",sql="select Region,sum(Sales) as total from data group by Region order by Region")
        plan=agent.analysis.AnalysisPlan(title="Sales",design="An editorial regional comparison.",queries=[query])
        bad=agent.DashboardCode(html="<iframe></iframe>",css="",javascript="")
        good=agent.DashboardCode(html="<output id='total'></output>",css="",javascript="document.querySelector('output').textContent=ANALYSIS.tables.regions.length")
        with patch.object(agent,"configuration",return_value={"key":"fixture"}),patch.object(agent,"complete",new=AsyncMock(side_effect=[plan,bad,good])) as complete:
            result=await agent.respond("Build an interactive web page.",d,None,[])
        self.assertEqual(complete.await_count,3)
        self.assertEqual(result.execution,"analysis")
        expected=[{"Region":"East","total":35},{"Region":"West","total":90}]
        payload=json.loads(complete.await_args_list[1].args[0][1]["content"])
        self.assertEqual(payload["analysis_results"],result.analysis.data.for_page())
        self.assertEqual(payload["analysis_results"]["tables"]["regions"],expected)
        self.assertNotIn("sample_rows",payload)

    def test_window_months_median_nulls_and_read_only_queries(self):
        d=dataset(["Day","Sales"],[["2026-01-07",2],["2026-01-15",None],["2026-02-01",8]])
        plan=agent.analysis.AnalysisPlan(title="Monthly",design="Compare months.",queries=[agent.analysis.Query(name="monthly",
            sql="WITH months AS (SELECT substr(Day,1,7) as m,median(Sales) AS v FROM data GROUP BY 1) SELECT m,v,lag(v) OVER (ORDER BY m) AS prior FROM months")])
        self.assertEqual(agent.analysis.execute(plan,d).data.tables["monthly"].rows,[["2026-01",2,None],["2026-02",8,2]])
        for sql in ["DELETE FROM data","SELECT * FROM sqlite_schema","SELECT Unknown FROM data"]:
            plan.queries[0]=agent.analysis.Query(name="bad",sql=sql)
            with self.assertRaises(ValueError):agent.analysis.execute(plan,d)

    def test_baseline_queries_and_kit_frame_injection(self):
        v1=dataset(["Region","Sales"],[["East",100],["West",200]],version=1)
        v2=dataset(["Region","Sales","Derived"],[["East",130,13],["West",200,20]],version=2)
        plan=agent.analysis.AnalysisPlan(
            title="Sales v2",
            design="Compare v2 to v1.",
            queries=[
                agent.analysis.Query(name="summary",sql="SELECT SUM(Sales) AS total_sales FROM data"),
                agent.analysis.Query(name="v2_only",sql="SELECT SUM(Derived) AS derived_total FROM data"),
            ],
        )
        executed=agent.analysis.execute(plan,v2,baseline=v1)
        page_data=executed.data.for_page()
        self.assertEqual(page_data["tables"]["summary"],[{"total_sales":330}])
        self.assertEqual(page_data["baseline"]["version"],1)
        self.assertEqual(page_data["baseline"]["source_rows"],2)
        self.assertEqual(page_data["baseline"]["tables"]["summary"],[{"total_sales":300}])
        self.assertNotIn("v2_only",page_data["baseline"]["tables"])

        art=agent.Artifact(
            type="artifact",intent="create",title="Sales v2",markdown="Total $330 (+10.0% vs v1).",
            html="<main class='ds-page'><section id='kpis'></section></main>",css="",javascript="DS.kpis('#kpis',[{label:'Sales',value:'$330'}])",
            execution="analysis",analysis=executed,
        )
        doc,_policy=frames.document({"id":"rev1","title":"Sales v2","code":art.model_dump_json(),"state":"pending"},v2)
        self.assertIn("window.DS =",doc)
        self.assertIn(".ds-kpis",doc)
        self.assertEqual(agent._strip_json_fence("```json\n{\"a\":1}\n```"),'{"a":1}')
