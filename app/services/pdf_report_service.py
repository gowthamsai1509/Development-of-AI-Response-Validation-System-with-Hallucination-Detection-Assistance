import io
import datetime
from typing import Any, Dict, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    PageBreak,
)
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.graphics.charts.barcharts import VerticalBarChart


PRIMARY = colors.HexColor("#4361EE")
DARK = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#64748B")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
PASS_COLOR = colors.HexColor("#15803D")
WARN_COLOR = colors.HexColor("#B45309")
FAIL_COLOR = colors.HexColor("#B91C1C")


def _safe(text: Any, limit: int = 1200) -> str:
    s = str(text or "").replace("\r", " ").strip()
    if len(s) > limit:
        s = s[:limit] + " ..."
    return escape(s)


def _pct(val: Any) -> str:
    if val is None:
        return "-"
    try:
        return f"{float(val) * 100:.1f}%"
    except Exception:
        return "-"


def _build_dimension_chart(summary: Dict[str, Any]) -> Drawing:
    drawing = Drawing(480, 165)
    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 30
    chart.height = 110
    chart.width = 400
    chart.data = [
        [
            round(float(summary.get("avg_relevance_score", 0.0)) * 100, 1),
            round(float(summary.get("avg_accuracy_score", 0.0)) * 100, 1),
            round((1.0 - float(summary.get("avg_hallucination_score", 0.0))) * 100, 1),
            round(float(summary.get("avg_completeness_score", 0.0)) * 100, 1),
            round(float(summary.get("avg_overall_score", 0.0)) * 100, 1),
        ]
    ]
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 100
    chart.valueAxis.valueStep = 25
    chart.categoryAxis.categoryNames = [
        "Relevance",
        "Accuracy",
        "Groundedness",
        "Completeness",
        "Overall",
    ]
    chart.bars[0].fillColor = PRIMARY
    chart.bars[0].strokeColor = colors.white
    chart.barLabelFormat = "%.0f%%"
    chart.barLabels.nudge = 6
    chart.barLabels.fontSize = 8
    drawing.add(String(45, 148, "Average Evaluation Scores (%)", fontSize=10, fillColor=DARK))
    drawing.add(chart)
    return drawing


def _build_verdict_bar(pass_n: int, ni_n: int, fail_n: int) -> Drawing:
    drawing = Drawing(480, 62)
    total = max(pass_n + ni_n + fail_n, 1)
    x = 45
    y = 20
    w = 400
    h = 18

    drawing.add(String(x, 44, "Verdict Distribution", fontSize=10, fillColor=DARK))

    segments = [
        ("Pass", pass_n, PASS_COLOR),
        ("Needs Improvement", ni_n, WARN_COLOR),
        ("Fail", fail_n, FAIL_COLOR),
    ]
    cur_x = x
    for label, count, color in segments:
        if count <= 0:
            continue
        seg_w = (count / total) * w
        drawing.add(Rect(cur_x, y, seg_w, h, fillColor=color, strokeColor=colors.white, strokeWidth=1))
        cur_x += seg_w

    legend_x = x
    for label, count, color in segments:
        pct = (count / total) * 100 if (pass_n + ni_n + fail_n) > 0 else 0
        drawing.add(Rect(legend_x, 5, 8, 8, fillColor=color, strokeColor=color))
        drawing.add(String(legend_x + 12, 6, f"{label}: {count} ({pct:.0f}%)", fontSize=8, fillColor=DARK))
        legend_x += 135
    return drawing


class PDFReportService:
    """
    Generates structured, professional PDF evaluation reports from stored batch or
    dashboard evaluation records with charts, tables, claims, omissions, and recommendations.
    """

    def generate_batch_report_pdf(self, job: Dict[str, Any]) -> bytes:
        summary = job.get("summary") or {}
        results = job.get("results") or []
        filename = job.get("filename", "batch.csv")
        batch_id = job.get("batch_id", "N/A")
        created_at = job.get("created_at", datetime.datetime.now(datetime.timezone.utc).isoformat())

        recs = self._recommendations_from_summary(summary)
        return self._render_pdf(
            title="AI Response Validation — Batch Evaluation Report",
            subtitle=f"Batch File: {filename} | Batch ID: {batch_id[:12]} | Generated: {str(created_at)[:19]} UTC",
            summary=summary,
            recommendations=recs,
            items=results,
            is_batch_schema=True,
        )

    def generate_dashboard_report_pdf(self, dashboard_data: Dict[str, Any], filter_label: str = "All Evaluations") -> bytes:
        summary = dashboard_data.get("summary") or {}
        records = dashboard_data.get("records") or []
        recs = dashboard_data.get("recommendations") or []
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        return self._render_pdf(
            title="AI Response Validation — Evaluation Summary Report",
            subtitle=f"Scope: {filter_label} | Generated: {now}",
            summary=summary,
            recommendations=recs,
            items=records,
            is_batch_schema=False,
        )

    @staticmethod
    def _recommendations_from_summary(summary: Dict[str, Any]) -> List[str]:
        recs: List[str] = []
        n = int(summary.get("evaluated_rows") or summary.get("total_evaluated") or 0)
        if n == 0:
            return ["No evaluated rows available in this batch."]
        hal_rate = float(summary.get("hallucination_frequency_pct") or 0.0)
        avg_acc = float(summary.get("avg_accuracy_score") or 0.0)
        avg_com = float(summary.get("avg_completeness_score") or 0.0)
        avg_rel = float(summary.get("avg_relevance_score") or 0.0)
        if hal_rate > 0:
            recs.append(
                f"Reduce hallucinated claims (current frequency: {hal_rate:.1f}%): enforce stricter RAG grounding "
                "and verify factual propositions against reference passages."
            )
        if avg_acc < 0.70:
            recs.append(
                f"Improve factual accuracy (average: {avg_acc * 100:.1f}%): expand reference coverage and review "
                "flagged contradictions."
            )
        if avg_com < 0.75:
            recs.append(
                f"Address missing details (average completeness: {avg_com * 100:.1f}%): ensure responses cover "
                "all sub-questions and supporting explanations."
            )
        if avg_rel < 0.70:
            recs.append(
                f"Improve prompt relevance (average: {avg_rel * 100:.1f}%): prevent off-topic or tangential answers."
            )
        if not recs:
            recs.append("Response quality meets target thresholds across all evaluation dimensions.")
        return recs

    def _render_pdf(
        self,
        title: str,
        subtitle: str,
        summary: Dict[str, Any],
        recommendations: List[str],
        items: List[Dict[str, Any]],
        is_batch_schema: bool,
    ) -> bytes:
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=letter,
            leftMargin=0.55 * inch,
            rightMargin=0.55 * inch,
            topMargin=0.55 * inch,
            bottomMargin=0.55 * inch,
            title=title,
        )

        styles = getSampleStyleSheet()
        h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, textColor=DARK, spaceAfter=4)
        sub = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=8.5, textColor=MUTED, spaceAfter=10)
        h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.5, textColor=PRIMARY, spaceBefore=10, spaceAfter=5)
        body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=8.2, leading=11, textColor=DARK)
        small = ParagraphStyle("Small", parent=styles["Normal"], fontSize=7.3, leading=9.5, textColor=DARK)
        warn_text = ParagraphStyle("WarnText", parent=small, textColor=FAIL_COLOR)

        story: List[Any] = []
        story.append(Paragraph(_safe(title, 200), h1))
        story.append(Paragraph(_safe(subtitle, 300), sub))
        story.append(HRFlowable(width="100%", thickness=1.5, color=PRIMARY, spaceAfter=10))

        # Summary KPI Table
        total_n = int(summary.get("total_rows") or summary.get("total_evaluated") or len(items))
        eval_n = int(summary.get("evaluated_rows") or summary.get("total_evaluated") or len(items))
        invalid_n = int(summary.get("invalid_rows") or 0)
        pass_n = int(summary.get("pass_count") or 0)
        ni_n = int(summary.get("needs_improvement_count") or 0)
        fail_n = int(summary.get("fail_count") or 0)
        hall_n = int(summary.get("hallucination_count") or 0)
        hall_pct = float(summary.get("hallucination_frequency_pct") or 0.0)

        story.append(Paragraph("1. Executive Summary", h2))
        kpi_data = [
            ["Metric", "Value", "Metric", "Value"],
            ["Total Records", str(total_n), "Avg Relevance", _pct(summary.get("avg_relevance_score"))],
            ["Evaluated / Invalid", f"{eval_n} / {invalid_n}", "Avg Accuracy", _pct(summary.get("avg_accuracy_score"))],
            ["Pass", f"{pass_n} ({(pass_n / max(eval_n, 1)) * 100:.1f}%)", "Avg Hallucination Risk", _pct(summary.get("avg_hallucination_score"))],
            ["Needs Improvement", f"{ni_n} ({(ni_n / max(eval_n, 1)) * 100:.1f}%)", "Avg Completeness", _pct(summary.get("avg_completeness_score"))],
            ["Fail", f"{fail_n} ({(fail_n / max(eval_n, 1)) * 100:.1f}%)", "Avg Weighted Overall", _pct(summary.get("avg_overall_score"))],
            ["Hallucinated Responses", f"{hall_n} ({hall_pct:.1f}%)", "Scoring Model", "Acc 35% | Grd 25% | Rel 25% | Com 15%"],
        ]
        kpi_tbl = Table(kpi_data, colWidths=[1.5 * inch, 1.8 * inch, 1.55 * inch, 2.55 * inch])
        kpi_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(kpi_tbl)
        story.append(Spacer(1, 10))

        # Embedded Charts
        story.append(_build_dimension_chart(summary))
        story.append(Spacer(1, 4))
        story.append(_build_verdict_bar(pass_n, ni_n, fail_n))
        story.append(Spacer(1, 8))

        # Improvement Recommendations
        story.append(Paragraph("2. Improvement Recommendations", h2))
        for i, rec in enumerate(recommendations, 1):
            story.append(Paragraph(f"{i}. {_safe(rec, 600)}", body))
            story.append(Spacer(1, 3))

        # Summary Table of All Responses
        story.append(Paragraph("3. Per-Response Evaluation Summary", h2))
        rows_data: List[List[Any]] = [
            ["ID", "Question", "Rel", "Acc", "Hal", "Com", "Overall", "Verdict"]
        ]
        for idx, item in enumerate(items, 1):
            rid = item.get("response_id") or f"R-{idx:03d}"
            q = _safe(item.get("question", ""), 90)
            if is_batch_schema and item.get("status") != "EVALUATED":
                rows_data.append(
                    [Paragraph(_safe(rid, 20), small), Paragraph(q, small), "-", "-", "-", "-", "-", Paragraph("INVALID", small)]
                )
            else:
                ov = item.get("weighted_overall_score") if is_batch_schema else item.get("overall_score")
                ver = str(item.get("verdict") or "-")
                rows_data.append(
                    [
                        Paragraph(_safe(rid, 20), small),
                        Paragraph(q, small),
                        _pct(item.get("relevance_score")),
                        _pct(item.get("accuracy_score")),
                        _pct(item.get("hallucination_score")),
                        _pct(item.get("completeness_score")),
                        _pct(ov),
                        Paragraph(f"<b>{_safe(ver, 30)}</b>", small),
                    ]
                )

        res_tbl = Table(
            rows_data,
            colWidths=[0.65 * inch, 2.7 * inch, 0.52 * inch, 0.52 * inch, 0.52 * inch, 0.52 * inch, 0.62 * inch, 1.35 * inch],
            repeatRows=1,
        )
        res_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), DARK),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(res_tbl)

        # Detailed per-item breakdown (reasoning, flagged claims, missing aspects, evidence)
        story.append(PageBreak())
        story.append(Paragraph("4. Detailed Evaluation Breakdown (Reasoning, Evidence & Findings)", h2))
        for idx, item in enumerate(items, 1):
            rid = item.get("response_id") or f"R-{idx:03d}"
            q = item.get("question", "")
            resp = item.get("ai_response", "")

            if is_batch_schema and item.get("status") != "EVALUATED":
                story.append(Paragraph(f"<b>{_safe(rid, 24)} — INVALID RECORD</b>: {_safe(item.get('error_message', ''), 300)}", warn_text))
                story.append(Spacer(1, 5))
                continue

            if is_batch_schema:
                d = item.get("detail") or {}
                rel_r = (d.get("relevance_detail") or {}).get("reasoning", "")
                acc_d = d.get("accuracy_detail") or {}
                acc_r = acc_d.get("reasoning", "")
                hal_d = d.get("hallucination_detail") or {}
                hal_r = hal_d.get("reasoning", "")
                com_d = d.get("completeness_detail") or {}
                com_r = com_d.get("reasoning", "")
                ver_r = (d.get("verdict_detail") or {}).get("consolidated_reasoning", "")
                flagged = hal_d.get("flagged_statements") or []
                missing = com_d.get("missing_aspects") or []
                evidence = acc_d.get("supporting_evidence") or []
                ov = item.get("weighted_overall_score")
            else:
                rel_r = item.get("relevance_reasoning", "")
                acc_r = item.get("accuracy_reasoning", "")
                hal_r = item.get("hallucination_reasoning", "")
                com_r = item.get("completeness_reasoning", "")
                ver_r = item.get("consolidated_reasoning", "")
                flagged = item.get("flagged_statements") or []
                missing = item.get("missing_aspects") or []
                evidence = item.get("supporting_evidence") or []
                ov = item.get("overall_score")

            verdict = item.get("verdict", "-")
            v_color = "#15803D" if verdict == "Pass" else ("#B45309" if verdict == "Needs Improvement" else "#B91C1C")
            header_html = (
                f"<b>{_safe(rid, 24)}</b> | Overall: <b>{_pct(ov)}</b> | "
                f"Verdict: <font color='{v_color}'><b>{_safe(verdict, 25)}</b></font>"
            )
            story.append(Paragraph(header_html, body))
            story.append(Paragraph(f"<b>Question:</b> {_safe(q, 400)}", small))
            story.append(Paragraph(f"<b>AI Response:</b> {_safe(resp, 600)}", small))
            if ver_r:
                story.append(Paragraph(f"<b>Summary:</b> {_safe(ver_r, 500)}", small))
            story.append(
                Paragraph(
                    f"<b>Relevance:</b> {_safe(rel_r, 260)}<br/>"
                    f"<b>Accuracy:</b> {_safe(acc_r, 260)}<br/>"
                    f"<b>Hallucination:</b> {_safe(hal_r, 260)}<br/>"
                    f"<b>Completeness:</b> {_safe(com_r, 260)}",
                    small,
                )
            )
            if flagged:
                story.append(Paragraph(f"<b>Flagged Claims:</b> {_safe('; '.join(str(x) for x in flagged[:4]), 450)}", warn_text))
            if missing:
                story.append(Paragraph(f"<b>Missing Aspects:</b> {_safe('; '.join(str(x) for x in missing[:4]), 450)}", small))
            if evidence:
                story.append(Paragraph(f"<b>Supporting Evidence:</b> {_safe(str(evidence[0]), 320)}", small))
            story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER, spaceBefore=4, spaceAfter=6))

        doc.build(story)
        return buf.getvalue()
