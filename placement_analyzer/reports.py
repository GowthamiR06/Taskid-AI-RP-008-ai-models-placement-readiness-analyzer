"""Text report generation and exports (TXT / CSV / JSON)."""
import json
from datetime import datetime
from pathlib import Path

from .config import LABELS

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
LINE = "=" * 60


def student_report(a: dict) -> str:
    p = a["profile"]
    c = a["comparison"]
    out = [LINE, f"PLACEMENT READINESS REPORT - {a['student_id']}",
           f"Generated: {datetime.now():%Y-%m-%d %H:%M}", LINE, "",
           "STUDENT PROFILE"]
    for k in ["cgpa", "attendance", "internships", "projects", "certifications",
              "coding_skills", "soft_skills", "domain_knowledge",
              "communication_score", "aptitude_score"]:
        out.append(f"  - {LABELS[k]:<18}: {p[k]}")
    out += ["", "READINESS ANALYSIS",
            f"  - Readiness score      : {a['readiness_score']}/10",
            f"  - Category             : {a['readiness_category']}",
            f"  - Placement probability: {a['placement_probability']}%",
            f"  - ML prediction        : {'Likely to be placed' if a['predicted_placement'] else 'Needs improvement'}",
            f"  - Batch rank           : {c['rank']} of {c['batch_size']} (top {100 - c['percentile']:.0f}%)",
            f"  - Batch average score  : {c['batch_avg_score']}  | Placed students' avg: {c['placed_avg_score']}",
            "", "CATEGORY SCORES (0-100)"]
    out += [f"  - {g:<15}: {v}" for g, v in a["group_scores"].items()]
    out += ["", "SKILL GAP ANALYSIS (vs. placed students)"]
    if a["skill_gaps"]:
        out += [f"  - {g['label']:<18}: you {g['student']:.0f}% | benchmark {g['benchmark']:.0f}% | gap {g['gap']:.0f}%"
                for g in a["skill_gaps"]]
    else:
        out.append("  - No significant gaps found.")
    out += ["", "COMPANY-SPECIFIC READINESS"]
    for cr in a["company_readiness"]:
        status = "READY" if cr["ready"] else "NOT YET"
        out.append(f"  - {cr['company_type']:<50} {cr['score']:>5}/10  [{status}]")
    out += ["", "RECOMMENDATIONS"]
    out += [f"  [{r['priority']:<6}] {r['message']}" for r in a["recommendations"]]
    return "\n".join(out) + "\n"


def batch_report(b: dict, metrics: dict | None = None) -> str:
    out = [LINE, "BATCH PLACEMENT READINESS REPORT", f"Generated: {datetime.now():%Y-%m-%d %H:%M}", LINE, "",
           "SUMMARY",
           f"  - Total students          : {b['total_students']}",
           f"  - Average readiness score : {b['avg_readiness']} (median {b['median_readiness']})",
           f"  - Placement rate          : {b['placement_rate']}%",
           f"  - Avg ML placement prob.  : {b['avg_placement_probability']}%",
           "", "CATEGORY DISTRIBUTION"]
    out += [f"  - {k:<10}: {v} students" for k, v in b["category_distribution"].items()]
    out += ["", f"TOP PERFORMERS : {', '.join(b['top_performers'])}",
            f"AT-RISK STUDENTS (score < 5): {len(b['at_risk'])}",
            f"WEAKEST DIMENSIONS (batch)  : {', '.join(b['weakest_dimensions'])}"]
    if metrics:
        out += ["", "ML MODEL (Random Forest)",
                f"  - Test accuracy : {metrics['accuracy']:.2%}",
                f"  - ROC-AUC       : {metrics['roc_auc']:.3f}",
                f"  - 5-fold CV acc : {metrics['cv_accuracy']:.2%}"]
    out += ["", "RECOMMENDATIONS FOR THE BATCH",
            f"  1. Give extra mentoring to the {len(b['at_risk'])} at-risk students.",
            f"  2. Run workshops on: {', '.join(b['weakest_dimensions'])}.",
            "  3. Organise mock interviews, aptitude drills and coding bootcamps.",
            "  4. Encourage internships and real-world projects."]
    return "\n".join(out) + "\n"


def export_student(a: dict, folder: Path = REPORT_DIR) -> dict:
    """Save TXT + JSON report for one student; returns file paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    txt, js = folder / f"report_{a['student_id']}.txt", folder / f"report_{a['student_id']}.json"
    txt.write_text(student_report(a), encoding="utf-8")
    js.write_text(json.dumps(a, indent=2, default=str), encoding="utf-8")
    return {"txt": txt, "json": js}


def export_batch(analyzer, folder: Path = REPORT_DIR) -> dict:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    txt, csv = folder / "batch_report.txt", folder / "batch_results.csv"
    txt.write_text(batch_report(analyzer.batch_analysis(), analyzer.metrics), encoding="utf-8")
    analyzer.data.to_csv(csv, index=False)
    return {"txt": txt, "csv": csv}
