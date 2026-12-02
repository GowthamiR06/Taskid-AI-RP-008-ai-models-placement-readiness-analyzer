"""AI Placement Readiness Analyzer - command line demo (Task AI-RP-008).

Examples
    python main.py                       # full demo (S001 + batch + charts)
    python main.py --student S010        # analyse one student
    python main.py --batch               # batch report only
    python main.py --fast                # skip hyper-parameter grid search
    python main.py --new-data            # regenerate the synthetic dataset
"""
import argparse
from pathlib import Path

from placement_analyzer import PlacementReadinessAnalyzer, StudentNotFound
from placement_analyzer import reports, visuals

SHOTS = Path(__file__).parent / "screenshots"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", default="S001", help="student id to analyse (default S001)")
    ap.add_argument("--batch", action="store_true", help="only print the batch report")
    ap.add_argument("--fast", action="store_true", help="skip grid-search tuning")
    ap.add_argument("--new-data", action="store_true", help="regenerate synthetic data")
    ap.add_argument("--no-plots", action="store_true", help="do not save charts")
    args = ap.parse_args()

    an = PlacementReadinessAnalyzer()
    print("Loading student data ...")
    df = an.load_data(force_new=args.new_data)
    print(f"  loaded {len(df)} student records ({df['placed'].mean():.0%} placed)")

    print("Training Random Forest placement model ...")
    m = an.train_model(tune=not args.fast)
    print(f"  accuracy {m['accuracy']:.2%} | ROC-AUC {m['roc_auc']:.3f} | 5-fold CV {m['cv_accuracy']:.2%}")
    if m["best_params"]:
        print(f"  best params: {m['best_params']}")
    print("\nClassification report (test set):\n" + m["report"])
    print("Confusion matrix:\n", m["confusion_matrix"])
    print("\nTop feature importances:")
    for k, v in list(m["feature_importance"].items())[:5]:
        print(f"  {k:<20}{v:.3f}")
    print("\nModel comparison (5-fold CV accuracy):", an.model.compare_models(df))

    print("\n" + reports.batch_report(an.batch_analysis(), m))
    if not args.batch:
        try:
            result = an.analyze_student(args.student)
        except StudentNotFound as e:
            raise SystemExit(str(e))
        print(reports.student_report(result))
        files = reports.export_student(result)
        print("Saved:", *files.values())
        if not args.no_plots:
            SHOTS.mkdir(exist_ok=True)
            for name, fig in [(f"radar_{result['student_id']}.png", visuals.student_radar(result)),
                              (f"gap_{result['student_id']}.png", visuals.student_gap_bars(result))]:
                (SHOTS / name).write_bytes(visuals.to_png_bytes(fig))
    exp = reports.export_batch(an)
    print("Saved:", *exp.values())
    if not args.no_plots:
        SHOTS.mkdir(exist_ok=True)
        (SHOTS / "dashboard.png").write_bytes(visuals.to_png_bytes(visuals.dashboard(an)))
        print(f"Charts saved in {SHOTS}")


if __name__ == "__main__":
    main()
