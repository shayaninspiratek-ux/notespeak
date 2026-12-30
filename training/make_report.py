"""
Step 4 - turn the result files into a table (RESULTS.md) and two figures for the report.

Usage: python make_report.py <results_folder> [more_results_folders ...]
"""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {
    "baseline_orb_bovw_svm": "Baseline: ORB + Bag of Visual Words + SVM",
    "baseline_plus_colour": "Baseline + HSV colour histogram",
    "mobilenet_feature_extraction": "MobileNetV2, feature extraction",
    "mobilenet_fine_tuned": "MobileNetV2, fine-tuned (train only)",
    "mobilenet_fine_tuned_final": "MobileNetV2, fine-tuned (final model)",
}


def main(folders):
    out = folders[0]
    res = {}
    for d in folders:
        for f in glob.glob(os.path.join(d, "results_*.json")):
            r = json.load(open(f)); res[r["model"]] = r
    order = [k for k in NAMES if k in res]

    lines = ["# NoteSpeak results", "", "All numbers are on the test set: photo sessions the models never saw during training.", "",
             "Accuracy counts all eight answers (seven notes and \"no note\"). \"Notes read\" is the accuracy on real notes only.",
             "\"False alarms\" is how often a picture with no note was called a note.", "",
             "| Method | Accuracy | F1 | Notes read | False alarms | Speed |", "|---|---|---|---|---|---|"]
    for k in order:
        r = res[k]
        speed = f"{r['ms_per_image']} ms" if "ms_per_image" in r else "-"
        lines.append(f"| {NAMES[k]} | {r['accuracy']*100:.1f}% | {r['macro_f1']*100:.1f}% | {r['note_accuracy']*100:.1f}% | {r['false_alarm_rate']*100:.1f}% | {speed} |")

    best = res.get("mobilenet_fine_tuned_final") or res.get("mobilenet_fine_tuned")
    if best and "not_sure_curve" in best:
        lines += ["", f"## The \"not sure\" rule (threshold used in the app: {best['not_sure_threshold']})", "",
                  "| Confidence threshold | Pictures answered | Accuracy when it answers |", "|---|---|---|"]
        lines += [f"| {c['threshold']} | {c['answered']*100:.1f}% | {c['accuracy_when_answered']*100:.1f}% |" for c in best["not_sure_curve"]]
        lines += ["", "## Hard conditions", "", "| Condition | Accuracy |", "|---|---|"]
        lines += [f"| {k.replace('_', ' ')} | {v*100:.1f}% |" for k, v in best["hard_conditions"].items()]
    open(os.path.join(out, "RESULTS.md"), "w").write("\n".join(lines) + "\n")

    # figure 1: confusion matrix of the best model
    cm = np.array(best["confusion_matrix"]); labels = best["labels"]
    n = len(labels)
    fig, ax = plt.subplots(figsize=(7, 6.2), dpi=150)
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(n), labels); ax.set_yticks(range(n), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix: {NAMES[best['model']]}\naccuracy {best['accuracy']*100:.1f}%", fontsize=10)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(os.path.join(out, "confusion_matrix.png")); plt.close(fig)

    # figure 2: accuracy of each method
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
    vals = [res[k]["accuracy"] * 100 for k in order]
    bars = ax.barh([NAMES[k] for k in order][::-1], vals[::-1], color=["#2f7d4f" if "mobilenet" in k else "#9aa5a0" for k in order][::-1])
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, 108); ax.set_xlabel("Test accuracy (%)"); ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "method_comparison.png")); plt.close(fig)
    print(open(os.path.join(out, "RESULTS.md")).read())


if __name__ == "__main__":
    main(sys.argv[1:])
