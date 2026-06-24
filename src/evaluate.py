"""Full evaluation suite with PDF report generation."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.fusion.extract_features import build_feature_vector  # noqa: E402
from src.fusion.score import rule_based_wellbeing_score  # noqa: E402
from src.fusion.train import generate_synthetic_sessions  # noqa: E402
from src.questionnaire import compute_all_scores  # noqa: E402
from src.utils import (  # noqa: E402
    FER_EMOTIONS,
    FER_MODEL_PATH,
    FUSION_MODEL_PATH,
    METADATA_PATH,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SER_MODEL_PATH,
    ensure_directories,
    load_json,
    save_json,
)


def _save_fig(path: Path, title: str = "") -> None:
    if title:
        plt.title(title)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def evaluate_fer() -> dict:
    if not FER_MODEL_PATH.exists():
        return {"status": "skipped", "reason": "FER model not found"}

    import tensorflow as tf

    fer_dir = PROCESSED_DATA_DIR / "fer"
    X_test = np.load(fer_dir / "X_test.npy")
    y_test = np.load(fer_dir / "y_test.npy")
    model = tf.keras.models.load_model(FER_MODEL_PATH)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=FER_EMOTIONS, yticklabels=FER_EMOTIONS, cmap="Blues")
    _save_fig(REPORTS_DIR / "fer_confusion_matrix.png", "FER Confusion Matrix")

    return {"accuracy": acc, "macro_f1": f1, "n_test": len(y_test)}


def evaluate_ser() -> dict:
    if not SER_MODEL_PATH.exists():
        return {"status": "skipped", "reason": "SER model not found"}

    import pickle
    import pandas as pd

    from src.speech.preprocess import extract_feature_vector, load_audio, trim_silence

    with open(SER_MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    test_df = pd.read_csv(PROCESSED_DATA_DIR / "ser_test.csv")
    y_true, y_pred = [], []
    for _, row in test_df.iterrows():
        try:
            y_audio, sr = load_audio(row["path"])
            y_audio = trim_silence(y_audio)
            feat = extract_feature_vector(y_audio, sr).reshape(1, -1)
            feat = bundle["scaler"].transform(feat)
            pred = bundle["model"].predict(feat)[0]
            y_pred.append(bundle["classes"][pred])
            y_true.append(row["emotion"])
        except Exception:
            continue

    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="weighted"))
    classes = sorted(set(y_true + y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=classes, yticklabels=classes, cmap="Greens")
    _save_fig(REPORTS_DIR / "ser_confusion_matrix.png", "SER Confusion Matrix")

    return {"accuracy": acc, "weighted_f1": f1, "n_test": len(y_true)}


def evaluate_fusion_ablation() -> dict:
    import pickle

    df = generate_synthetic_sessions(n=500)
    feature_cols = [c for c in df.columns if c.startswith("f_")]
    X = df[feature_cols].values
    y = df["wellbeing_score"].values

    results = {}

    if FUSION_MODEL_PATH.exists():
        with open(FUSION_MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
        y_pred = bundle["model"].predict(X)
        results["full_fusion"] = {
            "mae": float(mean_absolute_error(y, y_pred)),
        }

    # Ablation: questionnaire-only (indices 14-18 approx)
    q_idx = list(range(14, 19))
    q_mean = X[:, q_idx].mean(axis=1)
    results["questionnaire_only"] = {"mae": float(mean_absolute_error(y, 100 - q_mean))}

    # Face-only
    fer_idx = list(range(0, 7))
    fer_neg = X[:, fer_idx][:, [4, 2, 0]].mean(axis=1)  # sad, fear, angry
    results["face_only"] = {"mae": float(mean_absolute_error(y, 100 - fer_neg * 100))}

    # Speech-only
    ser_idx = list(range(7, 15))
    ser_neg = X[:, ser_idx][:, [6, 3, 0]].mean(axis=1)
    results["speech_only"] = {"mae": float(mean_absolute_error(y, 100 - ser_neg * 100))}

    return results


def _sanitize_text(text: str) -> str:
    return text.replace("\u2014", "-").replace("\u2013", "-").encode("latin-1", errors="replace").decode("latin-1")


def _write_pdf_report(filename: str, title: str, sections: list[tuple[str, str]]) -> Path:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _sanitize_text(title), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    for heading, body in sections:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, _sanitize_text(heading), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for line in body.split("\n"):
            pdf.multi_cell(180, 6, _sanitize_text(line))
        pdf.ln(3)

    out = REPORTS_DIR / filename
    pdf.output(str(out))
    return out


def run_all() -> dict:
    ensure_directories()
    metadata = load_json(METADATA_PATH)

    print("Evaluating FER...")
    fer_res = evaluate_fer()
    metadata["evaluation_fer"] = fer_res

    print("Evaluating SER...")
    ser_res = evaluate_ser()
    metadata["evaluation_ser"] = ser_res

    print("Running fusion ablation...")
    fusion_res = evaluate_fusion_ablation()
    metadata["evaluation_fusion_ablation"] = fusion_res

    save_json(metadata, METADATA_PATH)

    _write_pdf_report(
        "fer_evaluation.pdf",
        "FER Model Evaluation",
        [
            ("Metrics", f"Accuracy: {fer_res.get('accuracy', 'N/A')}\nMacro F1: {fer_res.get('macro_f1', 'N/A')}"),
            ("Note", "See fer_confusion_matrix.png for confusion matrix."),
        ],
    )
    _write_pdf_report(
        "ser_evaluation.pdf",
        "SER Model Evaluation",
        [
            ("Metrics", f"Accuracy: {ser_res.get('accuracy', 'N/A')}\nWeighted F1: {ser_res.get('weighted_f1', 'N/A')}"),
        ],
    )

    ablation_text = "\n".join(f"{k}: MAE={v.get('mae', 'N/A'):.2f}" if isinstance(v.get('mae'), float) else f"{k}: {v}" for k, v in fusion_res.items())
    _write_pdf_report(
        "fusion_evaluation.pdf",
        "Fusion Model Ablation Study",
        [("Ablation Results (MAE)", ablation_text)],
    )

    _write_pdf_report(
        "final_project_documentation.pdf",
        "Talk2Mind - Final Project Documentation",
        [
            ("Overview", "Talk2Mind is a multimodal AI mental well-being assessment system using facial expression, speech emotion, and validated questionnaires (PHQ-9, GAD-7, DASS-21)."),
            ("Architecture", "Streamlit UI -> FER CNN + SER classifier + questionnaire scoring -> XGBoost fusion -> recommendations."),
            ("Limitations", "Fusion model trained on synthetic proxy labels. Not a medical diagnosis tool."),
            ("Future Work", "Real multimodal clinical datasets, transformer-based SER, mobile deployment."),
        ],
    )

    # Copy eda md to pdf if exists
    eda_md = REPORTS_DIR / "eda_report.md"
    if eda_md.exists():
        _write_pdf_report("eda_report.pdf", "Dataset EDA", [("Content", eda_md.read_text(encoding="utf-8")[:3000])])

    print("Evaluation complete. Reports saved to reports/")
    return metadata


if __name__ == "__main__":
    run_all()
