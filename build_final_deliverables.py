
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "experiment_results_gaussian.json"
OUTPUT_DIR = ROOT / "final_project_deliverables"
FIGURE_DIR = OUTPUT_DIR / "figures"
SEEDS = ("42", "123", "456")
CONDITIONS = ("R", "O", "B", "N", "F", "E", "A")
PBRL_CONDITIONS = ("B", "N", "F", "E", "A")
COLORS = {
    "R": "#717B86",
    "O": "#E28E2C",
    "B": "#3572A5",
    "N": "#3A9567",
    "F": "#8866A5",
    "E": "#B36B3C",
    "A": "#C94747",
}
LABELS = {
    "R": "Random policy",
    "O": "Oracle PPO",
    "B": "Baseline PbRL",
    "N": "Reward normalization",
    "F": "FIFO preference buffer",
    "E": "Reward ensemble",
    "A": "Combined interventions",
}
NAVY = colors.HexColor("#14263D")
INK = colors.HexColor("#1F2937")
MUTED = colors.HexColor("#5B6675")
TEAL = colors.HexColor("#168C8C")
TEAL_MPL = "#168C8C"
PALE = colors.HexColor("#F3F6F9")
WHITE = colors.white


def load_and_validate_results() -> dict[str, dict[str, dict[str, Any]]]:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Missing results file: {RESULTS_PATH}")
    with RESULTS_PATH.open(encoding="utf-8") as file:
        data = json.load(file)

    missing_conditions = [condition for condition in CONDITIONS if condition not in data]
    if missing_conditions:
        raise RuntimeError(f"Missing conditions in results: {missing_conditions}")

    for condition in CONDITIONS:
        for seed in SEEDS:
            if seed not in data[condition]:
                raise RuntimeError(f"Results are incomplete: {condition}, seed {seed} is missing")
            run = data[condition][seed]
            if condition == "R":
                continue
            if run.get("total_iterations") != 300 or len(run.get("iteration", [])) != 31:
                raise RuntimeError(
                    f"Results are incomplete: {condition}, seed {seed} "
                    "does not contain all 300 iterations"
                )
            if run.get("squash_actions") is not False:
                raise RuntimeError(
                    f"Policy mismatch: {condition}, seed {seed} was not run with the "
                    "plain Gaussian policy"
                )
            if run["iteration"][-1] != 300:
                raise RuntimeError(f"Run did not reach iteration 300: {condition}, seed {seed}")

    return data


def mean_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("Cannot summarize an empty sequence")
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def late_values(run: dict[str, Any], metric: str) -> list[float]:
    values = np.asarray(run[metric], dtype=float)
    iterations = np.asarray(run.get("iteration", []), dtype=float)
    if len(values) == 1 and len(iterations) == 0:
        return values.tolist()
    if len(values) != len(iterations):
        raise ValueError(f"{metric} and iteration arrays are misaligned")
    return values[iterations >= 240].tolist()


def late_stats(
    data: dict[str, dict[str, Any]], condition: str, metric: str
) -> tuple[float, float, list[float]]:
    per_seed = [float(np.mean(late_values(data[condition][seed], metric))) for seed in SEEDS]
    mean, sd = mean_sd(per_seed)
    return mean, sd, per_seed


def curve_stats(
    data: dict[str, dict[str, Any]], condition: str, metric: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    runs = [data[condition][seed] for seed in SEEDS]
    iterations = np.asarray(runs[0]["iteration"], dtype=float)
    values = np.asarray([run[metric] for run in runs], dtype=float)
    return iterations, values.mean(axis=0), values.std(axis=0, ddof=1)


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 160,
            "savefig.dpi": 260,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figures(data: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    configure_plotting()
    paths: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(8, 4.2))
    random_values = [
        float(data["R"][seed].get("final_return", data["R"][seed]["eval_mean"][-1]))
        for seed in SEEDS
    ]
    random_mean, random_sd = mean_sd(random_values)
    ax.axhline(random_mean, color=COLORS["R"], linestyle=":", linewidth=2)
    ax.fill_between(
        [0, 300],
        [random_mean - random_sd] * 2,
        [random_mean + random_sd] * 2,
        color=COLORS["R"],
        alpha=0.12,
        label=f"Random floor: {random_mean:.0f} +/- {random_sd:.0f}",
    )
    for condition in ("O",) + PBRL_CONDITIONS:
        x, mean, sd = curve_stats(data, condition, "eval_mean")
        ax.plot(x, mean, color=COLORS[condition], label=LABELS[condition], linewidth=1.8)
        ax.fill_between(x, mean - sd, mean + sd, color=COLORS[condition], alpha=0.12)
    ax.set(title="True-return learning curves", xlabel="Training iteration", ylabel="Evaluation return")
    ax.set_xlim(0, 300)
    ax.grid(alpha=0.22)
    ax.legend(ncol=2, frameon=False, loc="upper left")
    fig.tight_layout()
    paths["learning"] = FIGURE_DIR / "learning_curves.png"
    fig.savefig(paths["learning"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = list(CONDITIONS)
    bar_means: list[float] = []
    bar_sds: list[float] = []
    for condition in names:
        if condition == "R":
            vals = [
                float(data["R"][seed].get("final_return", data["R"][seed]["eval_mean"][-1]))
                for seed in SEEDS
            ]
        else:
            _, _, vals = late_stats(data, condition, "eval_mean")
        m, s = mean_sd(vals)
        bar_means.append(m)
        bar_sds.append(s)
    x_pos = np.arange(len(names))
    ax.bar(
        x_pos,
        bar_means,
        yerr=bar_sds,
        capsize=3,
        color=[COLORS[c] for c in names],
        edgecolor="white",
        linewidth=0.7,
    )
    ax.axhline(0, color="#1F2937", linewidth=0.8)
    ax.set_xticks(x_pos, [f"{c}\n{LABELS[c]}" for c in names], rotation=12, ha="right")
    ax.set(title="Late-training true return (iterations 240-300)", ylabel="Per-seed mean evaluation return")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    paths["late_returns"] = FIGURE_DIR / "late_return_summary.png"
    fig.savefig(paths["late_returns"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.1))
    for condition in ("O",) + PBRL_CONDITIONS:
        x, mean, sd = curve_stats(data, condition, "value_loss")
        ax.plot(x, np.maximum(mean, 1e-6), color=COLORS[condition], label=condition, linewidth=1.7)
        lo = np.maximum(mean - sd, 1e-6)
        hi = np.maximum(mean + sd, 1e-6)
        ax.fill_between(x, lo, hi, color=COLORS[condition], alpha=0.10)
    ax.set_yscale("log")
    ax.set(title="PPO value loss", xlabel="Training iteration", ylabel="Value loss (log scale)")
    ax.grid(alpha=0.2, which="both")
    ax.legend(ncol=3, frameon=False)
    fig.tight_layout()
    paths["value_loss"] = FIGURE_DIR / "value_loss.png"
    fig.savefig(paths["value_loss"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.1))
    for condition in PBRL_CONDITIONS:
        x, mean, sd = curve_stats(data, condition, "oracle_agreement")
        ax.plot(x, mean, color=COLORS[condition], label=condition, linewidth=1.7)
        ax.fill_between(x, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100),
                        color=COLORS[condition], alpha=0.10)
    ax.axhline(50, color="#777777", linestyle=":", label="Chance level")
    ax.axhline(80, color=TEAL_MPL, linestyle="--", alpha=0.8, label="Proposal reference (80%)")
    ax.set(title="Held-out oracle agreement", xlabel="Training iteration", ylabel="Agreement (%)", ylim=(40, 102))
    ax.grid(alpha=0.2)
    ax.legend(ncol=3, frameon=False)
    fig.tight_layout()
    paths["agreement"] = FIGURE_DIR / "oracle_agreement.png"
    fig.savefig(paths["agreement"])
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 4.0))
    for condition in PBRL_CONDITIONS:
        x, mean, sd = curve_stats(data, condition, "reward_correlation")
        ax1.plot(x, mean, color=COLORS[condition], label=condition, linewidth=1.7)
        ax1.fill_between(x, mean - sd, mean + sd, color=COLORS[condition], alpha=0.10)
    ax1.axhline(0.65, color=TEAL_MPL, linestyle="--", alpha=0.8, label="Proposal reference (0.65)")
    ax1.set(title="Reward correlation", xlabel="Iteration", ylabel="Pearson r", ylim=(-0.25, 1.05))
    ax1.grid(alpha=0.2)
    ax1.legend(ncol=2, frameon=False)
    for condition in ("E", "A"):
        x, mean, sd = curve_stats(data, condition, "ensemble_disagreement")
        ax2.plot(x, mean, color=COLORS[condition], label=condition, linewidth=1.7)
        ax2.fill_between(x, np.maximum(mean - sd, 0), mean + sd,
                         color=COLORS[condition], alpha=0.12)
    ax2.set(title="Ensemble disagreement", xlabel="Iteration", ylabel="Member prediction SD")
    ax2.grid(alpha=0.2)
    ax2.legend(frameon=False)
    fig.tight_layout()
    paths["ensemble"] = FIGURE_DIR / "correlation_and_uncertainty.png"
    fig.savefig(paths["ensemble"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.0))
    for condition in ("B", "N", "F", "E", "A"):
        x, mean, sd = curve_stats(data, condition, "num_preferences")
        ax.plot(x, mean, color=COLORS[condition], label=condition, linewidth=1.8)
        ax.fill_between(x, np.maximum(mean - sd, 0), mean + sd,
                        color=COLORS[condition], alpha=0.08)
    ax.axhline(2000, color=COLORS["F"], linestyle=":", alpha=0.6)
    ax.set(title="Preference memory over training", xlabel="Training iteration",
           ylabel="Retained preference labels")
    ax.grid(alpha=0.2)
    ax.legend(ncol=5, frameon=False)
    fig.tight_layout()
    paths["preferences"] = FIGURE_DIR / "preference_memory.png"
    fig.savefig(paths["preferences"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    boxes = [
        (0.3, "Policy\nPPO"),
        (2.2, "Rollout\n(s, a, r_true)"),
        (4.1, "Segments\ntrue reward stored"),
        (6.0, "Oracle\npair labels"),
        (7.9, "Reward model\nBradley-Terry"),
    ]
    for x, label in boxes:
        box = FancyBboxPatch((x, 1.55), 1.5, 1.05, boxstyle="round,pad=0.08",
                             facecolor="#EAF2F8", edgecolor="#3572A5", linewidth=1.4)
        ax.add_patch(box)
        ax.text(x + 0.75, 2.08, label, ha="center", va="center", fontsize=12, weight="bold")
    for x1, x2 in ((1.8, 2.2), (3.7, 4.1), (5.6, 6.0), (7.5, 7.9)):
        ax.add_patch(FancyArrowPatch((x1, 2.08), (x2, 2.08), arrowstyle="-|>",
                                     mutation_scale=11, linewidth=1.2, color="#354052"))
    ax.add_patch(FancyArrowPatch((8.65, 1.45), (0.95, 1.45), connectionstyle="arc3,rad=-0.26",
                                 arrowstyle="-|>", mutation_scale=11, linewidth=1.4, color=TEAL_MPL))
    ax.text(4.85, 0.35, "Learned reward trains PPO; true reward is used for oracle labels and evaluation only",
            ha="center", va="center", fontsize=10.5, color="#354052")
    ax.text(4.8, 3.35, "Fresh current-rollout pairs, held out from reward-model training, measure agreement",
            ha="center", va="center", fontsize=10, color="#354052")
    fig.tight_layout()
    paths["pipeline"] = FIGURE_DIR / "training_pipeline.png"
    fig.savefig(paths["pipeline"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.7))
    ax.axis("off")
    pseudocode = (
        "for iteration = 1 ... 300:\n"
        "  collect 2,048 steps with PPO; store executed actions and true rewards\n"
        "  split rollout into 25-step segments\n"
        "  label 20 segment pairs using sums of true environment rewards\n"
        "  sample fresh current-rollout pairs for held-out agreement\n"
        "  update reward model(s) with Bradley-Terry cross-entropy\n"
        "  normalize rewards / cap FIFO / ensemble according to condition\n"
        "  update PPO using learned rewards (true reward only for O)\n"
        "  every 10 iterations, evaluate on 10 true-reward episodes"
    )
    ax.text(0.04, 0.94, pseudocode, family="DejaVu Sans Mono", fontsize=9.3,
            va="top", linespacing=1.5, color="#203046")
    ax.set_title("Training algorithm (condition-specific interventions)", loc="left", fontsize=11, weight="bold")
    fig.tight_layout()
    paths["algorithm"] = FIGURE_DIR / "algorithm.png"
    fig.savefig(paths["algorithm"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    cards = [
        ("RQ1 | Reward scale", "Normalize learned rewards", "Value loss"),
        ("RQ2 | Data interference", "Bounded FIFO buffer", "Held-out agreement"),
        ("RQ3 | Distribution shift", "Three-model ensemble", "Reward correlation + spread"),
        ("RQ4 | Overall outcome", "Combine interventions", "Late true return"),
    ]
    for idx, (title, fix, metric) in enumerate(cards):
        x = 0.04 + (idx % 2) * 0.48
        y = 0.54 - (idx // 2) * 0.48
        box = FancyBboxPatch((x, y), 0.42, 0.36, transform=ax.transAxes,
                             boxstyle="round,pad=0.015", facecolor="#F1F6F8",
                             edgecolor="#B7C7D5", linewidth=1.0)
        ax.add_patch(box)
        ax.text(x + 0.02, y + 0.29, title, transform=ax.transAxes,
                fontsize=8.8, weight="bold", color="#16324F")
        ax.text(x + 0.02, y + 0.19, fix, transform=ax.transAxes, fontsize=8.3, color="#283747")
        ax.text(x + 0.02, y + 0.08, "Measure: " + metric, transform=ax.transAxes,
                fontsize=7.6, color="#168C8C")
    fig.tight_layout()
    paths["questions"] = FIGURE_DIR / "research_questions.png"
    fig.savefig(paths["questions"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.axis("off")
    design_rows = [
        ["ID", "PPO reward", "Scaling", "Preference memory", "Reward model"],
        ["R", "None", "-", "-", "-"],
        ["O", "True reward", "-", "-", "-"],
        ["B", "Learned", "None", "Unbounded", "Single"],
        ["N", "Learned", "Running norm.", "Unbounded", "Single"],
        ["F", "Learned", "None", "FIFO, K=2,000", "Single"],
        ["E", "Learned", "None", "Unbounded", "Ensemble of 3"],
        ["A", "Learned", "Running norm.", "FIFO, K=2,000", "Ensemble of 3"],
    ]
    table = ax.table(
        cellText=design_rows[1:],
        colLabels=design_rows[0],
        cellLoc="center",
        loc="center",
        colWidths=[0.08, 0.17, 0.19, 0.27, 0.23],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.65)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#C4CED8")
        if row == 0:
            cell.set_facecolor("#14263D")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#F3F6F9" if row % 2 else "#FFFFFF")
            if col == 0:
                cell.get_text().set_weight("bold")
                cell.get_text().set_color(COLORS.get(design_rows[row][0], "#1F2937"))
    ax.set_title(
        "Experimental conditions: individual interventions and combined A",
        loc="left",
        fontsize=11,
        weight="bold",
        color="#14263D",
        pad=10,
    )
    fig.tight_layout()
    paths["design"] = FIGURE_DIR / "condition_matrix.png"
    fig.savefig(paths["design"])
    plt.close(fig)
    return paths


def pbrl_late_summary(data: dict[str, dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for condition in CONDITIONS:
        if condition == "R":
            returns = [
                float(data["R"][seed].get("final_return", data["R"][seed]["eval_mean"][-1]))
                for seed in SEEDS
            ]
            rm, rs = mean_sd(returns)
            summary[condition] = {"return": rm, "return_sd": rs, "return_by_seed": returns}
            continue

        ret_mean, ret_sd, ret_seed = late_stats(data, condition, "eval_mean")
        agr = corr = vl = None
        if condition in PBRL_CONDITIONS:
            agr, _, _ = late_stats(data, condition, "oracle_agreement")
            corr, _, _ = late_stats(data, condition, "reward_correlation")
            vl, _, _ = late_stats(data, condition, "value_loss")
        summary[condition] = {
            "return": ret_mean,
            "return_sd": ret_sd,
            "return_by_seed": ret_seed,
            "agreement": agr,
            "correlation": corr,
            "value_loss": vl,
        }
    return summary


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def table_style(header=True) -> TableStyle:
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("LEADING", (0, 0), (-1, -1), 8.6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#BBC5CF")),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
    return TableStyle(commands)


def image_flowable(path: Path, width: float, caption: str, styles) -> list[Any]:
    from reportlab.lib.utils import ImageReader

    iw, ih = ImageReader(str(path)).getSize()
    image = Image(str(path), width=width, height=width * ih / iw)
    return [
        image,
        Paragraph(caption, styles["Caption"]),
        Spacer(1, 5),
    ]


def write_ieee_report(data: dict[str, dict[str, dict[str, Any]]],
                      summary: dict[str, dict[str, Any]], figures: dict[str, Path]) -> Path:
    output = OUTPUT_DIR / "PbRL_Fall_2026_IEEE_Report.pdf"
    page_w, page_h = letter
    margin_x = 0.58 * inch
    top = 0.58 * inch
    bottom = 0.55 * inch
    gap = 0.22 * inch
    col_w = (page_w - 2 * margin_x - gap) / 2
    col_h = page_h - top - bottom

    def page_footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#C8D0D9"))
        canvas.setLineWidth(0.4)
        canvas.line(margin_x, 0.39 * inch, page_w - margin_x, 0.39 * inch)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(margin_x, 0.23 * inch, "Arun S V | CS 5100 | Fall 2026")
        canvas.drawRightString(page_w - margin_x, 0.23 * inch, str(doc.page))
        canvas.restoreState()

    def first_page(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.rect(0, page_h - 0.13 * inch, page_w, 0.13 * inch, fill=1, stroke=0)
        page_footer(canvas, doc)
        canvas.restoreState()

    def body_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(margin_x, page_h - 0.34 * inch, "PREFERENCE-BASED REINFORCEMENT LEARNING")
        page_footer(canvas, doc)
        canvas.restoreState()

    title_frame = Frame(margin_x, bottom, page_w - 2 * margin_x, page_h - top - bottom,
                        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="title")
    left = Frame(margin_x, bottom, col_w, col_h, leftPadding=0, rightPadding=0,
                 topPadding=0, bottomPadding=0, id="left")
    right = Frame(margin_x + col_w + gap, bottom, col_w, col_h, leftPadding=0,
                  rightPadding=0, topPadding=0, bottomPadding=0, id="right")
    doc = BaseDocTemplate(
        str(output),
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=top,
        bottomMargin=bottom,
        title="Preference-Based Reinforcement Learning on HalfCheetah-v4",
        author="Arun S V",
    )
    doc.addPageTemplates(
        [
            PageTemplate(id="Title", frames=[title_frame], onPage=first_page),
            PageTemplate(id="TwoCol", frames=[left, right], onPage=body_page),
        ]
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="PaperTitle", fontName="Helvetica-Bold", fontSize=20,
                              leading=23, alignment=TA_CENTER, textColor=NAVY, spaceAfter=8))
    styles.add(ParagraphStyle(name="Author", fontName="Helvetica", fontSize=10.5,
                              leading=14, alignment=TA_CENTER, textColor=INK, spaceAfter=12))
    styles.add(ParagraphStyle(name="AbstractLabel", fontName="Helvetica-Bold", fontSize=9,
                              leading=11, alignment=TA_LEFT, textColor=NAVY, spaceAfter=3))
    styles.add(ParagraphStyle(name="AbstractText", fontName="Helvetica", fontSize=9,
                              leading=12, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=6))
    styles.add(ParagraphStyle(name="IndexTerms", fontName="Helvetica", fontSize=8.5,
                              leading=11, alignment=TA_JUSTIFY, textColor=INK, spaceBefore=4))
    styles.add(ParagraphStyle(name="PaperBody", fontName="Helvetica", fontSize=8.3,
                              leading=10.2, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=5))
    styles.add(ParagraphStyle(name="PaperHeading", fontName="Helvetica-Bold", fontSize=10,
                              leading=12, alignment=TA_CENTER, textColor=NAVY,
                              spaceBefore=7, spaceAfter=4, keepWithNext=True))
    styles.add(ParagraphStyle(name="SubHeading", fontName="Helvetica-Bold", fontSize=8.6,
                              leading=10, alignment=TA_LEFT, textColor=INK,
                              spaceBefore=4, spaceAfter=2, keepWithNext=True))
    styles.add(ParagraphStyle(name="Caption", fontName="Helvetica", fontSize=7.4,
                              leading=8.8, alignment=TA_CENTER, textColor=MUTED, spaceAfter=4))
    styles.add(ParagraphStyle(name="Ref", fontName="Helvetica", fontSize=7.2,
                              leading=8.5, alignment=TA_LEFT, leftIndent=8,
                              firstLineIndent=-8, spaceAfter=3))
    styles.add(ParagraphStyle(name="Small", fontName="Helvetica", fontSize=7.5,
                              leading=9, alignment=TA_LEFT, textColor=INK))

    table_rows = [["Cond.", "Late return", "Agreement", "Corr.", "Value loss"]]
    for condition in CONDITIONS:
        item = summary[condition]
        ret = f"{item['return']:+.0f} +/- {item['return_sd']:.0f}"
        if condition == "R":
            table_rows.append([condition, ret, "-", "-", "-"])
        elif condition in PBRL_CONDITIONS:
            table_rows.append(
                [
                    condition,
                    ret,
                    f"{item['agreement']:.1f}%",
                    f"{item['correlation']:.2f}",
                    f"{item['value_loss']:.2g}",
                ]
            )
        else:
            table_rows.append([condition, ret, "-", "-", "-"])
    summary_table = Table(table_rows, colWidths=[0.42 * inch, 0.92 * inch,
                                                  0.72 * inch, 0.55 * inch, 0.72 * inch],
                         repeatRows=1, hAlign="LEFT")
    summary_table.setStyle(table_style())

    abstract = (
        "Preference-based reinforcement learning (PbRL) replaces hand-designed rewards with "
        "a learned reward model trained from pairwise trajectory preferences. We evaluate three "
        "targeted interventions for reward-scale instability, stale preference data, and reward-model "
        "uncertainty on HalfCheetah-v4. A critical data-path correction ensures the synthetic oracle "
        "labels segments using true environment rewards rather than the learned reward used by PPO; "
        "held-out agreement pairs are drawn from the current rollout and excluded from training. "
        "We compare a random policy, true-reward PPO, baseline PbRL, each individual intervention, "
        "and their combination for 300 iterations over seeds 42, 123, and 456. Reporting focuses on "
        "late-training true returns and matching diagnostics, with seed-level variability shown. "
        f"The combined intervention's late return is {summary['A']['return']:.1f} +/- "
        f"{summary['A']['return_sd']:.1f}; the true-reward PPO reference is "
        f"{summary['O']['return']:.1f} +/- {summary['O']['return_sd']:.1f}. "
        "Diagnostic improvements and task return do not always move together; conclusions are "
        "therefore framed as evidence from a small controlled ablation, not a universal performance claim."
    )

    story: list[Any] = [
        Spacer(1, 0.34 * inch),
        p("Preference-Based Reinforcement Learning on HalfCheetah-v4", styles["PaperTitle"]),
        p("Failure-Mode Diagnostics and a Controlled 300-Iteration Intervention Ablation",
          ParagraphStyle("Subtitle", parent=styles["Author"], fontSize=11, leading=14, spaceAfter=7)),
        p("Arun S V", styles["Author"]),
        p("CS 5100: Foundations of Artificial Intelligence | Northeastern University | Fall 2026",
          ParagraphStyle("Affiliation", parent=styles["Author"], fontSize=9, leading=11, spaceAfter=13)),
        p("Abstract", styles["AbstractLabel"]),
        p(abstract, styles["AbstractText"]),
        p("<b>Index Terms</b> - preference-based reinforcement learning, reward learning, PPO, "
          "HalfCheetah, reward normalization, FIFO replay, ensembles, ablation study.",
          styles["IndexTerms"]),
        NextPageTemplate("TwoCol"),
        PageBreak(),
    ]

    def heading(text: str) -> Paragraph:
        return p(text, styles["PaperHeading"])

    def subheading(text: str) -> Paragraph:
        return p(text, styles["SubHeading"])

    story.extend(
        [
            heading("I. INTRODUCTION"),
            p(
                "Reward specification is a central difficulty in reinforcement learning. A proxy "
                "reward can be misspecified or exploited, while preferences over short behavior "
                "segments offer an alternative supervision signal. In PbRL, an oracle compares two "
                "segments, a reward model learns to rank them, and a policy is optimized against the "
                "model's predicted reward [1]. This work studies that loop on HalfCheetah-v4, a "
                "continuous-control MuJoCo task, using a synthetic oracle that ranks segments by "
                "their true cumulative environment reward.",
                styles["PaperBody"],
            ),
            p(
                "The motivating evidence comes from the earlier Spring 2026 project [10]. Its "
                "HalfCheetah PbRL results were unstable, with diagnostics suggesting reward-scale "
                "drift, growing preference-data interference, and policy-induced distribution shift. "
                "The Fall project isolates three interventions: running reward normalization (N), "
                "a bounded FIFO preference buffer (F), and a three-model reward ensemble (E), plus "
                "their combination (A). The goal is to measure each intervention against its target "
                "diagnostic and against true task return, not to assume that any fix must improve "
                "every metric.",
                styles["PaperBody"],
            ),
            heading("II. QUESTIONS AND EXPECTATIONS"),
            p(
                "<b>RQ1 (scale):</b> Does reward normalization alter PPO value-loss behavior? "
                "<b>RQ2 (interference):</b> Does a FIFO cap retain recent labels and maintain "
                "held-out oracle agreement? <b>RQ3 (shift):</b> How do ensemble correlation and "
                "member disagreement evolve as the policy changes? <b>RQ4 (overall):</b> Do the "
                "individual interventions combine into stronger true-reward performance?",
                styles["PaperBody"],
            ),
            p(
                "The proposal's directional expectations were that N would keep value loss away from "
                "near-zero collapse, F would preserve held-out agreement near or above 80%, E would "
                "keep late reward correlation above 0.65, and A would achieve positive return while "
                "outperforming individual fixes. We evaluate these as hypotheses, not as guaranteed "
                "outcomes.",
                styles["PaperBody"],
            ),
            heading("III. METHOD"),
            subheading("A. Preference-learning loop"),
            p(
                "At each iteration, PPO collects 2,048 environment steps. The rollout is partitioned "
                "into 25-step segments. Twenty segment pairs are labeled by a deterministic synthetic "
                "oracle using sums of true per-step rewards. A reward model receives state-action "
                "inputs and is trained with Bradley-Terry cross-entropy. PPO then updates from the "
                "predicted reward; the true reward is used for oracle supervision and evaluation, "
                "not as the PbRL policy-optimization signal.",
                styles["PaperBody"],
            ),
            p(
                "For a segment sigma, the model score is R_hat(sigma)=sum_t r_hat(s_t,a_t). "
                "Bradley-Terry assigns P(sigma_1 preferred)=exp(R_hat_1)/"
                "(exp(R_hat_1)+exp(R_hat_2)); cross-entropy trains this probability against the "
                "oracle label, including soft labels for ties.",
                styles["PaperBody"],
            ),
            *image_flowable(
                figures["pipeline"],
                col_w,
                "Fig. 1. Corrected data and optimization flow. True rewards reach the oracle and evaluator; the PbRL policy trains on learned rewards.",
                styles,
            ),
            subheading("B. Data-path and evaluation corrections"),
            p(
                "Segment records used for oracle labeling now carry the aligned true environment "
                "reward sequence. Previously, a rollout's PPO reward column could contain learned "
                "predictions, creating self-labeling preferences. This correction is essential to "
                "the validity of the PbRL results. Held-out oracle-agreement pairs are separately "
                "sampled from the current rollout and excluded from reward-model training, limiting "
                "leakage from old policy distributions. These evaluation pairs measure ranking "
                "agreement; reward correlation is computed on true-versus-predicted per-step rewards "
                "from the rollout.",
                styles["PaperBody"],
            ),
            subheading("C. Interventions"),
            p(
                "<b>N:</b> running Welford reward statistics normalize learned rewards before PPO. "
                "<b>F:</b> preference storage is FIFO with capacity K=2,000 labels. "
                "<b>E:</b> three independently initialized reward models are trained on bootstrap "
                "resamples; their mean prediction is used and across-member standard deviation is "
                "logged. <b>A:</b> combines N, F, and E. The code uses a running normalizer, not a "
                "per-rollout-only normalizer. Active query selection and uncertainty penalties are "
                "not enabled in this matrix.",
                styles["PaperBody"],
            ),
            p("Algorithm 1. Condition-specific online PbRL iteration.", styles["Caption"]),
            Preformatted(
                "Collect rollout; store true rewards separately.\n"
                "Split into 25-step segments; label 20 pairs by oracle.\n"
                "Sample held-out current-rollout pairs; exclude from fitting.\n"
                "Train reward model(s) with Bradley-Terry cross-entropy.\n"
                "Apply N/F/E components selected by condition.\n"
                "Update PPO from learned reward; evaluate true return.",
                ParagraphStyle(
                    "Algorithm",
                    fontName="Courier",
                    fontSize=6.9,
                    leading=8.3,
                    textColor=INK,
                    leftIndent=3,
                    rightIndent=3,
                    spaceBefore=2,
                    spaceAfter=5,
                ),
            ),
            heading("IV. EXPERIMENTAL DESIGN"),
            p(
                "The seven conditions are R (random floor), O (PPO with true reward), B (baseline "
                "PbRL), N, F, E, and A. Trained conditions run for 300 iterations at seeds 42, 123, "
                "and 456. Each learned condition therefore receives 6,000 oracle labels in total "
                "before applying any buffer cap; F and A retain at most 2,000 at a time. Evaluation "
                "uses 10 episodes every 10 iterations. Network widths are 64; policy/value learning "
                "rate is 3e-4, reward-model learning rate is 1e-3, reward-model batches contain 32 "
                "pairs and train for 10 epochs. PPO uses gamma=0.99 and GAE lambda=0.95.",
                styles["PaperBody"],
            ),
            p(
                "Continuous actions use a plain Gaussian policy, matching the proposal's policy "
                "family. Samples are clipped to the environment bounds before execution; the reward "
                "model and segment records receive the executed actions. The policy log probability "
                "is evaluated on the original Gaussian sample. This implementation detail is held "
                "constant across all trained conditions and should be kept in mind when interpreting "
                "the comparison with earlier tanh-squashed pilots.",
                styles["PaperBody"],
            ),
            subheading("Metrics and aggregation"),
            p(
                "Primary performance is true environment return. The primary table reports each "
                "seed's mean over evaluation checkpoints in iterations 240-300, then the across-seed "
                "mean and sample standard deviation (n=3). Learning curves show across-seed mean "
                "and sample-standard-deviation bands. Oracle agreement, reward correlation, value "
                "loss, preference count, and ensemble disagreement are interpreted as diagnostics. "
                "With three seeds, estimates are descriptive; no significance claim is made.",
                styles["PaperBody"],
            ),
            *image_flowable(
                figures["learning"],
                col_w,
                "Fig. 3. True-return learning curves, mean and sample SD across three seeds.",
                styles,
            ),
            heading("V. RESULTS"),
            p(
                "Table I reports late-training summaries. For learned conditions, agreement, "
                "correlation, and value loss are averages across the same final-20% checkpoints, "
                "first summarized within each seed. The return bars and curves in Figs. 4-7 show "
                "the spread as well as the central tendency.",
                styles["PaperBody"],
            ),
            p(
                "TABLE I. LATE-TRAINING SUMMARY (ITERATIONS 240-300; RETURN IS MEAN +/- SD "
                "ACROSS SEEDS; DIAGNOSTICS ARE SEED-AVERAGED).",
                styles["Caption"],
            ),
            summary_table,
            Spacer(1, 5),
            *image_flowable(
                figures["late_returns"],
                col_w,
                "Fig. 4. Per-seed late-training return means; bars show across-seed SD.",
                styles,
            ),
            subheading("RQ1: reward scale"),
            p(
                f"N's late-training value loss is {summary['N']['value_loss']:.3g}, compared with "
                f"{summary['B']['value_loss']:.3g} for B and {summary['A']['value_loss']:.3g} for A. "
                "The scale difference is visible in Fig. 5. This supports a strong effect of "
                "normalization on the value-loss scale in this implementation. It does not by itself "
                "establish a task-return benefit; return must be considered separately.",
                styles["PaperBody"],
            ),
            *image_flowable(
                figures["value_loss"],
                col_w,
                "Fig. 5. PPO value loss; logarithmic scale is used to show scale differences.",
                styles,
            ),
            subheading("RQ2: bounded FIFO memory"),
            p(
                f"F retains a maximum of 2,000 labels, versus an expanding database reaching "
                f"{int(data['B']['42']['num_preferences'][-1]):,} for B. Late held-out agreement is "
                f"{summary['F']['agreement']:.1f}% for F and {summary['B']['agreement']:.1f}% for B. "
                "The cap changes the memory footprint by design; whether agreement is preserved is "
                "read from the held-out metric rather than inferred from the cap alone.",
                styles["PaperBody"],
            ),
            *image_flowable(
                figures["agreement"],
                col_w,
                "Fig. 6. Held-out current-rollout oracle agreement; dashed line marks the proposal's 80% reference.",
                styles,
            ),
            subheading("RQ3: ensembles and distribution shift"),
            p(
                f"E late reward correlation is {summary['E']['correlation']:.2f}, and A's is "
                f"{summary['A']['correlation']:.2f}. The 0.65 reference is shown for context. "
                "Correlation and ensemble disagreement are complementary: correlation measures "
                "alignment with true per-step rewards on the current rollout, while disagreement "
                "measures spread among ensemble members and is not itself a calibrated error bar.",
                styles["PaperBody"],
            ),
            *image_flowable(
                figures["ensemble"],
                col_w,
                "Fig. 7. Reward correlation and ensemble disagreement across training.",
                styles,
            ),
            subheading("RQ4: task return and combination"),
            p(
                f"The combined condition A has a late return of {summary['A']['return']:.1f} +/- "
                f"{summary['A']['return_sd']:.1f}; B has {summary['B']['return']:.1f} +/- "
                f"{summary['B']['return_sd']:.1f}, and O has {summary['O']['return']:.1f} +/- "
                f"{summary['O']['return_sd']:.1f}. Per-seed values and the uncertainty bands are "
                "important: n=3 is small, and a mean difference alone is not evidence that one "
                "condition reliably dominates another. The combined condition is assessed against "
                "each single fix using the same seeds and the same late-training window.",
                styles["PaperBody"],
            ),
            *image_flowable(
                figures["preferences"],
                col_w,
                "Fig. 8. Retained preferences. FIFO conditions plateau at the configured cap.",
                styles,
            ),
            heading("VI. DISCUSSION"),
            p(
                "The corrected data pipeline makes this comparison materially different from "
                "pre-correction PbRL runs, which are excluded from the final analysis. O and R are "
                "not invalidated by the oracle self-labeling bug, but the current O values also use "
                "the consistent plain-Gaussian action policy selected for this matrix. As a result, "
                "the final conclusions are based on the corrected 300-iteration runs rather than "
                "early pilots or pre-fix preference-learning results.",
                styles["PaperBody"],
            ),
            p(
                "The intervention hypotheses are separable. Reward normalization can reduce value "
                "loss without necessarily increasing true return. FIFO guarantees a bounded label "
                "set, but a bounded set is not proof of better reward generalization. Ensembles "
                "provide disagreement diagnostics, but large spread can accompany both useful "
                "uncertainty information and unstable learning. The results therefore support a "
                "diagnostic ablation, not an assertion that all three fixes jointly solve PbRL.",
                styles["PaperBody"],
            ),
            subheading("Limitations"),
            p(
                "This study uses one MuJoCo task, a synthetic reward-based oracle, three random "
                "seeds, and a finite 300-iteration budget. It does not measure human preference "
                "quality or feedback efficiency against a human annotator. The plain Gaussian is "
                "clipped at the action boundary, so its executed-action distribution is not an "
                "untruncated Gaussian. Reported standard deviations describe seed variation, not "
                "confidence intervals. Results should not be generalized beyond this setup without "
                "additional environments, seeds, and policy-distribution controls.",
                styles["PaperBody"],
            ),
            heading("VII. CONCLUSION"),
            p(
                "This work implements and evaluates reward normalization, bounded FIFO preference "
                "memory, and reward-model ensembles in a corrected online PbRL pipeline. The central "
                "contribution is a controlled comparison that pairs each intervention with its "
                "target diagnostic and reports true task return under a consistent policy setup. "
                "The final interpretation follows the evidence condition by condition: a diagnostic "
                "can improve even when overall return does not, and variability across seeds limits "
                "the strength of ranking claims. This is a more informative result than presenting "
                "a single best run as proof of success.",
                styles["PaperBody"],
            ),
            heading("REFERENCES"),
        ]
    )

    references = [
        "[1] P. F. Christiano et al., \"Deep reinforcement learning from human preferences,\" "
        "Advances in Neural Information Processing Systems, vol. 30, 2017.",
        "[2] J. Schulman et al., \"Proximal policy optimization algorithms,\" arXiv:1707.06347, 2017.",
        "[3] J. Schulman et al., \"High-dimensional continuous control using generalized advantage "
        "estimation,\" in Proc. ICLR, 2016.",
        "[4] R. A. Bradley and M. E. Terry, \"Rank analysis of incomplete block designs: I. The method "
        "of paired comparisons,\" Biometrika, vol. 39, no. 3/4, pp. 324-345, 1952.",
        "[5] K. Lee, L. Smith, and P. Abbeel, \"PEBBLE: Feedback-efficient interactive reinforcement "
        "learning via relabeling experience and unsupervised pre-training,\" in Proc. ICML, 2021.",
        "[6] B. Lakshminarayanan, A. Pritzel, and C. Blundell, \"Simple and scalable predictive "
        "uncertainty estimation using deep ensembles,\" in Proc. NeurIPS, 2017.",
        "[7] L. Gao, J. Schulman, and J. Hilton, \"Scaling laws for reward model overoptimization,\" "
        "in Proc. ICML, 2023.",
        "[8] L. Ouyang et al., \"Training language models to follow instructions with human feedback,\" "
        "in Proc. NeurIPS, 2022.",
        "[9] S. Huang et al., \"CleanRL: High-quality single-file implementations of deep reinforcement "
        "learning algorithms,\" Journal of Machine Learning Research, vol. 23, no. 274, pp. 1-18, 2022.",
        "[10] A. S. V. and J. N. Kumar, \"Preference-based reinforcement learning on HalfCheetah-v4,\" "
        "CS 5180 course project report, Northeastern University, Spring 2026.",
    ]
    story.extend(p(ref, styles["Ref"]) for ref in references)
    doc.build(story)
    return output


def slide_specs(summary: dict[str, dict[str, Any]], figures: dict[str, Path]) -> list[dict[str, Any]]:
    return [
        {
            "kicker": "FALL 2026 | CS 5100",
            "title": "Preference-Based Reinforcement Learning on HalfCheetah-v4",
            "bullets": [
                "A controlled study of reward normalization, FIFO preference memory, and reward ensembles.",
                f"Combined A late return: {summary['A']['return']:.0f} +/- {summary['A']['return_sd']:.0f}.",
                "Author: Arun S V | Northeastern University",
            ],
            "figure": figures["late_returns"],
            "cover": True,
            "caption": "Corrected 300-iteration results",
        },
        {
            "kicker": "01 | MOTIVATION",
            "title": "Learning rewards from comparisons",
            "bullets": [
                "PbRL learns a reward model from pairwise trajectory preferences, then trains PPO against that learned signal.",
                "Continuous control creates scale drift, stale preference data, and policy-induced distribution shift.",
                "This study isolates three targeted interventions instead of assuming they all improve return.",
            ],
            "figure": figures["pipeline"],
            "caption": "Correct oracle/data path",
        },
        {
            "kicker": "02 | QUESTIONS",
            "title": "Each intervention has a measurable target",
            "bullets": [
                "RQ1: normalization and PPO value-loss behavior.",
                "RQ2: FIFO memory and current-rollout oracle agreement.",
                "RQ3: ensemble correlation and disagreement under shift.",
                "RQ4: late true return of the combined system versus single fixes and oracle PPO.",
            ],
            "figure": figures["questions"],
            "caption": "Questions, interventions, and diagnostics",
        },
        {
            "kicker": "03 | PIPELINE",
            "title": "True reward labels the oracle; learned reward trains PbRL",
            "bullets": [
                "Collect 2,048 steps, form 25-step segments, and label 20 pairs per iteration.",
                "The synthetic oracle compares sums of true environment rewards.",
                "PPO uses learned rewards in B/N/F/E/A; true reward is reserved for O and evaluation.",
            ],
            "figure": figures["pipeline"],
            "caption": "Corrected training and evaluation path",
        },
        {
            "kicker": "04 | ALGORITHM",
            "title": "Online reward learning and PPO updates",
            "bullets": [
                "Bradley-Terry cross-entropy trains one reward model or a 3-member ensemble.",
                "Fresh held-out pairs come from the current rollout and are excluded from training.",
                "Every 10 iterations, evaluate on 10 episodes using true environment reward.",
            ],
            "figure": figures["design"],
            "caption": "Condition-specific iteration loop",
        },
        {
            "kicker": "05 | EXPERIMENT",
            "title": "Matched 300-iteration comparisons",
            "bullets": [
                "Conditions: R, O, B, N, F, E, A; seeds 42, 123, 456.",
                "HalfCheetah-v4; 2,048 rollout steps per iteration; plain Gaussian actions clipped to bounds.",
                "B/N/E collect 6,000 labels; F/A retain at most 2,000 FIFO labels.",
                "Report late-window means and across-seed variation; n=3 is descriptive.",
            ],
            "figure": figures["algorithm"],
            "caption": "Protocol summarized",
        },
        {
            "kicker": "06 | LEARNING CURVES",
            "title": "Task return evolves differently across seeds",
            "bullets": [
                "Curves show true-reward evaluations, not learned-reward scores.",
                "Shaded bands represent sample standard deviation across seeds.",
                "Compare late-window behavior as well as individual trajectories.",
            ],
            "figure": figures["learning"],
            "caption": "300-iteration return curves",
        },
        {
            "kicker": "07 | PRIMARY OUTCOME",
            "title": "Late-training return: mean and seed spread",
            "bullets": [
                f"O (true-reward PPO): {summary['O']['return']:.0f} +/- {summary['O']['return_sd']:.0f}.",
                f"B (baseline PbRL): {summary['B']['return']:.0f} +/- {summary['B']['return_sd']:.0f}.",
                f"A (combined): {summary['A']['return']:.0f} +/- {summary['A']['return_sd']:.0f}.",
                "Bars summarize iterations 240-300 per seed; error bars show sample SD across seeds.",
            ],
            "figure": figures["late_returns"],
            "caption": "Late-training window: iterations 240-300",
        },
        {
            "kicker": "08 | RQ1: SCALE",
            "title": "Normalization changes the value-loss scale",
            "bullets": [
                f"B late value loss: {summary['B']['value_loss']:.3g}.",
                f"N late value loss: {summary['N']['value_loss']:.3g}.",
                "Interpret value loss as a training diagnostic, not as a direct performance score.",
                "Return effects are evaluated separately.",
            ],
            "figure": figures["value_loss"],
            "caption": "PPO value loss across training",
        },
        {
            "kicker": "09 | RQ2: MEMORY",
            "title": "FIFO caps labels; held-out agreement tests accuracy",
            "bullets": [
                f"F late agreement: {summary['F']['agreement']:.1f}%; B: {summary['B']['agreement']:.1f}%.",
                "FIFO capacity is 2,000 labels; the baseline database grows with training.",
                "Agreement uses fresh current-rollout pairs excluded from reward-model fitting.",
            ],
            "figure": figures["agreement"],
            "caption": "Held-out oracle agreement",
        },
        {
            "kicker": "10 | RQ3: SHIFT",
            "title": "Correlation and ensemble spread are complementary",
            "bullets": [
                f"E late reward correlation: {summary['E']['correlation']:.2f}.",
                f"A late reward correlation: {summary['A']['correlation']:.2f}.",
                "Member disagreement measures ensemble spread; it is not a calibrated prediction error.",
            ],
            "figure": figures["ensemble"],
            "caption": "Reward correlation and ensemble disagreement",
        },
        {
            "kicker": "11 | TAKEAWAYS",
            "title": "What the ablation can—and cannot—show",
            "bullets": [
                "The oracle data-path correction is necessary for valid PbRL preference labels.",
                "Evaluate each fix on its target diagnostic and on true return; these outcomes can diverge.",
                "Three seeds on one task support careful, descriptive conclusions—not universal claims.",
                "Final report includes per-seed results, all curves, methods, and limitations.",
            ],
            "figure": figures["late_returns"],
            "caption": "Use the measured results, not a single best run",
        },
    ]


def draw_paragraph(canvas, text: str, x: float, top: float, width: float,
                   font_size: float, color=INK, leading=None, bold=False) -> float:
    style = ParagraphStyle(
        f"slide-{font_size}-{bold}",
        fontName="Helvetica-Bold" if bold else "Helvetica",
        fontSize=font_size,
        leading=leading or font_size * 1.28,
        textColor=color,
        alignment=TA_LEFT,
        spaceAfter=0,
    )
    para = Paragraph(text, style)
    _, height = para.wrap(width, 10 * inch)
    para.drawOn(canvas, x, top - height)
    return height


def draw_slide(canvas, spec: dict[str, Any], x: float, y: float,
               width: float, height: float, page_no: int) -> None:
    scale = min(width / (13.333 * inch), height / (7.5 * inch))
    margin = 0.48 * inch * scale
    header_h = 0.84 * inch * scale
    canvas.saveState()
    canvas.setFillColor(PALE)
    canvas.rect(x, y, width, height, fill=1, stroke=0)
    canvas.setFillColor(NAVY)
    canvas.rect(x, y + height - header_h, width, header_h, fill=1, stroke=0)
    canvas.setFillColor(TEAL)
    canvas.rect(x, y + height - header_h, 0.12 * inch * scale, header_h, fill=1, stroke=0)
    draw_paragraph(canvas, spec["kicker"], x + margin, y + height - 0.18 * inch * scale,
                   width - 2 * margin, 9.5 * scale, colors.HexColor("#90D5D0"),
                   leading=11 * scale, bold=True)
    title_size = (25 if spec.get("cover") else 20) * scale
    title_y = y + height - (0.43 if spec.get("cover") else 0.46) * inch * scale
    draw_paragraph(canvas, spec["title"], x + margin, title_y,
                   width - 2 * margin, title_size, WHITE, leading=title_size * 1.05, bold=True)

    body_top = y + height - header_h - 0.32 * inch * scale
    body_bottom = y + 0.35 * inch * scale
    body_h = body_top - body_bottom
    fig_path = spec.get("figure")
    if fig_path:
        text_w = width * 0.32
        gap = width * 0.035
        img_x = x + margin + text_w + gap
        img_w = width - (img_x - x) - margin
        img_h = body_h * 0.86
        img_y = body_bottom + (body_h - img_h) * 0.52
        canvas.setFillColor(WHITE)
        canvas.roundRect(img_x - 0.05 * inch * scale, img_y - 0.05 * inch * scale,
                         img_w + 0.1 * inch * scale, img_h + 0.1 * inch * scale,
                         0.08 * inch * scale, fill=1, stroke=0)
        canvas.drawImage(str(fig_path), img_x, img_y, width=img_w, height=img_h,
                         preserveAspectRatio=True, anchor="c", mask="auto")
        cap = spec.get("caption", "")
        if cap:
            draw_paragraph(canvas, cap, img_x, img_y - 0.08 * inch * scale, img_w,
                           8.2 * scale, MUTED, leading=9 * scale)
        bullets_x = x + margin
        bullets_w = text_w - 0.08 * inch * scale
    else:
        bullets_x = x + margin
        bullets_w = width - 2 * margin

    current_top = body_top - 0.06 * inch * scale
    base_font = (16 if spec.get("cover") else 14) * scale
    for text in spec["bullets"]:
        canvas.setFillColor(TEAL)
        canvas.circle(bullets_x + 0.05 * inch * scale,
                      current_top - 0.10 * inch * scale, 0.035 * inch * scale, fill=1, stroke=0)
        used = draw_paragraph(
            canvas, text,
            bullets_x + 0.18 * inch * scale,
            current_top,
            bullets_w - 0.2 * inch * scale,
            base_font,
            INK,
            leading=base_font * 1.3,
        )
        current_top -= used + 0.19 * inch * scale

    canvas.setStrokeColor(colors.HexColor("#C8D1DA"))
    canvas.setLineWidth(0.5 * scale)
    canvas.line(x + margin, y + 0.22 * inch * scale,
                x + width - margin, y + 0.22 * inch * scale)
    canvas.setFont("Helvetica", 7.5 * scale)
    canvas.setFillColor(MUTED)
    canvas.drawString(x + margin, y + 0.08 * inch * scale, "Arun S V | CS 5100 | Fall 2026")
    canvas.drawRightString(x + width - margin, y + 0.08 * inch * scale, f"{page_no:02d} / 12")
    canvas.restoreState()


def write_slide_pdfs(summary: dict[str, dict[str, Any]], figures: dict[str, Path]) -> tuple[Path, Path]:
    from reportlab.pdfgen import canvas as pdfcanvas

    specs = slide_specs(summary, figures)
    slide_w, slide_h = 13.333 * inch, 7.5 * inch
    slide_pdf = OUTPUT_DIR / "PbRL_12_Slide_Presentation.pdf"
    c = pdfcanvas.Canvas(str(slide_pdf), pagesize=(slide_w, slide_h), pageCompression=1)
    c.setTitle("PbRL Fall 2026 - 12-slide presentation")
    c.setAuthor("Arun S V")
    for i, spec in enumerate(specs, start=1):
        draw_slide(c, spec, 0, 0, slide_w, slide_h, i)
        c.showPage()
    c.save()

    poster_pdf = OUTPUT_DIR / "PbRL_4x3_Print_Poster.pdf"
    poster_w, poster_h = 36 * inch, 27 * inch
    tile_w, tile_h = poster_w / 3, poster_h / 4
    c = pdfcanvas.Canvas(str(poster_pdf), pagesize=(poster_w, poster_h), pageCompression=1)
    c.setTitle("PbRL Fall 2026 - 12-panel 3 by 4 print poster")
    c.setAuthor("Arun S V")
    for i, spec in enumerate(specs):
        row, col = divmod(i, 3)
        x = col * tile_w
        y = poster_h - (row + 1) * tile_h
        draw_slide(c, spec, x, y, tile_w, tile_h, i + 1)
        c.setStrokeColor(colors.HexColor("#AEB9C5"))
        c.setLineWidth(0.7)
        c.rect(x, y, tile_w, tile_h, fill=0, stroke=1)
    c.showPage()
    c.save()
    return slide_pdf, poster_pdf


def build() -> list[Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_and_validate_results()
    summary = pbrl_late_summary(data)
    figures = save_figures(data)
    report_pdf = write_ieee_report(data, summary, figures)
    slides_pdf, poster_pdf = write_slide_pdfs(summary, figures)
    return [report_pdf, slides_pdf, poster_pdf]


if __name__ == "__main__":
    for output in build():
        print(f"Created: {output}")
