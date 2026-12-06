#Generating graphs and charts based on performance metrics in the game.


import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})

SYSTEM_LABELS = {
    "ours": "Ours", "ours_llm": "Ours + LLM", "tfidf": "Ours (TF-IDF)", "no_rerank": "No re-rank",
    "known_only": "Known facts only", "rules": "Rule baseline",
    "llm_naive": "LLM (naive)", "llm_prompted": "LLM (prompted)",
}

def save(fig, outDir, name):
    for extension in ("png", "pdf"):
        fig.savefig(outDir / f"{name}.{extension}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png / .pdf")


def barPanel(ax, labels, values, title, color):
    bars = ax.barh(labels, values, color=color, height=0.6)
    for bar, value in zip(bars, values):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2, f"{value:.0f}%",
                va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 110)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", visible=False)


def metricsFigure(summaryPath, outDir, world):
    summary = json.loads(summaryPath.read_text(encoding="utf-8"))
    systems = [s for s in SYSTEM_LABELS if s in summary]
    labels = [SYSTEM_LABELS[s] for s in systems]
    correct = [summary[s]["correct"] or 0 for s in systems]
    halluc = [summary[s]["hallucination"] or 0 for s in systems]

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 0.45 * len(systems) + 1.2), sharey=True)
    barPanel(left, labels, correct, "Correct behaviour (%, higher is better)", BLUE)
    barPanel(right, labels, halluc, "Hallucination on unknown questions (%, lower is better)", BLUE)
    left.invert_yaxis()  # first system at the top (the y axis is shared, so invert it only once)
    fig.suptitle(f"Question-set results: {world}", x=0.02, y=1.04, ha="left", fontsize=11, color=INK)
    save(fig, outDir, f"fig_metrics_{world}")


def paraphraseFigure(rowsPath, outDir, world):
    rows = list(csv.DictReader(open(rowsPath, encoding="utf-8")))
    if not any("-p" in r["id"] for r in rows):
        print(f"  (no paraphrased questions in {rowsPath.name}; skipping paraphrase figure)")
        return
    systems = [s for s in SYSTEM_LABELS if any(r["system"] == s for r in rows)]

    def rate(system, paraphrased):
        subset = [r for r in rows if r["system"] == system and (("-p" in r["id"]) == paraphrased)]
        return 100 * sum(r["correct"] == "True" for r in subset) / len(subset) if subset else 0

    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = range(len(systems))
    width = 0.38
    for offset, paraphrased, color, name in ((-width / 2 - 0.01, False, BLUE, "Original wording"),
                                             (width / 2 + 0.01, True, ORANGE, "Paraphrased")):
        values = [rate(s, paraphrased) for s in systems]
        bars = ax.bar([i + offset for i in x], values, width=width, color=color, label=name)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.0f}", ha="center",
                    fontsize=8, color=INK)
    ax.set_xticks(list(x), [SYSTEM_LABELS[s] for s in systems], rotation=20, ha="right")
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Correct behaviour (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right", ncol=2)  # sits in the empty band above 100%
    ax.set_title(f"Robustness to rewording: {world}", loc="left", fontsize=11, color=INK)
    save(fig, outDir, f"fig_paraphrase_{world}")

def gossipFigure(gossipPath, outDir, world):
    rows = list(csv.DictReader(open(gossipPath, encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    styles = {"authored": (BLUE, "o", "Authored graph"), "flat": (ORANGE, "s", "Flat (average trust)"),
              "full_trust": (AQUA, "^", "Full trust")}
    for graph, (color, marker, label) in styles.items():
        points = [(int(r["round"]), float(r["informed"])) for r in rows if r["graph"] == graph]
        if not points:
            continue
        rounds, informed = zip(*points)
        ax.plot(rounds, informed, color=color, marker=marker, markersize=6, linewidth=2, label=label)
        ax.annotate(label, (rounds[-1], informed[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)  # direct label at the line end
    ax.set_xlabel("Gossip round")
    ax.set_ylabel("NPCs convinced of a private fact (%)")
    ax.set_xlim(0, ax.get_xlim()[1] + 2.5)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"How beliefs spread through the social graph: {world}", loc="left", fontsize=11, color=INK)
    save(fig, outDir, f"fig_gossip_{world}")


def scenarioFigure(scenarioPath, outDir):
    rows = list(csv.DictReader(open(scenarioPath, encoding="utf-8")))
    npcs = list(dict.fromkeys(r["npc"] for r in rows))
    if not npcs:
        return
    fig, axes = plt.subplots(1, len(npcs), figsize=(5 * len(npcs), 3.4), squeeze=False)
    for ax, npcId in zip(axes[0], npcs):
        npcRows = [r for r in rows if r["npc"] == npcId]
        facts = [k for k in npcRows[0] if k not in ("npc", "step") and npcRows[0][k] != ""]
        steps = [r["step"].replace("+ ", "+").replace("_", " ") for r in npcRows]
        for fact, color, marker in zip(facts, (BLUE, ORANGE), ("o", "s")):
            values = [float(r[fact]) for r in npcRows]
            ax.plot(range(len(values)), values, color=color, marker=marker, markersize=6, linewidth=2,
                    label=fact.replace("_", " "))
            ax.annotate(f"{values[-1]:.2f}", (len(values) - 1, values[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.axhline(0.75, color=MUTED, linewidth=1, linestyle="--")
        ax.text((len(steps) - 1) / 2, 0.77, "believes (0.75)", fontsize=8, color=MUTED, ha="center")
        ax.set_xticks(range(len(steps)), steps, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("P(true)")
        ax.set_title(f"{npcId.capitalize()}: evidence told by the player", loc="left", fontsize=10, color=INK)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    save(fig, outDir, "fig_scenarios")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make the report figures from results/.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()

    results, outDir = Path(args.results), Path(args.out)
    outDir.mkdir(parents=True, exist_ok=True)

    for summaryPath in sorted(results.glob("summary_*.json")):
        world = summaryPath.stem.replace("summary_", "")
        print(f"{world}:")
        metricsFigure(summaryPath, outDir, world)
        rowsPath = results / f"rows_{world}.csv"
        if rowsPath.exists():
            paraphraseFigure(rowsPath, outDir, world)
    for gossipPath in sorted(results.glob("gossip_*.csv")):
        gossipFigure(gossipPath, outDir, gossipPath.stem.replace("gossip_", ""))
    scenarioPath = results / "scenarios_hollowPine.csv"
    if scenarioPath.exists():
        scenarioFigure(scenarioPath, outDir)

