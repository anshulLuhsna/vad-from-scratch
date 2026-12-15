"""Day 14, step 12: one chart and one table from every saved result (steps 9-11).

Reads notes/neural/09_noise{,_libri}.json, 10_farfield{,_libri}.json and
11_recordings.json; runs no VAD. "ours" here is the small model (75 KB) through
Silero's own shipped rules, so the comparison is model against model.

Run:  uv run python scripts/neural/12_summary.py
Writes plots/neural/12_summary.png and notes/neural/12_summary.json.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = Path("notes/neural")
load = lambda f: json.loads((N / f).read_text())
noise_t, noise_l = load("09_noise.json"), load("09_noise_libri.json")
far_t, far_l = load("10_farfield.json"), load("10_farfield_libri.json")
rec = load("11_recordings.json")

VADS = {"classic": "classic (Day 13)", "webrtc": "WebRTC", "silero": "Silero (2.2 MB)",
        "neural_rules": "ours (75 KB)"}
STYLE = {"classic": ("#c8c8c8", "o"), "webrtc": ("#9a9a9a", "s"), "silero": ("#4a4a4a", "D"),
         "neural_rules": ("#e8710a", "o")}


def cond(results, **match):
    return next(r for r in results if all(r.get(k) == v for k, v in match.items()))["vads"]


rows = [  # (label, {vad: F1})
    ("clean, new voices", cond(noise_l["results"], background="clean")),
    ("clean, his voice", cond(noise_t["results"], background="clean")),
    ("real noise 10 dB, new voices", {v: noise_l["real_noise_average"]["10"][v] for v in VADS}),
    ("real noise 0 dB, new voices", {v: noise_l["real_noise_average"]["0"][v] for v in VADS}),
    ("real noise 0 dB, his voice", {v: noise_t["real_noise_average"]["0"][v] for v in VADS}),
    ("white noise 0 dB, new voices", cond(noise_l["results"], background="white", snr_db=0)),
    ("large room echo, new voices", cond(far_l["results"], room="large room", office_noise_db=None)),
    ("large room echo, his voice", cond(far_t["results"], room="large room", office_noise_db=None)),
    ("his room, 3 m away", rec["farfield"]),
    ("his room, whispered", rec["whisper"]),
]
alone = [("music alone", rec["room_music_alone"]), ("room noise alone", rec["room_noise_alone"])]

table = {label: {v: round(r[v]["f1"], 3) for v in VADS} for label, r in rows}
table |= {label: {v: r[v]["called_speech_pct"] for v in VADS} for label, r in alone}
(N / "12_summary.json").write_text(json.dumps(table, indent=1))

print(f"{'':32s}" + "".join(f"{VADS[v]:>18s}" for v in VADS))
for label, r in rows:
    print(f"{label:32s}" + "".join(f"{r[v]['f1']:18.3f}" for v in VADS))
for label, r in alone:
    print(f"{label + ' (% called speech)':32s}" + "".join(f"{r[v]['called_speech_pct']:17.1f}%" for v in VADS))

fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [3, 1.3]})
for i, (label, r) in enumerate(rows):
    y = len(rows) - 1 - i
    a.axhline(y, color="#eeeeee", lw=0.8, zorder=0)
    for v in VADS:
        c, mk = STYLE[v]
        a.scatter(min(r[v]["f1"], 1), y, color=c, marker=mk, s=70 if v == "neural_rules" else 45,
                  zorder=3 if v == "neural_rules" else 2, label=VADS[v] if i == 0 else None)
a.set_yticks(range(len(rows)), [label for label, _ in reversed(rows)])
a.set_xlim(0.38, 1.0)
a.set_xlabel("F1 (higher is better; classic below 0.38 is drawn at the edge)")
for (label, r), y in zip(rows, range(len(rows) - 1, -1, -1)):
    if r["classic"]["f1"] < 0.38:
        a.scatter(0.385, y, color=STYLE["classic"][0], marker="<", s=45)
fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
a.set_title("every test, F1")

for i, (label, r) in enumerate(alone):
    for j, v in enumerate(VADS):
        b.barh(i * 5 + j, r[v]["called_speech_pct"], color=STYLE[v][0], height=0.8)
        b.text(r[v]["called_speech_pct"] + 1.5, i * 5 + j, f"{VADS[v].split(' (')[0]} {r[v]['called_speech_pct']:.0f}%", va="center", fontsize=8)
b.set_yticks([1.5, 6.5], [label for label, _ in alone])
b.invert_yaxis()
b.set_xlim(0, 135)
b.set_xlabel("% of the time called speech (lower is better)")
b.set_title("no one talking")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("plots/neural/12_summary.png", dpi=110)
print("wrote plots/neural/12_summary.png")
