"""สร้างรูปประกอบรายงานฉบับสมบูรณ์ (บทที่ 2, 3 และ 4)

บทที่ 2 เป็นภาพแนวคิดจากข้อมูลสมมติ บทที่ 3-4 สร้างจากไฟล์หลักฐานที่มีอยู่แล้ว

ไม่ฝึกแบบจำลองใหม่ ไม่แตะชุด test อ่านเฉพาะไฟล์ผลลัพธ์ใน reports/ และ experiments/
ทุกรูปบันทึกลง docs/thesis/figures/ ด้วยชื่อที่ขึ้นต้นด้วยเลขบทและเลขรูป เช่น fig3_1_...

รันจากรากของ repo:  .\\.venv\\Scripts\\python.exe analysis\\thesis_figures.py
"""

from __future__ import annotations

import hashlib
import shutil
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from sklearn.metrics import precision_recall_curve

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "thesis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
P09 = REPO / "reports" / "progress_2026-09-19"
FC = REPO / "reports" / "fold_correct_2026-12-03"
SO = REPO / "reports" / "split_order_corrected_2026-12-03"
PB = REPO / "reports" / "paired_bootstrap_2026-12-03"
STD = REPO / "reports" / "standard_2026-11-29"
REM = REPO / "reports" / "remediation_2026-11-29"

plt.rcParams.update({
    "font.family": ["Tahoma", "DejaVu Sans"], "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

INK, MUTED, GRID = "#1a202c", "#64748b", "#e2e8f0"
C_TRAIN, C_VAL, C_TEST, C_EMB, C_FOL = "#2a78d6", "#eb6834", "#1baf7a", "#cbd5e1", "#94a3b8"
C_NOSMOTE, C_SMOTE, C_RAND = "#9aa5b1", "#0b5e8a", "#b04a2e"
MODELS = ["Decision Tree", "Random Forest", "HistGradientBoosting", "XGBoost"]
MID = {"Decision Tree": "decision_tree", "Random Forest": "random_forest",
       "HistGradientBoosting": "histogram_gradient_boosting", "XGBoost": "xgboost"}
SHORT = {"Decision Tree": "Decision\nTree", "Random Forest": "Random\nForest",
         "HistGradientBoosting": "HistGB", "XGBoost": "XGBoost"}
PREV_VAL = 159 / 6571
N_VAL, POS_VAL = 6571, 159
K_BUDGET = int(np.floor(N_VAL * 0.10))
SEED = 20260729
made = []


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    made.append(name)
    print(f"  {name}")


def box(ax, x, y, w, h, text, fc="#eef2f7", ec="#c8d0dc", fs=8.6, bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=fc, edgecolor=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color="#94a3b8", lw=1.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                 color=color, lw=lw, shrinkA=2, shrinkB=2))


print("สร้างรูปบทที่ 2 (ภาพแนวคิด ใช้ข้อมูลสมมติเพื่ออธิบาย ไม่ใช่ผลการทดลอง)")

# =====================================================================
# 2-1 แนวคิดของแบบจำลองตระกูลต้นไม้ 3 แบบ
# =====================================================================
def mini_tree(ax, cx, cy, s=1.0, fc="#dbeafe", ec="#2a78d6"):
    """วาดต้นไม้ 3 ชั้นขนาดเล็ก (1 ราก 2 กิ่ง 4 ใบ) โดยมีจุดศูนย์กลางที่ราก"""
    pts = [(cx, cy), (cx - 0.55 * s, cy - 0.55 * s), (cx + 0.55 * s, cy - 0.55 * s)]
    leaves = [(cx - 0.8 * s, cy - 1.1 * s), (cx - 0.3 * s, cy - 1.1 * s),
              (cx + 0.3 * s, cy - 1.1 * s), (cx + 0.8 * s, cy - 1.1 * s)]
    for (x, y), kids in [(pts[0], pts[1:]), (pts[1], leaves[:2]), (pts[2], leaves[2:])]:
        for kx, ky in kids:
            ax.plot([x, kx], [y, ky], color=ec, lw=1.0, zorder=1)
    for x, y in pts:
        ax.add_patch(plt.Circle((x, y), 0.11 * s, facecolor=fc, edgecolor=ec, lw=1.1, zorder=2))
    for x, y in leaves:
        ax.add_patch(Rectangle((x - 0.09 * s, y - 0.09 * s), 0.18 * s, 0.18 * s,
                               facecolor="white", edgecolor=ec, lw=1.0, zorder=2))

fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
for ax in axes:
    ax.set_xlim(0, 6); ax.set_ylim(0, 6); ax.axis("off")

ax = axes[0]
ax.set_title("ก) Decision Tree\nต้นไม้ 1 ต้น", fontsize=10)
mini_tree(ax, 3, 4.6, s=1.6)
box(ax, 0.6, 0.35, 4.8, 1.85, "แบ่งข้อมูลทีละคำถาม\nเช่น อายุงาน ≤ 12 เดือน?\nค่าความเสี่ยง = สัดส่วนคลาสบวกในใบ", fs=8.2)

ax = axes[1]
ax.set_title("ข) Random Forest\nหลายต้นแบบขนาน แล้วเฉลี่ย", fontsize=10)
for i, x in enumerate([1.1, 3.0, 4.9]):
    mini_tree(ax, x, 5.1, s=0.75, fc="#dcfce7", ec="#1baf7a")
    ax.text(x, 3.85, f"ต้นที่ {i + 1}" if i < 2 else "ต้นที่ B", ha="center", fontsize=7.8, color=MUTED)
    arrow(ax, x, 3.65, 3.0, 2.25, color="#1baf7a")
ax.text(2.05, 4.3, "…", fontsize=12, color=MUTED, ha="center")
box(ax, 0.6, 0.35, 4.8, 1.85, "แต่ละต้นฝึกจากตัวอย่างสุ่มแบบใส่คืน\nและสุ่มคุณลักษณะทุกจุดแบ่ง\nผลลัพธ์ = ค่าเฉลี่ยของทุกต้น", fc="#f0fdf4", ec="#bbf7d0", fs=8.2)

ax = axes[2]
ax.set_title("ค) Gradient Boosting (HistGB, XGBoost)\nหลายต้นแบบต่อกัน แล้วรวมผล", fontsize=10)
for i, x in enumerate([1.1, 3.0, 4.9]):
    mini_tree(ax, x, 5.1, s=0.75, fc="#ffedd5", ec="#eb6834")
    ax.text(x, 3.85, f"ต้นที่ {i + 1}" if i < 2 else "ต้นที่ M", ha="center", fontsize=7.8, color=MUTED)
arrow(ax, 1.7, 4.75, 2.4, 4.75, color="#eb6834"); arrow(ax, 3.6, 4.75, 4.3, 4.75, color="#eb6834")
ax.text(3.0, 3.25, "ต้นถัดไปเรียนจากส่วนที่ต้นก่อนหน้ายังทำนายผิด", ha="center", fontsize=7.8, color="#b45309")
box(ax, 0.6, 0.35, 4.8, 1.85, "ต้นไม้ตื้นจำนวนมาก แต่ละต้นแก้ส่วนที่เหลือ\nคูณด้วยอัตราการเรียนรู้ (learning rate)\nผลลัพธ์ = ผลรวมของทุกต้น", fc="#fff7ed", ec="#fed7aa", fs=8.2)
fig.suptitle("แนวคิดของแบบจำลองตระกูลต้นไม้ที่ใช้ในงานวิจัย", fontsize=11, fontweight="bold", y=1.02)
save(fig, "fig2_1_tree_ensembles.png")

# =====================================================================
# 2-2 Average Precision เป็นผลรวมแบบขั้นบันได (ข้อมูลสมมติ 20 แถว)
# =====================================================================
toy = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # เรียงจากคะแนนสูงไปต่ำ
tp = np.cumsum(toy); k = np.arange(1, len(toy) + 1)
prec, rec = tp / k, tp / toy.sum()
ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
prev = toy.mean()
fig, ax = plt.subplots(figsize=(8.6, 4.4))
r_prev = 0.0
for r, p, y in zip(rec, prec, toy):
    if y == 1:
        ax.add_patch(Rectangle((r_prev, 0), r - r_prev, p, facecolor="#dbeafe", edgecolor=C_TRAIN, lw=1.0))
        ax.text((r_prev + r) / 2, p + 0.03, f"P = {p:.2f}", ha="center", fontsize=8, color=C_TRAIN)
        r_prev = r
pos_i = toy == 1
ax.step(np.r_[0, rec[pos_i]], np.r_[prec[pos_i][0], prec[pos_i]], where="pre", color=INK, lw=1.4,
        label="Precision ณ จุดที่พบคลาสบวกแต่ละแถว")
ax.axhline(prev, color=C_RAND, ls="--", lw=1.4, label=f"ตัวทำนายแบบสุ่ม = prevalence = {prev:.2f}")
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.12)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.legend(frameon=False, fontsize=8.4, loc="upper right")
ax.text(0.02, 0.05, f"AP = ผลรวมพื้นที่สี่เหลี่ยม = {ap:.3f}\n(เท่ากับ {ap / prev:.1f} เท่าของ prevalence)",
        fontsize=8.8, color=INK, va="bottom")
ax.set_title("Average Precision คำนวณเป็นผลรวมแบบขั้นบันได (ตัวอย่างสมมติ 20 แถว คลาสบวก 4 แถว)", pad=8)
save(fig, "fig2_2_average_precision.png")
print(f"     toy AP = {ap:.4f}, prevalence = {prev:.2f}")

# =====================================================================
# 2-3 SMOTE สร้างแถวใหม่บนเส้นตรงระหว่างเพื่อนบ้าน (ข้อมูลสมมติ 2 มิติ)
# =====================================================================
rng = np.random.default_rng(SEED)
neg = rng.normal([0.55, 0.5], [0.22, 0.2], size=(70, 2))
pos = np.array([[0.18, 0.78], [0.28, 0.9], [0.36, 0.74], [0.12, 0.62], [0.42, 0.88]])
xi, xn, lam = pos[2], pos[1], 0.4
xnew = xi + lam * (xn - xi)
fig, ax = plt.subplots(figsize=(7.4, 4.8))
ax.scatter(neg[:, 0], neg[:, 1], s=16, color="#cbd5e1", label="คลาสลบ (ไม่ลาออก)")
ax.scatter(pos[:, 0], pos[:, 1], s=46, color=C_SMOTE, label="คลาสบวกเดิม (ลาออก)", zorder=3)
ax.plot([xi[0], xn[0]], [xi[1], xn[1]], color=C_VAL, lw=1.4, ls="--", zorder=2)
ax.scatter(*xnew, s=90, marker="*", color=C_VAL, label="แถวที่ SMOTE สร้าง", zorder=4)
ax.annotate("xᵢ", xi, xytext=(8, -12), textcoords="offset points", fontsize=9)
ax.annotate("x_nn (เพื่อนบ้านใกล้สุด)", xn, xytext=(-130, 8), textcoords="offset points", fontsize=8.4)
ax.annotate("x_new = xᵢ + λ(x_nn − xᵢ),  0 ≤ λ ≤ 1", xnew, xytext=(0.6, 1.0), textcoords="data",
            fontsize=8.4, color="#b45309", arrowprops=dict(arrowstyle="-", color="#b45309", lw=0.8))
ax.set_xlim(-0.05, 1.15); ax.set_ylim(-0.05, 1.08)
ax.set_xlabel("คุณลักษณะที่ 1"); ax.set_ylabel("คุณลักษณะที่ 2")
ax.legend(frameon=False, fontsize=8.2, loc="lower right")
ax.set_title("หลักการของ SMOTE (ตัวอย่างสมมติ 2 มิติ)", pad=8)
save(fig, "fig2_3_smote.png")

print("สร้างรูปบทที่ 3")

# =====================================================================
# 3-1 กรอบการดำเนินงานวิจัย
# =====================================================================
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.set_xlim(0, 110); ax.set_ylim(0, 46); ax.axis("off")
stages = [
    ("1\nชุดข้อมูล\nBenchmark", "OpenSynHR-Bench\nS01-mini\ngenerator 6 ขั้น\nmanifest ตรวจแล้ว", "#dbeafe", "#2a78d6"),
    ("2\nตรวจความพร้อม\nของข้อมูล", "Go/No-Go 4 เกณฑ์\nค่าสูญหาย\nการรั่วไหลเชิงเวลา", "#dbeafe", "#2a78d6"),
    ("3\nเตรียมข้อมูล\nและแบ่งตามเวลา", "official_split\nembargo 2 เดือน\nfit เฉพาะชุดฝึก", "#ffedd5", "#eb6834"),
    ("4\nสร้างและ\nปรับจูนแบบจำลอง", "4 แบบจำลอง\nTime-aware CV\nSMOTE / ปรับเทียบ", "#ffedd5", "#eb6834"),
    ("5\nประเมินบน\nValidation", "Average Precision\nTop-10% budget\npaired bootstrap", "#dcfce7", "#1b7a4a"),
    ("6\nประเมิน\nFinal Test", "เปิดครั้งเดียว\nหลังตรึงทุกอย่าง\n(ยังไม่ดำเนินการ)", "#f1f5f9", "#94a3b8"),
]
x = 1
for i, (head, body, fc, ec) in enumerate(stages):
    box(ax, x, 25, 16, 15, head, fc=fc, ec=ec, fs=9, bold=True)
    box(ax, x, 5, 16, 17, body, fc="white", ec=ec, fs=8)
    if i < len(stages) - 1:
        arrow(ax, x + 16.2, 32.5, x + 18.3, 32.5, color=ec)
    x += 18.3
ax.text(55, 44, "ภาพรวมกระบวนการวิจัย ตั้งแต่ชุดข้อมูลจนถึงการประเมินขั้นสุดท้าย",
        ha="center", fontsize=10, color=MUTED)
save(fig, "fig3_1_research_process.png")

# =====================================================================
# 3-2 เส้นทางข้อมูลจาก generator ถึง feature mart
# =====================================================================
fig, ax = plt.subplots(figsize=(11.5, 4.4))
ax.set_xlim(0, 115); ax.set_ylim(0, 44); ax.axis("off")
# ลำดับและ input ของแต่ละขั้นตรงกับ argument ของคำสั่งใน src/opensynhr/cli.py
steps = [
    ("ขั้น 1\ngenerate-\npopulation", "employee_master\n2,000 คน\nemployment_episode\n2,035 ช่วง", "config", "#dbeafe", "#2a78d6"),
    ("ขั้น 2\norganization-\nhistory", "organization_history\n4,130 แถว\nSCD Type 2", "episode", "#dbeafe", "#2a78d6"),
    ("ขั้น 3\ngenerate-\nattendance", "attendance_daily\n791,293 แถว", "episode\norganization", "#dbeafe", "#2a78d6"),
    ("ขั้น 4\ngenerate-\nseparations", "separation_events\n738 เหตุการณ์\n(สมัครใจ 447)", "episode\nattendance", "#ffedd5", "#eb6834"),
    ("ขั้น 5\nbuild-\nfeature-mart", "employee_month_\nfeatures 31,568 แถว\n+ official_splits", "episode · organization\nattendance · separation", "#dcfce7", "#1b7a4a"),
    ("ขั้น 6\ngeneration-\nmanifest", "SHA-256\nทุกไฟล์\nverified: true", "ไฟล์ทั้งหมด", "#f1f5f9", "#64748b"),
]
x = 1
for i, (head, out, inp, fc, ec) in enumerate(steps):
    box(ax, x, 24, 16.5, 12, head, fc=fc, ec=ec, fs=8.2, bold=True)
    box(ax, x, 5, 16.5, 15, out, fc="white", ec=ec, fs=7.6)
    ax.text(x + 8.25, 38.5, "รับ: " + inp, ha="center", va="bottom", fontsize=6.9, color=MUTED, linespacing=1.25)
    arrow(ax, x + 8.25, 23.8, x + 8.25, 20.2, color=ec, lw=1.2)
    if i < len(steps) - 1:
        arrow(ax, x + 16.7, 30, x + 19.1, 30, color="#94a3b8")
    x += 19.2
ax.text(57.5, 0.6, "แถวบน: คำสั่ง CLI   ·   แถวล่าง: ผลลัพธ์ (ไฟล์ .parquet)   ·   ข้อความเหนือกล่อง: ตารางที่ขั้นนั้นรับเข้า",
        ha="center", fontsize=7.6, color=MUTED)
save(fig, "fig3_2_data_lineage.png")

# =====================================================================
# 3-4 การแบ่งชุดข้อมูลตามเวลา
# =====================================================================
sp = pd.read_parquet(REPO / "data" / "S01-mini" / "official_splits.parquet")
color_of = {"train": C_TRAIN, "embargo": C_EMB, "validation": C_VAL, "test": C_TEST, "followup": C_FOL}
fig, ax = plt.subplots(figsize=(11.5, 3.6))
for i, r in sp.reset_index(drop=True).iterrows():
    ax.add_patch(Rectangle((i, 0), 0.94, 1, facecolor=color_of[r.split], edgecolor="white"))
segs = sp.assign(g=(sp.split != sp.split.shift()).cumsum()).groupby("g")
for _, g in segs:
    s, e = g.index.min(), g.index.max()
    lab = {"train": "ฝึก (train)", "embargo": "เว้น", "validation": "ตรวจสอบ (validation)",
           "test": "ทดสอบ (test)", "followup": "ติดตามผล"}[g.split.iloc[0]]
    n = len(g)
    ax.text((s + e + 0.94) / 2, -0.32, f"{lab}\n{n} เดือน", ha="center", va="center", fontsize=8.2,
            color=color_of[g.split.iloc[0]] if g.split.iloc[0] != "embargo" else MUTED, fontweight="bold")
ticks = list(range(0, len(sp), 3))
ax.set_xticks([t + 0.47 for t in ticks])
ax.tick_params(axis="x", pad=26)
ax.set_xticklabels([sp.iloc[t].reference_month for t in ticks], rotation=0, fontsize=7.6)
ax.set_xlim(-0.3, len(sp)); ax.set_ylim(-0.95, 2.15); ax.set_yticks([])
ax.spines["left"].set_visible(False)
for x0, ytxt, lab in [(17.47, 1.30, "รอยต่อ train / validation\n2022-06-30 + 90 วัน = 2022-09-28\n"
                                     "วันอ้างอิงถัดไป 2022-09-30  ห่าง 92 วัน"),
                      (25.47, 1.30, "รอยต่อ validation / test\n2023-02-28 + 90 วัน = 2023-05-29\n"
                                    "วันอ้างอิงถัดไป 2023-05-31  ห่าง 92 วัน")]:
    xa = x0 + 1.5
    xt = xa - 4.2 if x0 < 20 else xa + 4.2
    ax.annotate(lab, xy=(xa, 1.0), xytext=(xt, ytxt), ha="center", va="bottom", fontsize=7.3,
                color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set_title("การแบ่งชุดข้อมูลตามเวลาของ benchmark (39 เดือนอ้างอิง) พร้อมช่วงเว้น 2 เดือนระหว่างชุด", pad=8)
save(fig, "fig3_4_temporal_split.png")

# =====================================================================
# 3-3 นิยามตัวแปรผลลัพธ์ด้วยตัวอย่างพนักงาน 1 คน
# =====================================================================
fig, ax = plt.subplots(figsize=(11, 3.9))
ax.set_xlim(0, 150); ax.set_ylim(0, 40); ax.axis("off")
days = {"2021-02-28": 0, "2021-03-31": 31, "2021-04-30": 61, "2021-05-31": 92, "2021-06-24": 116}
xs = lambda d: 8 + d * 1.15
ax.plot([xs(-10), xs(130)], [20, 20], color="#94a3b8", lw=2)
for d, lab, y_, c in [("2021-02-28", "0", 0, INK), ("2021-03-31", "1", 0, "#1b7a4a"),
                      ("2021-04-30", "1", 0, "#1b7a4a"), ("2021-05-31", "ไม่มี (ตัดออก)", 0, C_RAND)]:
    x = xs(days[d])
    ax.plot([x, x], [17, 23], color=c, lw=2.2)
    ax.text(x, 27, d, ha="center", fontsize=8.2, color=INK)
    ax.text(x, 12.5, f"label = {lab}", ha="center", fontsize=8.6, color=c, fontweight="bold")
xn, xe = xs(86), xs(116)
ax.plot([xn, xn], [17, 25], color="#eb6834", lw=1.6, ls="--")
ax.text(xn, 30.5, "ยื่นใบลาออก\n2021-05-25", ha="center", fontsize=7.8, color="#eb6834")
ax.plot([xe, xe], [15, 25], color=C_RAND, lw=2.4)
ax.text(xe, 30.5, "พ้นสภาพจริง\n2021-06-24", ha="center", fontsize=7.8, color=C_RAND, fontweight="bold")
for d0, txt in [("2021-02-28", "เหลือ 116 วัน > 90"), ("2021-03-31", "เหลือ 85 วัน"),
                ("2021-04-30", "เหลือ 55 วัน"), ("2021-05-31", "ยื่นใบลาออกแล้ว\nไม่ใช่การพยากรณ์เชิงรุก")]:
    ax.text(xs(days[d0]), 4.5, txt, ha="center", fontsize=7.4, color=MUTED, linespacing=1.3)
ax.text(75, 37.5, "ตัวอย่าง employment episode E000000215 จากชุดข้อมูลสังเคราะห์ S01-mini: แถวรายเดือน 4 แถวได้ label ต่างกันตามระยะถึงวันพ้นสภาพ",
        ha="center", fontsize=9, color=MUTED)
save(fig, "fig3_3_label_definition.png")

# =====================================================================
# 3-5 แผน fold ของ Time-aware CV
# =====================================================================
man = pd.read_csv(FC / "01_fold_manifest.csv")
fig, ax = plt.subplots(figsize=(11, 3.7))
for i, r in man.iterrows():
    y = 2 - i
    f0, f1 = map(int, r.fit_months.split("-"))
    e0, e1 = map(int, r.embargo_months.split("-"))
    o0, o1 = map(int, r.oof_months.split("-"))
    ax.barh(y, f1 - f0 + 1, left=f0 - 1, color=C_TRAIN, height=0.55)
    ax.barh(y, e1 - e0 + 1, left=e0 - 1, color=C_EMB, height=0.55)
    ax.barh(y, o1 - o0 + 1, left=o0 - 1, color=C_VAL, height=0.55)
    ax.text((f0 + f1) / 2 - 0.5, y, f"fit เดือน {f0}-{f1}\n{r.fit_rows:,} แถว · บวก {r.fit_pos}",
            ha="center", va="center", fontsize=7.6, color="white")
    ax.text((e0 + e1) / 2 - 0.5, y, f"เว้น\n{r.gap_days_fit_end_to_oof_start} วัน", ha="center",
            va="center", fontsize=7.4, color=INK)
    ax.text((o0 + o1) / 2 - 0.5, y, f"OOF {o0}-{o1}\n{r.oof_rows:,} · บวก {r.oof_pos}",
            ha="center", va="center", fontsize=7.4, color="white")
ax.set_yticks([2, 1, 0]); ax.set_yticklabels([f"fold {i}" for i in (1, 2, 3)])
ax.set_xticks(range(0, 19, 3)); ax.set_xticklabels([str(t) for t in range(0, 19, 3)])
ax.set_xlim(0, 18); ax.set_xlabel("เดือนลำดับที่ในชุดฝึก (1 = 2021-01, 18 = 2022-06)")
ax.set_title("Time-aware Cross-Validation แบบ expanding window ภายในชุดฝึก "
             "(คะแนน OOF ครอบคลุม 6,322 จาก 8,855 แถว)", pad=8)
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
save(fig, "fig3_5_cv_folds.png")

# =====================================================================
# 3-6 ขั้นตอนภายในแต่ละ fold
# =====================================================================
fig, ax = plt.subplots(figsize=(11, 5.4))
ax.set_xlim(0, 110); ax.set_ylim(0, 54); ax.axis("off")
box(ax, 2, 38, 18, 10, "แถวช่วงฝึก\nของ fold\n(fit rows)", fc="#dbeafe", ec="#2a78d6", fs=8.4, bold=True)
fitsteps = ["fit เติมค่าสูญหาย\n(มัธยฐาน)", "fit ปรับสเกล\n(mean / std)", "SMOTE 1 : 1\n(เฉพาะแขน SMOTE)",
            "fit แบบจำลอง"]
x = 24
for s in fitsteps:
    box(ax, x, 38, 17, 10, s, fc="white", ec="#2a78d6", fs=8)
    arrow(ax, x - 3.6, 43, x - 0.2, 43, color="#2a78d6")
    x += 20.5
box(ax, 2, 20, 18, 10, "แถว OOF\nของ fold\n(ห้าม fit)", fc="#ffedd5", ec="#eb6834", fs=8.4, bold=True)
box(ax, 24, 20, 37.5, 10, "transform ด้วยค่าสถิติที่เรียนจาก fit rows\n(ไม่ fit ใหม่ ไม่ resample)",
    fc="white", ec="#eb6834", fs=8)
box(ax, 65.5, 20, 17, 10, "ทำนาย\nคะแนน OOF", fc="white", ec="#eb6834", fs=8)
arrow(ax, 20.2, 25, 23.8, 25, color="#eb6834")
arrow(ax, 61.7, 25, 65.3, 25, color="#eb6834")
arrow(ax, 94, 37.8, 76, 30.2, color="#2a78d6")
box(ax, 86, 20, 21, 10, "รวมคะแนน OOF\nทุก fold", fc="#dcfce7", ec="#1b7a4a", fs=8.2)
arrow(ax, 82.7, 25, 85.8, 25, color="#1b7a4a")
box(ax, 64, 3, 43, 11, "fit ตัวปรับเทียบ (Platt / Isotonic)\nจากคะแนน OOF ของแถวต้นฉบับเท่านั้น\nไม่ใช้แถวที่ SMOTE สร้าง",
    fc="#dcfce7", ec="#1b7a4a", fs=8)
arrow(ax, 96.5, 19.8, 90, 14.2, color="#1b7a4a")
box(ax, 2, 3, 56, 11, "แบบจำลองสุดท้าย: fit ทุกขั้นใหม่บนชุดฝึกเต็ม (final refit)\nแล้วทำนาย validation และแปลงด้วยตัวปรับเทียบ",
    fc="#f1f5f9", ec="#64748b", fs=8)
ax.text(55, 52, "ลำดับขั้นตอนภายในแต่ละ fold: ทุกการ fit ใช้เฉพาะแถวในช่วงฝึกของ fold นั้น",
        ha="center", fontsize=10, color=MUTED)
save(fig, "fig3_6_fold_pipeline.png")

# 3-7 ผังเปรียบเทียบลำดับ SMOTE สองแบบ (ใช้รูปที่สร้างไว้แล้วในการทดลอง)
shutil.copy(SO / "chart_flow_revised.png", OUT / "fig3_7_smote_ordering.png")
made.append("fig3_7_smote_ordering.png")
print("  fig3_7_smote_ordering.png  (คัดลอกจาก reports/split_order_corrected_2026-12-03)")

print("\nสร้างรูปบทที่ 4")

# =====================================================================
# 4-1 อัตราคลาสบวกรายเดือน
# =====================================================================
mp = pd.read_csv(P09 / "table_monthly_prevalence.csv")
mp = mp[mp.split.isin(["train", "validation", "test"])]
fig, ax = plt.subplots(figsize=(11, 3.8))
cols = mp.split.map({"train": C_TRAIN, "validation": C_VAL, "test": C_TEST})
ax.bar(range(len(mp)), mp.positive_rate_pct, color=cols, width=0.8)
ax.set_xticks(range(0, len(mp), 3))
ax.set_xticklabels(mp.reference_month.iloc[::3], fontsize=7.6)
ax.set_ylabel("อัตราคลาสบวก (%)")
for sp_, c in (("train", C_TRAIN), ("validation", C_VAL), ("test", C_TEST)):
    m = mp[mp.split == sp_]
    tot = m.positives.sum() / m.rows.sum() * 100
    ax.bar(0, 0, color=c, label=f"{sp_}  เฉลี่ย {tot:.2f}%")
ax.legend(frameon=False, fontsize=8.4, loc="upper left")
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.set_title("อัตราคลาสบวกรายเดือนของชุด S01-mini เพิ่มขึ้นตามเวลา (1.89% → 2.42% → 3.84%)", pad=8)
save(fig, "fig4_1_monthly_prevalence.png")

# =====================================================================
# 4-2 ค่าสูญหายของฟีเจอร์
# =====================================================================
mr = pd.read_csv(P09 / "table_missing_rate_pct.csv").set_index("feature")
fig, ax = plt.subplots(figsize=(9.5, 4.4))
yy = np.arange(len(mr))
for j, (c, col) in enumerate((("train", C_TRAIN), ("validation", C_VAL), ("test", C_TEST))):
    ax.barh(yy + (j - 1) * 0.26, mr[c], height=0.25, color=col, label=c)
ax.set_yticks(yy); ax.set_yticklabels(mr.index, fontsize=8.4); ax.invert_yaxis()
ax.set_xlabel("ค่าสูญหาย (%)")
for j, c in enumerate(("train", "validation", "test")):
    v = mr.loc["months_since_promotion", c]
    ax.text(v + 1, yy[list(mr.index).index("months_since_promotion")] + (j - 1) * 0.26,
            f"{v:.1f}%", va="center", fontsize=7.6)
ax.legend(frameon=False, fontsize=8.4, loc="lower right")
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.set_title("ค่าสูญหายของฟีเจอร์ 11 ตัว: มีเพียง months_since_promotion ที่สูญหาย (เชิงโครงสร้าง)", pad=8)
save(fig, "fig4_2_missing_rate.png")

# =====================================================================
# 4-3 Univariate AUC ในชุดฝึก
# =====================================================================
fv = pd.read_csv(P09 / "table_train_feature_vs_label.csv").sort_values("auc_strength")
fig, ax = plt.subplots(figsize=(9.5, 4.4))
ax.barh(fv.feature, fv.auc_strength - 0.5, left=0.5,
        color=[C_SMOTE if v >= 0.55 else C_NOSMOTE for v in fv.auc_strength])
ax.axvline(0.5, color=C_RAND, ls="--", lw=1.2)
ax.text(0.501, -0.85, "0.5 = เดาสุ่ม", fontsize=7.8, color=C_RAND)
for i, v in enumerate(fv.auc_strength):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=7.6)
ax.set_xlim(0.49, 0.62); ax.set_xlabel("ความแรงของ AUC รายฟีเจอร์ (max(AUC, 1 − AUC))")
ax.tick_params(axis="y", labelsize=8.4)
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.set_title("ความสามารถจำแนกของฟีเจอร์เดี่ยวในชุดฝึก: สูงสุดเพียง 0.590 ไม่พบสัญญาณการรั่วไหล", pad=8)
save(fig, "fig4_3_univariate_auc.png")

# =====================================================================
# 4-4 การทดสอบฟีเจอร์เพิ่ม (ชุด standard)
# =====================================================================
fs = pd.read_csv(STD / "S_fs2_feature_sets.csv")
fs = fs.rename(columns={fs.columns[0]: "set"})
fig, ax = plt.subplots(figsize=(9.5, 4.3))
base = fs[fs["set"].str.startswith("S-All")]["mean CV PR-AUC"].iloc[0]
colors = []
for s in fs["set"]:
    colors.append(C_RAND if "บุคคล" in s or "ทั้งหมด" in s else (C_NOSMOTE if s.startswith(("S-", "+")) else C_SMOTE))
ax.barh(fs["set"], fs["mean CV PR-AUC"], xerr=fs["std"], color=colors, capsize=3,
        error_kw=dict(ecolor=MUTED, lw=1))
ax.axvline(base, color=INK, ls=":", lw=1)
ax.text(base, -0.75, f" ฐาน 11 ฟีเจอร์ = {base:.4f}", fontsize=7.6, va="bottom")
ax.invert_yaxis(); ax.set_xlabel("Average Precision เฉลี่ยข้าม fold (CV ในชุดฝึก ชุด S01-standard)")
ax.tick_params(axis="y", labelsize=8.4)
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.set_title("ผลการเพิ่มกลุ่มฟีเจอร์: กลุ่มสีแดงดีขึ้นจาก artifact ของ is_fixed_term จึงไม่นำมาใช้", pad=8)
save(fig, "fig4_4_feature_study.png")

# =====================================================================
# 4-5 Average Precision: 4 แบบจำลอง × no-SMOTE / SMOTE
# =====================================================================
mt = pd.read_csv(FC / "03_metrics_validation.csv")
fig, ax = plt.subplots(figsize=(9.5, 4.2))
xx = np.arange(len(MODELS))
for j, (exp, col, lab) in enumerate((("no_smote", C_NOSMOTE, "ไม่ปรับสมดุล"), ("smote", C_SMOTE, "SMOTE 1 : 1"))):
    v = [mt[(mt.model == m) & (mt.experiment == exp)].average_precision_platt.iloc[0] for m in MODELS]
    b = ax.bar(xx + (j - 0.5) * 0.36, v, 0.34, color=col, label=lab, zorder=3)
    ax.bar_label(b, fmt="%.4f", fontsize=7.8, padding=2)
ax.axhline(PREV_VAL, color=C_RAND, ls="--", lw=1.3, zorder=4)
ax.text(len(MODELS) - 0.45, PREV_VAL + 0.0006, f"เส้นอ้างอิง no-skill = {PREV_VAL:.4f}",
        ha="right", fontsize=7.8, color=C_RAND)
ax.set_xticks(xx); ax.set_xticklabels([SHORT[m] for m in MODELS])
ax.set_ylabel("Average Precision (ชุด validation)"); ax.set_ylim(0, 0.042)
ax.legend(frameon=False, fontsize=8.4, loc="upper left")
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.set_title("Average Precision บนชุด validation ภายใต้ policy เดียวกัน (ปรับเทียบด้วย Platt)", pad=8)
save(fig, "fig4_5_ap_by_model.png")

# =====================================================================
# 4-6 Paired bootstrap: ผลต่าง SMOTE − no-SMOTE พร้อมช่วงความเชื่อมั่น
# =====================================================================
pb = pd.read_csv(PB / "01_paired_bootstrap_ap.csv")
pb = pb[pb.iloc[:, 0] == "platt"].set_index("แบบจำลอง").loc[MODELS]
fig, ax = plt.subplots(figsize=(9.5, 3.6))
yy = np.arange(len(MODELS))[::-1]
ax.errorbar(pb["ผลต่าง"], yy,
            xerr=[pb["ผลต่าง"] - pb["ผลต่าง CI ล่าง"], pb["ผลต่าง CI บน"] - pb["ผลต่าง"]],
            fmt="o", color=C_SMOTE, ecolor=C_SMOTE, capsize=5, lw=1.6, ms=7)
ax.axvline(0, color=C_RAND, ls="--", lw=1.3)
for y, (_, r) in zip(yy, pb.iterrows()):
    ax.text(r["ผลต่าง CI บน"] + 0.0006, y,
            f"{r['ผลต่าง']:+.4f}  [{r['ผลต่าง CI ล่าง']:+.4f}, {r['ผลต่าง CI บน']:+.4f}]"
            f"   SMOTE สูงกว่าใน {r['สัดส่วนรอบที่ SMOTE สูงกว่า (%)']:.1f}% ของรอบ",
            va="center", fontsize=7.6)
ax.set_yticks(yy); ax.set_yticklabels(MODELS)
ax.set_xlim(-0.013, 0.034); ax.set_xlabel("ผลต่าง Average Precision (SMOTE ลบ ไม่ปรับสมดุล)")
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.set_title("ช่วงความเชื่อมั่น 95% ของผลต่าง (paired cluster bootstrap 2,000 รอบ) คร่อมศูนย์ทั้ง 4 แบบจำลอง",
             pad=8)
save(fig, "fig4_6_paired_bootstrap.png")

# =====================================================================
# 4-7 Reliability diagram ก่อนและหลังปรับเทียบ
# =====================================================================
rb = pd.read_csv(FC / "13_calibration_reliability_bins.csv")
ece = pd.read_csv(FC / "10_calibration_isotonic_vs_platt.csv")
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True)
for ax, (cal, lab, col) in zip(axes, (("raw", "ก่อนปรับเทียบ", C_RAND), ("iso", "Isotonic", "#6d28d9"),
                                      ("platt", "Platt", C_SMOTE))):
    s = rb[(rb.model == "Random Forest") & (rb.experiment == "smote") & (rb.calibration == cal)]
    ax.plot([0, 0.7], [0, 0.7], color=MUTED, ls=":", lw=1)
    ax.plot(s.mean_predicted, s.observed_rate, "o-", color=col, ms=5, lw=1.4)
    for _, r in s.iterrows():
        ax.text(r.mean_predicted, r.observed_rate + 0.012, f"{int(r.rows):,}", fontsize=6.6,
                ha="center", color=MUTED)
    e = ece[(ece.model == "Random Forest") & (ece.experiment == "smote")][f"ece_{cal}"].iloc[0]
    ax.set_title(f"{lab}\nECE = {e:.4f}", fontsize=9.5)
    ax.set_xlabel("ค่าความน่าจะเป็นเฉลี่ยที่ทำนาย")
    ax.set_xlim(-0.02, 0.72); ax.set_ylim(-0.01, 0.2)
    ax.grid(color=GRID); ax.set_axisbelow(True)
axes[0].set_ylabel("อัตราคลาสบวกที่พบจริง")
fig.suptitle("Reliability diagram ของ Random Forest + SMOTE (ตัวเลขบนจุดคือจำนวนแถวในช่วง)",
             fontsize=10.5, fontweight="bold", y=1.03)
save(fig, "fig4_7_reliability.png")

# =====================================================================
# 4-8 ผลของวิธีปรับเทียบต่อการจัดอันดับ
# =====================================================================
c = ece[ece.experiment == "smote"].set_index("model").loc[MODELS]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
ax = axes[0]
for j, (k, col, lab) in enumerate((("distinct_scores_raw", C_RAND, "ก่อนปรับเทียบ"),
                                   ("distinct_scores_iso", "#6d28d9", "Isotonic"),
                                   ("distinct_scores_platt", C_SMOTE, "Platt"))):
    b = ax.bar(np.arange(4) + (j - 1) * 0.27, c[k], 0.26, color=col, label=lab)
    ax.bar_label(b, fmt="%d", fontsize=6.8, padding=1)
ax.set_yscale("log"); ax.set_ylabel("จำนวนระดับคะแนนที่ไม่ซ้ำ (สเกล log)")
ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=8.4)
ax.legend(frameon=False, fontsize=8); ax.set_title("Isotonic บีบคะแนนเหลือ 3–9 ระดับ", fontsize=9.8)
ax = axes[1]
for j, (k, col, lab) in enumerate((("average_precision_raw", C_RAND, "ก่อนปรับเทียบ"),
                                   ("average_precision_iso", "#6d28d9", "Isotonic"),
                                   ("average_precision_platt", C_SMOTE, "Platt"))):
    ax.bar(np.arange(4) + (j - 1) * 0.27, c[k], 0.26, color=col, label=lab)
ax.axhline(PREV_VAL, color=C_RAND, ls="--", lw=1.1)
ax.set_ylim(0.02, 0.038); ax.set_ylabel("Average Precision")
ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=8.4)
ax.set_title("Platt คงค่า AP เท่าก่อนปรับเทียบทุกหลัก", fontsize=9.8)
for a in axes:
    a.grid(axis="y", color=GRID); a.set_axisbelow(True)
fig.suptitle("ผลของวิธีปรับเทียบค่าความน่าจะเป็นต่อการจัดอันดับ (แขน SMOTE)",
             fontsize=10.5, fontweight="bold", y=1.03)
save(fig, "fig4_8_calibration_methods.png")

# =====================================================================
# 4-9 Precision–Recall curve
# =====================================================================
pr = pd.read_parquet(FC / "05_predictions_validation.parquet")
fig, ax = plt.subplots(figsize=(7.8, 5))
pal = {"Decision Tree": "#9aa5b1", "Random Forest": "#0b5e8a", "HistGradientBoosting": "#1baf7a",
       "XGBoost": "#eb6834"}
for m in MODELS:
    g = pr[(pr.model_id == MID[m]) & (pr.experiment == "smote")]
    p_, r_, _ = precision_recall_curve(g.target, g.probability_platt)
    apv = mt[(mt.model == m) & (mt.experiment == "smote")].average_precision_platt.iloc[0]
    ax.step(r_, p_, where="post", color=pal[m], lw=1.6, label=f"{m}  AP = {apv:.4f}")
ax.axhline(PREV_VAL, color=C_RAND, ls="--", lw=1.2, label=f"no-skill = {PREV_VAL:.4f}")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 0.08); ax.set_xlim(0, 1)
ax.legend(frameon=False, fontsize=8.2); ax.grid(color=GRID); ax.set_axisbelow(True)
ax.set_title("เส้นโค้ง Precision–Recall บนชุด validation (แขน SMOTE ปรับเทียบด้วย Platt)", pad=8)
save(fig, "fig4_9_pr_curves.png")


# =====================================================================
# 4-10 งบตรวจ 10% (657 แถว) เทียบการสุ่มและเป้าหมาย
# =====================================================================
def tie(r):
    return int(hashlib.sha256(f"{SEED}:{r}".encode()).hexdigest()[:16], 16)


rows = []
for m in MODELS:
    for exp in ("no_smote", "smote"):
        g = pr[(pr.model_id == MID[m]) & (pr.experiment == exp)].copy()
        g["tb"] = g.source_row_id.map(tie)
        h = int(g.sort_values(["probability_platt", "tb"], ascending=[False, True]).head(K_BUDGET).target.sum())
        rows.append({"model": m, "experiment": exp, "H": h})
tk = pd.DataFrame(rows)
tk.to_csv(OUT / "data_fig4_10_top_budget.csv", index=False, encoding="utf-8-sig")
exp_rand = K_BUDGET * POS_VAL / N_VAL
fig, ax = plt.subplots(figsize=(9.5, 4.3))
for j, (exp, col, lab) in enumerate((("no_smote", C_NOSMOTE, "ไม่ปรับสมดุล"), ("smote", C_SMOTE, "SMOTE 1 : 1"))):
    v = [tk[(tk.model == m) & (tk.experiment == exp)].H.iloc[0] for m in MODELS]
    b = ax.bar(np.arange(4) + (j - 0.5) * 0.36, v, 0.34, color=col, label=lab, zorder=3)
    ax.bar_label(b, fontsize=8, padding=2)
for y, lab, col, ls in ((exp_rand, f"คาดจากการสุ่ม {exp_rand:.2f}", C_RAND, "--"),
                        (32, "เป้าระหว่างทาง 32", "#b7791f", ":"), (40, "เป้าท้าทาย 40", "#1b7a4a", ":")):
    ax.axhline(y, color=col, ls=ls, lw=1.3, zorder=4)
    ax.text(3.62, y + 0.5, lab, ha="right", fontsize=7.8, color=col)
ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[m] for m in MODELS])
ax.set_ylabel(f"แถวคลาสบวกที่พบใน {K_BUDGET} อันดับแรก"); ax.set_ylim(0, 50)
ax.legend(frameon=False, fontsize=8.4, loc="upper left", ncol=2)
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.set_title(f"จำนวนคลาสบวกที่ตรวจพบเมื่อมีงบตรวจ 10% ({K_BUDGET} จาก {N_VAL:,} แถว คลาสบวกทั้งหมด {POS_VAL})",
             pad=8)
save(fig, "fig4_10_top_budget.png")

# =====================================================================
# 4-11 Confusion matrix 4 แบบจำลอง
# =====================================================================
cm = pd.read_csv(FC / "07_confusion_matrix_validation.csv")
cm = cm[(cm.iloc[:, 1] == "smote") & (cm.iloc[:, 2] == "Platt")]
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
for ax, m in zip(axes, MODELS):
    r = cm[cm.iloc[:, 0] == m].iloc[0]
    mat = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    ax.imshow(np.log1p(mat), cmap="Blues")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"{int(v):,}", ha="center", va="center", fontsize=10,
                color="white" if np.log1p(v) > np.log1p(mat).max() * 0.6 else INK, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["ทำนาย 0", "ทำนาย 1"], fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["จริง 0", "จริง 1"], fontsize=8)
    ax.set_title(f"{m}\nthreshold {r.threshold:.2f}", fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
fig.suptitle("Confusion matrix บนชุด validation (แขน SMOTE, Platt, threshold จาก max F1)",
             fontsize=10.5, fontweight="bold", y=1.04)
save(fig, "fig4_11_confusion.png")

# =====================================================================
# 4-12 เปรียบเทียบ S01-mini กับ S01-standard
# =====================================================================
sb = pd.read_csv(STD / "S_baseline_metrics.csv").set_index("model")
# ทั้งสองชุดใช้ pipeline เดียวกัน (candidate จาก R1 + ปรับเทียบ) — mini จาก remediation ชุด A
am = pd.read_csv(REM / "A_metrics_full.csv").set_index("model")
mini = {"pr_auc": am.loc["xgboost", "pr_auc"], "prev": PREV_VAL, "roc": am.loc["xgboost", "roc_auc"]}
std = {"pr_auc": sb.loc["xgboost", "pr_auc"],
       "prev": sb.loc["xgboost", "pr_auc"] / sb.loc["xgboost", "pr_auc_over_prevalence"],
       "roc": sb.loc["xgboost", "roc_auc"]}
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
for ax, (k, lab, fmt) in zip(axes, (("pr_auc", "Average Precision", "%.4f"),
                                    ("ratio", "Average Precision / prevalence", "%.2f"),
                                    ("roc", "ROC-AUC", "%.3f"))):
    if k == "ratio":
        v = [mini["pr_auc"] / mini["prev"], std["pr_auc"] / std["prev"]]
    else:
        v = [mini[k], std[k]]
    b = ax.bar(["S01-mini\n2,000 คน", "S01-standard\n20,000 คน"], v, color=[C_TRAIN, C_SMOTE], width=0.55)
    ax.bar_label(b, fmt=fmt, fontsize=8.4, padding=2)
    ax.set_title(lab, fontsize=9.6); ax.set_ylim(0, max(v) * 1.25)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
fig.suptitle("ผลของการเพิ่มขนาดชุดข้อมูล (XGBoost บนชุด validation): AP ลดตาม prevalence แต่อัตราส่วนดีขึ้น",
             fontsize=10.5, fontweight="bold", y=1.04)
save(fig, "fig4_12_mini_vs_standard.png")

# =====================================================================
# 4-13 การจำลองความแรงของสัญญาณใน generator
# =====================================================================
bs = pd.read_csv(REM / "B_generator_simulation.csv")
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(bs.beta, bs.pr_auc, "o-", color=C_SMOTE, lw=1.8, label="Average Precision")
ax.plot(bs.beta, bs.roc_auc, "s-", color=C_VAL, lw=1.8, label="ROC-AUC")
for _, r in bs.iterrows():
    ax.text(r.beta, r.pr_auc + 0.03, f"{r.pr_auc:.3f}", ha="center", fontsize=7.6, color=C_SMOTE)
ax.axhline(0.5, color=MUTED, ls=":", lw=1)
ax.text(bs.beta.max(), 0.515, "0.5", ha="right", fontsize=7.6, color=MUTED)
ax.set_xlabel("ความแรงของสัญญาณ β ที่จำลอง (0 = generator ปัจจุบัน)")
ax.set_ylabel("ค่าตัวชี้วัดบน validation"); ax.set_ylim(0, 1.0)
ax.legend(frameon=False, fontsize=8.4, loc="upper left")
ax.grid(color=GRID); ax.set_axisbelow(True)
ax.set_title("ถ้าโอกาสพ้นสภาพขึ้นกับพฤติกรรม ตัวชี้วัดจะไปถึงระดับใด (จำลอง ไม่แก้ซอร์สโค้ด benchmark)", pad=8)
save(fig, "fig4_13_signal_simulation.png")

# 4-14 ค่า Average Precision ของสองลำดับขั้นตอน (ใช้รูปจากการทดลอง)
shutil.copy(SO / "chart_ap_revised.png", OUT / "fig4_14_split_order_ap.png")
made.append("fig4_14_split_order_ap.png")
print("  fig4_14_split_order_ap.png  (คัดลอกจาก reports/split_order_corrected_2026-12-03)")

print(f"\nสร้างรูปทั้งหมด {len(made)} รูป -> docs/thesis/figures/")
