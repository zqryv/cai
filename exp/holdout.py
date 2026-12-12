# -*- coding: utf-8 -*-
"""
A) 把在 2026138-142 上拟合出的最优参数，拿到其它期上验，看它是否真的有迁移价值。
B) 自由度演示：允许"每期一套 33 个自由权重"时，五期都能精确命中 6/6；
   但把第 k 期的权重用在第 k+1 期，命中 1/0/1/1 —— 那不是方法，是把答案倒着写。

用法：python holdout.py
"""
import csv
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ssq"))
import engine

_cands = [os.path.join(os.path.dirname(HERE), "ssq", "data", "ssq.csv"),
          os.path.join(os.path.dirname(os.path.dirname(HERE)), "ssq", "ssq_history.csv")]
DATA = next((x for x in _cands if os.path.exists(x)), _cands[0])
TARGETS = ["2026138", "2026139", "2026140", "2026141", "2026142"]

BEST = dict(lam=0.004, w1=0.0, w2=2.4, w3=1.8, topk=12, topk_t=8,
            recent=0.35, recent_n=50, gap=0.0, pen=0.35,
            max_repeat=1, zone_cap=3, odd_cap=3)


def load():
    rows = list(csv.DictReader(open(DATA, encoding="utf-8-sig")))
    out = [(r["issue"], {int(x) for x in r["red"].split(",")}, int(r["blue"])) for r in rows]
    out.sort(key=lambda d: d[0])
    return out


draws = load()
pos = {d[0]: i for i, d in enumerate(draws)}
slots = [pos[t] for t in TARGETS]


def run_backtest(p, start, wstart):
    idxs = [i for i, d in enumerate(draws)
            if d[0] >= start and i >= 1 and d[0] not in TARGETS]
    hits = []
    for i in idxs:
        hist = engine.window(draws[:i], wstart)
        seeds = draws[i - 1][1]
        r = engine.rank(hist, seeds, p)
        hits.append(len(set(engine.pick(r, p, seeds)) & draws[i][1]))
    n = len(hits)
    a = sum(hits) / n
    sd = (sum((x - a) ** 2 for x in hits) / (n - 1)) ** 0.5
    return n, a, (a - 6 * 6 / 33) / (sd / n ** 0.5)


print("=" * 64)
print("A) 拟合参数的外样本表现（剔除 2026138-142）")
p = dict(engine.DEFAULT)
p.update(BEST)
print("参数:", BEST)
for start, wstart, label in [("2024001", "2023001", "2024 起"),
                             ("2025001", "2023001", "2025 起"),
                             ("2025001", "2013001", "2025 起·全历史窗口")]:
    n, a, z = run_backtest(p, start, wstart)
    print("  %-18s n=%4d  平均命中 %.4f  基线 1.0909  %+.2f σ" % (label, n, a, z))

print("\n  对照：默认参数")
p0 = dict(engine.DEFAULT)
for start, label in [("2024001", "2024 起"), ("2025001", "2025 起")]:
    n, a, z = run_backtest(p0, start, "2023001")
    print("    %-12s n=%4d  平均命中 %.4f  %+.2f σ" % (label, n, a, z))

print()
print("=" * 64)
print("B) 自由度演示：每期一套 33 个自由权重")


def freq(i):
    hist = [d for d in draws[:i] if d[0] >= "2023001"]
    c = Counter()
    for d in hist:
        for m in d[1]:
            c[m] += 1
    n = len(hist)
    return {m: c[m] / n for m in range(1, 34)}


tot = 0
for t, i in zip(TARGETS, slots):
    f = freq(i)
    target = draws[i][1]
    w = {m: (1.0 / f[m] if m in target else 0.0) for m in range(1, 34)}
    order = sorted(range(1, 34), key=lambda m: -w[m] * f[m])
    hit = len(set(order[:6]) & target)
    tot += hit
    print("  %s  命中 %d/6" % (t, hit))
print("  合计 %d/30 —— 需要每期 33 个自由参数，共 165 个参数拟合 30 个约束" % tot)

print("\n  跨期使用（用第 k 期拟合的权重预测第 k+1 期）：")
for k in range(4):
    i = slots[k]
    f = freq(i)
    target = draws[i][1]
    w = {m: (1.0 / f[m] if m in target else 0.0) for m in range(1, 34)}
    j = slots[k + 1]
    fj = freq(j)
    order = sorted(range(1, 34), key=lambda m: -w[m] * fj[m])
    hit = len(set(order[:6]) & draws[j][1])
    print("    %s -> %s  出号 %s  实际 %s  命中 %d" % (
        TARGETS[k], TARGETS[k + 1], ["%02d" % x for x in sorted(order[:6])],
        ["%02d" % x for x in sorted(draws[j][1])], hit))
