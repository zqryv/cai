# -*- coding: utf-8 -*-
"""
cai · 双色球条件频次引擎

实现的是一套"条件共现频次"选号法：以上一期红球为种子，
统计历史中每个种子（以及种子两两、三三组合）出现后，
其它号码跟随出现的加权频次，合成打分后取前六。

重要：本引擎能算出号码，但双色球为独立随机事件，
任何基于历史数据的打分都不具备预测效力。回测显示其
平均命中约 1.1-1.2 个红球，与随机基线 1.09 无显著差异。
请把它当作统计分析工具，不要当作中奖工具。
"""
from __future__ import annotations

import csv
import itertools
import math
import os
from collections import Counter

DEFAULT = dict(
    lam=0.004,       # 近期衰减，半衰期约 173 期
    w1=1.0,          # 单号条件权重
    w2=1.6,          # 二连条件权重
    w3=1.8,          # 三连条件权重
    topk=6,          # 每个条件取前 k 个候选
    topk_t=4,
    recent=0.35,     # 近 50 期热号加成
    recent_n=50,
    gap=0.0,         # 遗漏值加成
    pen=0.65,        # 上期重号惩罚
    zone_cap=6,      # 单区最多取几个（6 = 不限）
    odd_cap=0,       # 奇数最多几个（0 = 不限）
    max_repeat=2,    # 最多允许几个号与上期重复（6 = 不限）
)


def load(path: str | None = None) -> list[tuple[str, set[int], int]]:
    """读 CSV（issue,red,blue），返回按期号升序的 [(期号, 红球集合, 蓝球)]。"""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ssq.csv")
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out.append((r["issue"], {int(x) for x in r["red"].split(",")}, int(r["blue"])))
    out.sort(key=lambda d: d[0])
    return out


def window(draws, start: str | None = None):
    if start is None:
        return list(draws)
    return [d for d in draws if d[0] >= start]


def build(hist, seeds, lam: float):
    """一次遍历，产出单号/二连/三连 的条件跟随计数（带时间衰减）。"""
    n = len(hist)
    idx = {id(d): i for i, d in enumerate(hist)}
    sc = sorted(seeds)
    single = {c: Counter() for c in sc}
    pair = {c: Counter() for c in itertools.combinations(sc, 2)}
    triple = {c: Counter() for c in itertools.combinations(sc, 3)}
    for d in hist:
        w = math.exp(-lam * (n - 1 - idx[id(d)])) if lam else 1.0
        r = d[1]
        for c in single:
            if c in r:
                for m in r:
                    if m != c:
                        single[c][m] += w
        for c in pair:
            if c[0] in r and c[1] in r:
                for m in r:
                    if m not in c:
                        pair[c][m] += w
        for c in triple:
            if c[0] in r and c[1] in r and c[2] in r:
                for m in r:
                    if m not in c:
                        triple[c][m] += w
    return single, pair, triple


def rank(hist, seeds, p=None) -> list[int]:
    """返回 33 个红球按得分从高到低排序。"""
    q = dict(DEFAULT)
    if p:
        q.update(p)
    single, pair, triple = build(hist, seeds, q["lam"])
    score: Counter = Counter()

    def add(cnt, k, weight):
        tot = sum(cnt.values()) or 1
        for m, v in cnt.most_common(k):
            score[m] += weight * (v / tot)

    for cnt in single.values():
        add(cnt, q["topk"], q["w1"])
    for cnt in pair.values():
        add(cnt, q["topk"], q["w2"])
    for cnt in triple.values():
        add(cnt, q["topk_t"], q["w3"])

    if q["recent"]:
        rc = Counter()
        for d in hist[-q["recent_n"]:]:
            for m in d[1]:
                rc[m] += 1
        for m, v in rc.items():
            score[m] += q["recent"] * (v / q["recent_n"])

    if q["gap"]:
        gap = {}
        for m in range(1, 34):
            g = 0
            for d in reversed(hist):
                if m in d[1]:
                    break
                g += 1
            gap[m] = g
        mx = max(gap.values()) or 1
        for m in gap:
            score[m] += q["gap"] * (gap[m] / mx)

    for m in seeds:
        score[m] *= q["pen"]

    ranked = [m for m, _ in score.most_common()]
    ranked += [m for m in range(1, 34) if m not in ranked]
    return ranked


def pick(ranked, p=None, seeds=None) -> list[int]:
    """按三区/奇偶/重号上限约束从排序中取 6 个红球。"""
    q = dict(DEFAULT)
    if p:
        q.update(p)
    seeds = seeds or set()
    out, zone, odd, rep = [], Counter(), 0, 0
    for m in ranked:
        z = 0 if m <= 11 else (1 if m <= 22 else 2)
        if zone[z] >= q["zone_cap"]:
            continue
        if q["odd_cap"] and m % 2 == 1 and odd >= q["odd_cap"]:
            continue
        if m in seeds and rep >= q["max_repeat"]:
            continue
        out.append(m)
        zone[z] += 1
        odd += m % 2
        rep += m in seeds
        if len(out) == 6:
            break
    for m in ranked:
        if len(out) == 6:
            break
        if m not in out:
            out.append(m)
    return sorted(out)


def pick_blue(hist, seeds) -> int:
    """蓝球：近 100 期频率 + 与种子重号较多的期次加权。"""
    c: Counter = Counter()
    for d in hist[-100:]:
        c[d[2]] += 1
    for d in hist:
        if len(d[1] & seeds) >= 3:
            c[d[2]] += 0.25
    return c.most_common(1)[0][0]


def predict(draws, start: str | None = None, p=None, alt: int = 2):
    """用最新一期作种子，给出下期推荐。返回 dict。"""
    hist = window(draws, start)
    seeds = draws[-1][1]
    r = rank(hist, seeds, p)
    main = pick(r, p, seeds)
    alts = []
    used = set(main)
    for _ in range(alt):
        pool = [m for m in r if m not in used]
        if len(pool) < 6:
            break
        a = pick(pool, p, seeds)
        alts.append(a)
        used |= set(a)
    return dict(seed=sorted(seeds), seed_blue=draws[-1][2],
                red=main, blue=pick_blue(hist, seeds),
                alt=alts, ranked=r[:20])


def backtest(draws, start="2024001", wstart="2023001", p=None):
    """滚动回测：对 start 之后每一期，只用之前的数据选号，统计命中。"""
    idxs = [i for i, d in enumerate(draws) if d[0] >= start and i >= 1]
    hits = []
    for i in idxs:
        hist = window(draws[:i], wstart)
        seeds = draws[i - 1][1]
        r = rank(hist, seeds, p)
        hits.append(len(set(pick(r, p, seeds)) & draws[i][1]))
    n = len(hits)
    avg = sum(hits) / n
    sd = (sum((x - avg) ** 2 for x in hits) / (n - 1)) ** 0.5
    dist = Counter(hits)
    p4 = sum(math.comb(6, k) * math.comb(27, 6 - k) for k in (4, 5, 6)) / math.comb(33, 6)
    return dict(n=n, avg=avg, base=6 * 6 / 33, sd=sd,
                se=sd / n ** 0.5, z=(avg - 6 * 6 / 33) / (sd / n ** 0.5),
                dist=dict(sorted(dist.items())),
                ge4=sum(v for k, v in dist.items() if k >= 4), ge4_exp=n * p4)
