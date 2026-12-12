# -*- coding: utf-8 -*-
"""
以 2026138-2026142 五期为靶，倒推参数：看参数空间里能拟合到什么程度。

设计要点：
1) 参数空间枚举（分层网格 + 随机采样），每个参数组对 5 个靶各出一注。
2) 打分函数与 ssq/engine.py 完全一致（单号/二连/三连条件共现 + 近期热号 + 遗漏 + 重号惩罚）。
3) 记录：每靶最高命中、五靶命中总和的最大值、以及参数组的去重后输出集合。
4) 空模型：靶号换成随机 6 数组合，重跑同一搜索，得到"搜索本身能刷出多高"的零分布。
   注意 —— 排名只依赖种子与历史，不依赖靶号，所以空模型可以零成本复用所有输出。

用法：python search5.py [参数组数，默认 200000]
"""
import csv
import itertools
import json
import os
import random
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ssq"))
import engine

TARGETS = ["2026138", "2026139", "2026140", "2026141", "2026142"]

_cands = [os.path.join(os.path.dirname(HERE), "ssq", "data", "ssq.csv"),
          os.path.join(os.path.dirname(os.path.dirname(HERE)), "ssq", "ssq_history.csv")]
DATA = next((x for x in _cands if os.path.exists(x)), _cands[0])


def load():
    rows = list(csv.DictReader(open(DATA, encoding="utf-8-sig")))
    out = [(r["issue"], {int(x) for x in r["red"].split(",")}, int(r["blue"])) for r in rows]
    out.sort(key=lambda d: d[0])
    return out


def norm(counter, topk):
    tot = sum(counter.values()) or 1
    return [(m, v / tot) for m, v in counter.most_common(topk)]


def main():
    t0 = time.time()
    draws = load()
    pos = {d[0]: i for i, d in enumerate(draws)}
    slots = [pos[t] for t in TARGETS]
    actual = [draws[i][1] for i in slots]
    print("靶期:", [(TARGETS[k], sorted(actual[k])) for k in range(5)])

    LAMS = [0.0, 0.002, 0.004, 0.008, 0.016, 0.032]
    WINS = ["2013001", "2023001", "2024001"]

    # ---- 预计算：每 (slot, win, lam) 三路计数器，已归一化并截断到最大 topk ----
    TOPK_MAX = 12
    pre = {}
    for si, i in enumerate(slots):
        seeds = draws[i - 1][1]
        for w in WINS:
            hist = [d for d in draws[:i] if d[0] >= w]
            gap = {}
            for m in range(1, 34):
                g = 0
                for d in reversed(hist):
                    if m in d[1]:
                        break
                    g += 1
                gap[m] = g
            mx = max(gap.values()) or 1
            gapn = {m: gap[m] / mx for m in gap}
            rec = {}
            for n in (30, 50, 100, 200):
                c = Counter()
                for d in hist[-n:]:
                    for m in d[1]:
                        c[m] += 1
                rec[n] = {m: c[m] / n for m in range(1, 34)}
            for lam in LAMS:
                s, p, t3 = engine.build(hist, seeds, lam)
                pre[(si, w, lam)] = (
                    [norm(c, TOPK_MAX) for c in s.values()],
                    [norm(c, TOPK_MAX) for c in p.values()],
                    [norm(c, TOPK_MAX) for c in t3.values()],
                    gapn, rec,
                )
        print("  预计算 slot %d 完成  %.1fs" % (si, time.time() - t0))

    seeds_list = [draws[i - 1][1] for i in slots]

    def pick(order, q, seeds):
        zc, oc, mr = q["zone_cap"], q["odd_cap"], q["max_repeat"]
        out, zone, odd, rep = [], Counter(), 0, 0
        for m in order:
            z = 0 if m <= 11 else (1 if m <= 22 else 2)
            if zone[z] >= zc:
                continue
            if oc and m % 2 == 1 and odd >= oc:
                continue
            if m in seeds and rep >= mr:
                continue
            out.append(m)
            zone[z] += 1
            odd += m % 2
            rep += m in seeds
            if len(out) == 6:
                break
        for m in order:
            if len(out) == 6:
                break
            if m not in out:
                out.append(m)
        return sorted(out)

    def make_output(q):
        out = []
        for si in range(5):
            S, P, T, gapn, rec = pre[(si, q["win"], q["lam"])]
            sc = [0.0] * 34
            w1, w2, w3 = q["w1"], q["w2"], q["w3"]
            k1, k3 = q["topk"], q["topk_t"]
            if w1:
                for c in S:
                    for m, v in c[:k1]:
                        sc[m] += w1 * v
            if w2:
                for c in P:
                    for m, v in c[:k1]:
                        sc[m] += w2 * v
            if w3:
                for c in T:
                    for m, v in c[:k3]:
                        sc[m] += w3 * v
            if q["recent"]:
                rr = rec[q["recent_n"]]
                for m in range(1, 34):
                    sc[m] += q["recent"] * rr[m]
            if q["gap"]:
                for m in range(1, 34):
                    sc[m] += q["gap"] * gapn[m]
            for m in seeds_list[si]:
                sc[m] *= q["pen"]
            order = sorted(range(1, 34), key=lambda m: -sc[m])
            out.append(pick(order, q, seeds_list[si]))
        return out

    grid = dict(
        lam=LAMS, win=WINS,
        w1=[0.0, 0.5, 1.0, 1.6, 2.4],
        w2=[0.0, 0.8, 1.6, 2.4, 3.2],
        w3=[0.0, 0.9, 1.8, 2.7, 3.6],
        topk=[4, 6, 8, 12], topk_t=[3, 4, 6, 8],
        recent=[0.0, 0.2, 0.35, 0.6, 1.0],
        recent_n=[30, 50, 100, 200],
        gap=[0.0, 0.3, 0.6, 1.0],
        pen=[0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0],
        max_repeat=[1, 2, 3, 6],
        zone_cap=[3, 4, 5, 6],
        odd_cap=[0, 3, 4, 5],
    )
    keys = list(grid)
    space = 1
    for k in keys:
        space *= len(grid[k])
    print("\n参数空间大小: %d" % space)

    random.seed(20261212)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    samples, seen = [], set()
    core = ["w1", "w2", "w3", "topk", "topk_t", "pen", "max_repeat", "zone_cap", "odd_cap"]
    for combo in itertools.product(*[grid[k] for k in core]):
        q = dict(zip(core, combo))
        q.update(lam=0.004, win="2023001", recent=0.35, recent_n=50, gap=0.0)
        key = tuple(q[k] for k in keys)
        if key not in seen:
            seen.add(key)
            samples.append(q)
    print("核心网格: %d 组" % len(samples))
    while len(samples) < N:
        q = {k: random.choice(grid[k]) for k in keys}
        key = tuple(q[k] for k in keys)
        if key in seen:
            continue
        seen.add(key)
        samples.append(q)
    print("总参数组: %d" % len(samples))

    best, best_sum = None, -1
    per_slot_max = [0] * 5
    hist_sum = Counter()
    uniq = set()
    t1 = time.time()
    for n, q in enumerate(samples):
        o = make_output(q)
        hits = [len(set(o[k]) & actual[k]) for k in range(5)]
        s = sum(hits)
        hist_sum[s] += 1
        uniq.add(tuple(tuple(x) for x in o))
        for k in range(5):
            if hits[k] > per_slot_max[k]:
                per_slot_max[k] = hits[k]
        if s > best_sum:
            best_sum, best = s, (q, o, hits)
        if (n + 1) % 20000 == 0:
            print("  %d/%d  %.0fs  当前最优和=%d %s" %
                  (n + 1, len(samples), time.time() - t1, best_sum, best[2]))

    print("\n评估完成 %.0fs" % (time.time() - t1))
    print("去重后不同输出组合数: %d / %d" % (len(uniq), len(samples)))
    print("每靶最高命中: %s" % per_slot_max)
    print("五靶命中和分布:", sorted(hist_sum.items(), reverse=True)[:8])
    print("\n最优参数:", {k: best[0][k] for k in keys})
    print("最优输出:", [sorted(x) for x in best[1]], "命中", best[2], "总和", best_sum)

    # ---- 空模型：靶号随机化 ----
    print("\n空模型：把靶号换成随机 6 数，看同一搜索能刷到多高")
    R = 1000
    rnd = random.Random(7)
    structs = [[sum(1 << (m - 1) for m in x) for x in o] for o in uniq]
    print("空模型使用去重后 %d 个 5 联结构" % len(structs))
    null_max = []
    t2 = time.time()
    for r in range(R):
        tg = [sum(1 << (m - 1) for m in rnd.sample(range(1, 34), 6)) for _ in range(5)]
        mx = 0
        for st in structs:
            s2 = ((st[0] & tg[0]).bit_count() + (st[1] & tg[1]).bit_count() +
                  (st[2] & tg[2]).bit_count() + (st[3] & tg[3]).bit_count() +
                  (st[4] & tg[4]).bit_count())
            if s2 > mx:
                mx = s2
                if mx >= best_sum:
                    break
        null_max.append(mx)
    null_max.sort()
    print("空模型 %.0fs" % (time.time() - t2))
    print("空模型最优和: 均值 %.2f 中位 %d 95分位 %d 最大 %d" % (
        sum(null_max) / R, null_max[len(null_max) // 2],
        null_max[int(R * 0.95)], null_max[-1]))
    pval = sum(1 for x in null_max if x >= best_sum) / R
    print("实测最优和 %d 对应 p = %.4f" % (best_sum, pval))

    json.dump(dict(space=space, n=len(samples), uniq=len(uniq),
                   per_slot_max=per_slot_max, best_sum=best_sum,
                   best_params={k: best[0][k] for k in keys},
                   best_out=[sorted(x) for x in best[1]], best_hits=best[2],
                   null_mean=sum(null_max) / R, null_p95=null_max[int(R * 0.95)],
                   null_max=null_max[-1], pval=pval,
                   hist_sum={str(k): v for k, v in sorted(hist_sum.items())}),
              open(os.path.join(HERE, "search5.json"), "w"), ensure_ascii=False, indent=1)
    print("\n总耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
