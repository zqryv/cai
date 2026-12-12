# -*- coding: utf-8 -*-
"""下期选号。用法：
    python predict.py                    # 默认窗口 2023001 起
    python predict.py --start 2024001
    python predict.py --json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine


def fmt(xs):
    return " ".join("%02d" % x for x in xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023001", help="历史窗口起始期号")
    ap.add_argument("--data", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    draws = engine.load(a.data)
    r = engine.predict(draws, a.start)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return
    print("最新一期 %s  红 %s  蓝 %02d" % (draws[-1][0], fmt(r["seed"]), r["seed_blue"]))
    print("窗口 %s - %s  共 %d 期" % (a.start, draws[-1][0], len(engine.window(draws, a.start))))
    print()
    print("主推  红 %s   蓝 %02d" % (fmt(r["red"]), r["blue"]))
    for i, alt in enumerate(r["alt"], 1):
        print("备选%d 红 %s" % (i, fmt(alt)))
    print("候选前20: %s" % fmt(r["ranked"]))


if __name__ == "__main__":
    main()
