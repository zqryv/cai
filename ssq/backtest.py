# -*- coding: utf-8 -*-
"""滚动回测。用法：
    python backtest.py --from 2024001
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="2024001")
    ap.add_argument("--window", default="2023001")
    ap.add_argument("--data", default=None)
    a = ap.parse_args()

    draws = engine.load(a.data)
    r = engine.backtest(draws, a.start, a.window)
    print("回测 %s 起，共 %d 期" % (a.start, r["n"]))
    print("平均命中 %.4f 个红球 | 随机基线 %.4f" % (r["avg"], r["base"]))
    print("标准差 %.3f | 标准误 %.3f | 相对基线 %+.2f 个标准误" % (r["sd"], r["se"], r["z"]))
    print("命中分布 %s" % r["dist"])
    print("命中>=4 共 %d 次，随机期望 %.2f 次" % (r["ge4"], r["ge4_exp"]))


if __name__ == "__main__":
    main()
