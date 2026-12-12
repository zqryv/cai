# -*- coding: utf-8 -*-
"""从福彩官网拉取双色球历史开奖数据（2013 至今），写入 data/ssq.csv。
用法：python fetch.py
"""
import csv
import json
import os
import time
import urllib.request

URL = ("https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"
       "?name=ssq&issueCount=&issueStart=&issueEnd=&dayStart=&dayEnd="
       "&pageNo={p}&pageSize=100&week=&systemType=PC")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://www.cwl.gov.cn/ygkj/wqkjgg/ssq/",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "X-Requested-With": "XMLHttpRequest",
}


def get(page):
    req = urllib.request.Request(URL.format(p=page), headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "data", "ssq.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    rows, page, total = [], 1, None
    while True:
        d = get(page)
        if total is None:
            total = d.get("total", 0)
        res = d.get("result") or []
        if not res:
            break
        for it in res:
            rows.append((it["code"], it["red"], it["blue"]))
        if len(rows) >= total:
            break
        page += 1
        time.sleep(0.4)

    rows = sorted(set(rows))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["issue", "red", "blue"])
        w.writerows(rows)
    print("saved %d rows -> %s" % (len(rows), out))
    print("range %s - %s" % (rows[0][0], rows[-1][0]))


if __name__ == "__main__":
    main()
