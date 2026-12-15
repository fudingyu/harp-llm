# -*- coding: utf-8 -*-
"""极简 CDP 驱动(只用 websocket-client),给算家云控制台开关机用。

用法:
  python _sjy.py nav <url>
  python _sjy.py text
  python _sjy.py eval "<js>"
  python _sjy.py clickx "<xpath>"
  python _sjy.py clickcss "<selector>"
  python _sjy.py state
"""
import json, sys, time, urllib.request
import websocket

import os
PORT = int(os.environ.get("SJY_PORT", "9333"))


def page_target():
    ts = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list"))
    pages = [t for t in ts if t.get("type") == "page"]
    if not pages:
        raise SystemExit("没有 page target")
    return pages[0]


class CDP:
    def __init__(self):
        self.ws = websocket.create_connection(page_target()["webSocketDebuggerUrl"],
                                             timeout=30, max_size=64 * 1024 * 1024,
                                             suppress_origin=True)
        self.i = 0

    def send(self, method, **params):
        self.i += 1
        mid = self.i
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise SystemExit(f"CDP error: {msg['error']}")
                return msg.get("result", {})

    def ev(self, expr):
        r = self.send("Runtime.evaluate", expression=expr, returnByValue=True,
                      awaitPromise=True, userGesture=True)
        res = r.get("result", {})
        if r.get("exceptionDetails"):
            return {"__err": str(r["exceptionDetails"].get("text"))}
        return res.get("value")

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


def main():
    a = sys.argv[1]
    c = CDP()
    try:
        if a == "nav":
            c.send("Page.enable")
            c.send("Page.navigate", url=sys.argv[2])
            time.sleep(4)
            print(c.ev("JSON.stringify({u:location.href,title:document.title})"))
        elif a == "text":
            print(c.ev("document.body.innerText.replace(/\\s+/g,' ').slice(0,1500)"))
        elif a == "eval":
            print(json.dumps(c.ev(sys.argv[2]), ensure_ascii=False))
        elif a == "clickx":
            xp = sys.argv[2].replace('"', '\\"')
            js = ('(function(){var r=document.evaluate("%s",document,null,'
                  'XPathResult.FIRST_ORDERED_NODE_TYPE,null);var e=r.singleNodeValue;'
                  'if(!e)return "NOTFOUND";e.scrollIntoView({block:"center"});'
                  'e.click();return "CLICKED:"+(e.innerText||e.tagName).slice(0,30);})()') % xp
            print(c.ev(js))
            time.sleep(2)
        elif a == "clickcss":
            sel = sys.argv[2].replace('"', '\\"')
            js = ('(function(){var e=document.querySelector("%s");if(!e)return "NOTFOUND";'
                  'e.scrollIntoView({block:"center"});e.click();'
                  'return "CLICKED:"+(e.innerText||e.tagName).slice(0,30);})()') % sel
            print(c.ev(js))
            time.sleep(2)
        elif a == "state":
            js = ('JSON.stringify({u:location.href,'
                  'run:/运行中|已暂停计费|立即关机/.test(document.body.innerText),'
                  'off:/已关机|立即开机|无显卡开机/.test(document.body.innerText),'
                  'coin:(document.body.innerText.match(/算家币[^\\n]{0,20}/)||[""])[0],'
                  't:document.body.innerText.replace(/\\s+/g," ").slice(0,300)})')
            print(c.ev(js))
        else:
            raise SystemExit("未知动作 " + a)
    finally:
        c.close()


main()
