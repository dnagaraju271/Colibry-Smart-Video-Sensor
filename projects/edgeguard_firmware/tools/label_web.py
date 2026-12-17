#!/usr/bin/env python3
"""Box labelling page for dataset/board_cam/<class>/ (no internet, stdlib only).

Each frame is a 160x120 PNG with a .json sidecar written by live_web.py or
mine_negatives.py:
    {"board_frame": N, "boxes": [{"i", "x0", "y0", "x1", "y1", "score"}], "complete": true, ...}
Boxes are pixel coordinates of the 160x120 image. The board's boxes are
drafts; this page lets you fix them.

Order: frames with no boxes or with a "note" (mined frames the board's tracker
missed) come first, then the rest; each group by file name.

Key X toggles "exclude": true (saved at once; X again removes it): the frame
is left out of training (tools/export_board_cam.py), e.g. only a sliver of a
person (hand/arm/leg) is visible. Labelling rule: head or clear torso visible
-> box the visible part.

Saving replaces "boxes" and sets "labelled": true. The board's original boxes
are kept once in "board_boxes" so nothing is lost. Boxes you draw carry
"manual": true and score 100. Every other key is left as it was.

    python3 tools/label_web.py                      # person/, port 8010
    python3 tools/label_web.py --cls negative --port 8011
then open http://<host>:8010 .
"""
import argparse
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "board_cam"
W, H = 160, 120
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def load(path):
    with open(path) as f:
        return json.load(f)


def write_json(js, m):
    """Atomic: a reader never sees a half-written file."""
    tmp = js.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m))
    os.replace(tmp, js)


def frame_list(d):
    items = []
    for js in sorted(d.glob("*.json")):
        if not js.with_suffix(".png").exists():
            continue
        m = load(js)
        first = (not m.get("boxes")) or ("note" in m)
        items.append({"name": js.stem, "first": first,
                      "labelled": bool(m.get("labelled")),
                      "exclude": bool(m.get("exclude")),
                      "nboxes": len(m.get("boxes", []))})
    items.sort(key=lambda it: (not it["first"], it["name"]))
    return items


def clean_box(b, i):
    x0, x1 = sorted((int(round(b["x0"])), int(round(b["x1"]))))
    y0, y1 = sorted((int(round(b["y0"])), int(round(b["y1"]))))
    x0, x1 = max(0, x0), min(W - 1, x1)
    y0, y1 = max(0, y0), min(H - 1, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    out = {"i": i, "x0": x0, "x1": x1, "y0": y0, "y1": y1,
           "score": int(b.get("score", 100))}
    if b.get("manual"):
        out["manual"] = True
    return out


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Label __CLS__</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#ddd}
#wrap{display:flex;gap:20px;align-items:flex-start}
canvas{image-rendering:pixelated;cursor:crosshair;border:1px solid #444}
#side{max-width:420px;font-size:14px}
kbd{background:#333;border:1px solid #555;border-radius:3px;padding:0 4px}
.note{color:#fc6}.ok{color:#6c6}.warn{color:#f66}
#bar{height:6px;background:#333;margin:6px 0}#barf{height:6px;background:#6c6;width:0}
#excl{display:none;background:#a00;color:#fff;font-weight:700;padding:6px 10px;border-radius:4px;margin:6px 0}
canvas.excluded{border:4px solid #f33}
table{border-collapse:collapse}td{padding:1px 8px 1px 0;vertical-align:top}
</style></head><body>
<div id="wrap">
<canvas id="cv" width="800" height="600"></canvas>
<div id="side">
<h2 style="margin:0">__CLS__/ <span id="pos"></span></h2>
<div id="bar"><div id="barf"></div></div>
<div id="name" style="font-family:monospace;font-size:12px"></div>
<p id="state"></p>
<div id="excl">EXCLUDED from training (X to undo)</div>
<p id="note" class="note"></p>
<p id="msg"></p>
<table>
<tr><td>drag</td><td>draw a new box</td></tr>
<tr><td>click</td><td>select a box (yellow)</td></tr>
<tr><td><kbd>Del</kbd>/<kbd>Bksp</kbd></td><td>delete the selected box</td></tr>
<tr><td><kbd>C</kbd></td><td>clear all boxes</td></tr>
<tr><td><kbd>Z</kbd></td><td>undo: back to the boxes this frame had when shown</td></tr>
<tr><td><kbd>Enter</kbd>/<kbd>Space</kbd></td><td>save and go to the next frame</td></tr>
<tr><td><kbd>&rarr;</kbd>/<kbd>&larr;</kbd></td><td>next / previous (unsaved edits are saved first)</td></tr>
<tr><td><kbd>U</kbd></td><td>jump to the next frame not yet labelled</td></tr>
<tr><td><kbd>X</kbd></td><td>exclude this frame from training / undo (saved at once)</td></tr>
</table>
<p style="color:#888">Rule: head or clear torso visible &rarr; box the visible part.
Only a sliver (hand, arm, leg) &rarr; <kbd>X</kbd> exclude (not empty).</p>
<p style="color:#888">Green = board box, cyan = drawn by you. Saved frames show
"labelled". The board's original boxes stay in the .json as board_boxes.</p>
</div></div>
<script>
const S=5, W=160, H=120, cv=document.getElementById("cv"), ctx=cv.getContext("2d");
let list=[], k=0, meta=null, boxes=[], orig="[]", sel=-1, drag=null, img=new Image();
const $=id=>document.getElementById(id);
function dirty(){return JSON.stringify(boxes)!==orig;}
async function init(){list=await (await fetch("list")).json(); show(0);}
async function show(i){
  k=Math.max(0,Math.min(list.length-1,i)); const it=list[k];
  meta=await (await fetch("meta/"+it.name)).json();
  boxes=(meta.boxes||[]).map(b=>({x0:b.x0,y0:b.y0,x1:b.x1,y1:b.y1,score:b.score??100,manual:!!b.manual}));
  orig=JSON.stringify(boxes); sel=-1;
  img=new Image(); img.onload=draw; img.src="img/"+it.name+"?"+Date.now();
  $("pos").textContent=(k+1)+" / "+list.length;
  $("name").textContent=it.name;
  $("note").textContent=meta.note?("note: "+meta.note+(meta.phase?"  ["+meta.phase+"]":"")):"";
  const done=list.filter(x=>x.labelled).length;
  $("barf").style.width=(100*done/list.length)+"%";
  $("state").innerHTML=(meta.labelled?'<span class="ok">labelled</span>':'<span class="warn">not labelled</span>')
    +" &middot; "+done+" of "+list.length+" labelled"+'<span id="exn"></span>'+(it.first?" &middot; priority group":"");
  $("msg").textContent="";
  showExcl();
}
function showExcl(){const x=!!(meta&&meta.exclude);
  $("excl").style.display=x?"block":"none"; cv.classList.toggle("excluded",x);
  const ne=list.filter(i=>i.exclude).length; $("exn").textContent=ne?(" \u00b7 "+ne+" excluded"):"";}
async function toggleExclude(){
  if(dirty()&&!await save())return;
  const want=!meta.exclude;
  const r=await fetch("exclude/"+list[k].name,{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({exclude:want})});
  if(!r.ok){$("msg").innerHTML='<span class="warn">exclude failed: '+await r.text()+'</span>';return;}
  meta.exclude=want; list[k].exclude=want; orig=JSON.stringify(boxes);
  $("msg").textContent=want?"excluded (saved)":"exclude removed (saved)"; showExcl();
}
function draw(){
  ctx.imageSmoothingEnabled=false; ctx.drawImage(img,0,0,W*S,H*S);
  boxes.forEach((b,i)=>{ctx.lineWidth=i===sel?3:2;
    ctx.strokeStyle=i===sel?"#ff0":(b.manual?"#0ff":"#0f0");
    ctx.strokeRect(b.x0*S,b.y0*S,(b.x1-b.x0)*S,(b.y1-b.y0)*S);});
  if(drag&&drag.moved){ctx.strokeStyle="#0ff";ctx.setLineDash([6,4]);
    ctx.strokeRect(drag.x*S,drag.y*S,(drag.cx-drag.x)*S,(drag.cy-drag.y)*S);ctx.setLineDash([]);}
}
function pt(e){const r=cv.getBoundingClientRect();
  return [Math.max(0,Math.min(W-1,(e.clientX-r.left)/S)),Math.max(0,Math.min(H-1,(e.clientY-r.top)/S))];}
cv.onmousedown=e=>{const [x,y]=pt(e);drag={x,y,cx:x,cy:y,moved:false};};
cv.onmousemove=e=>{if(!drag)return;const [x,y]=pt(e);drag.cx=x;drag.cy=y;
  if(Math.abs(x-drag.x)+Math.abs(y-drag.y)>1)drag.moved=true;draw();};
window.onmouseup=e=>{if(!drag)return;const d=drag;drag=null;
  if(d.moved&&Math.abs(d.cx-d.x)>=2&&Math.abs(d.cy-d.y)>=2){
    boxes.push({x0:Math.round(Math.min(d.x,d.cx)),y0:Math.round(Math.min(d.y,d.cy)),
      x1:Math.round(Math.max(d.x,d.cx)),y1:Math.round(Math.max(d.y,d.cy)),score:100,manual:true});
    sel=boxes.length-1;}
  else if(!d.moved){ // select the smallest box under the click
    let best=-1,ba=1e9; boxes.forEach((b,i)=>{if(d.x>=b.x0&&d.x<=b.x1&&d.y>=b.y0&&d.y<=b.y1){
      const a=(b.x1-b.x0)*(b.y1-b.y0); if(a<ba){ba=a;best=i;}}}); sel=best;}
  draw();};
async function save(){
  const r=await fetch("save/"+list[k].name,{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({boxes})});
  if(!r.ok){$("msg").innerHTML='<span class="warn">save failed: '+await r.text()+'</span>';return false;}
  list[k].labelled=true; list[k].nboxes=boxes.length; return true;
}
async function go(i,forceSave){ if((forceSave||dirty())&&!await save())return; show(i); }
document.onkeydown=async e=>{
  if(e.key==="ArrowRight"){e.preventDefault();go(k+1,false);}
  else if(e.key==="ArrowLeft"){e.preventDefault();go(k-1,false);}
  else if(e.key==="Enter"||e.key===" "){e.preventDefault();go(k+1,true);}
  else if(e.key==="Delete"||e.key==="Backspace"){e.preventDefault();if(sel>=0){boxes.splice(sel,1);sel=-1;draw();}}
  else if(e.key==="c"||e.key==="C"){boxes=[];sel=-1;draw();}
  else if(e.key==="z"||e.key==="Z"){boxes=JSON.parse(orig);sel=-1;draw();}
  else if(e.key==="x"||e.key==="X"){e.preventDefault();toggleExclude();}
  else if(e.key==="u"||e.key==="U"){let j=list.findIndex((x,i)=>i>k&&!x.labelled);
    if(j<0)j=list.findIndex(x=>!x.labelled); if(j<0){$("msg").textContent="all frames labelled";return;} go(j,false);}
};
init();
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    dir = None
    cls = None

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def frame(self, prefix):
        name = self.path[len(prefix):].split("?")[0]
        if not NAME_RE.match(name) or not (self.dir / (name + ".json")).exists():
            return None
        return name

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send(200, PAGE.replace("__CLS__", self.cls), "text/html; charset=utf-8")
        elif self.path == "/list":
            self.send(200, json.dumps(frame_list(self.dir)))
        elif self.path.startswith("/meta/") and (n := self.frame("/meta/")):
            self.send(200, (self.dir / (n + ".json")).read_text())
        elif self.path.startswith("/img/") and (n := self.frame("/img/")):
            self.send(200, (self.dir / (n + ".png")).read_bytes(), "image/png")
        else:
            self.send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path.startswith("/exclude/"):
            return self.exclude()
        n = self.frame("/save/") if self.path.startswith("/save/") else None
        if not n:
            return self.send(404, "not found", "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            boxes = [b for i, raw in enumerate(body["boxes"]) if (b := clean_box(raw, i))]
            for i, b in enumerate(boxes):
                b["i"] = i
        except (KeyError, ValueError, TypeError) as e:
            return self.send(400, f"bad request: {e}", "text/plain")
        js = self.dir / (n + ".json")
        m = load(js)
        if "board_boxes" not in m:
            m["board_boxes"] = m.get("boxes", [])
        m["boxes"] = boxes
        m["labelled"] = True
        write_json(js, m)
        self.send(200, json.dumps({"ok": True, "n": len(boxes)}))

    def exclude(self):
        """{"exclude": true|false}: set or remove "exclude"; nothing else changes."""
        n = self.frame("/exclude/")
        if not n:
            return self.send(404, "not found", "text/plain")
        try:
            want = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["exclude"]
            if not isinstance(want, bool):
                raise ValueError("exclude must be true or false")
        except (KeyError, ValueError, TypeError) as e:
            return self.send(400, f"bad request: {e}", "text/plain")
        js = self.dir / (n + ".json")
        m = load(js)
        if want:
            m["exclude"] = True
        else:
            m.pop("exclude", None)
        write_json(js, m)
        self.send(200, json.dumps({"ok": True, "exclude": want}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cls", default="person", choices=("person", "negative"))
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    Handler.dir = DATASET / args.cls
    Handler.cls = args.cls
    items = frame_list(Handler.dir)
    print(f"{Handler.dir}: {len(items)} frames, {sum(i['first'] for i in items)} without boxes "
          f"or with a note (shown first), {sum(i['labelled'] for i in items)} labelled, "
          f"{sum(i['exclude'] for i in items)} excluded")
    print(f"open http://<host>:{args.port}/")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
