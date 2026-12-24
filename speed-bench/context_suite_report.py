#!/usr/bin/env python3
"""Summarize a context_suite.py run: summary.md, measurements.csv, report.html.

Repeated jobs are reduced to their median. Usage: context_suite_report.py RUN_DIR
"""

import csv
import html
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

NAMES = {"qwen4": "Qwen4 35B-A3B", "nemochonk": "NemoChonk Nano",
         "nemochonk-flash": "NemoChonk Flash", "deepseek": "DeepSeek V4.1 Flash"}
COLORS = {"qwen4": "--s1", "nemochonk": "--s2", "deepseek": "--s3", "nemochonk-flash": "--s4"}


def load(run):
    rows = {}
    for line in (run / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["id"]] = r  # a rerun of a failed job replaces it
    return list(rows.values())


def median(values):
    return statistics.median(values) if values else None


def table(head, body):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---:"] * len(head)) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in row) + " |" for row in body]) + "\n"


def num(v, digits=0):
    return "–" if v is None else f"{v:.{digits}f}"


def klabel(n):
    return f"{n // 1024}k" if n >= 1024 else str(n)


def seconds(s):
    if s is None:
        return "–"
    return f"{s:.1f} s" if s < 60 else f"{int(s) // 60}m {int(s) % 60:02d}s"


def collect(results):
    cold = defaultdict(lambda: defaultdict(list))
    sweep = defaultdict(dict)
    for r in results:
        if r["status"] != "ok":
            continue
        if r["kind"] == "cold":
            cold[r["model"]][int(r["length"])].append(r["rows"][0])
        elif r["kind"] in ("sweep", "variant"):
            for row in r["rows"]:
                sweep[r["model"]][int(row["ctx_tokens"])] = row
    return cold, sweep


def main():
    run = Path(sys.argv[1])
    results = load(run)
    cold, sweep = collect(results)
    models = [m for m in NAMES if m in cold]
    lengths = sorted({n for m in models for n in cold[m]})

    def c(m, n, key):
        return median([r[key] for r in cold[m].get(n, [])])

    md = ["# Suite di contesto\n", "Velocità in token/s. Con più ripetizioni: mediana.\n"]
    ok = sum(r["status"] == "ok" for r in results)
    md.append(f"Job riusciti: {ok} su {len(results)}. "
              f"Swap massima: {max(r['after']['swap_mb'] or 0 for r in results):.0f} MB.\n")
    md.append("## Prompt a freddo (processo nuovo, prompt intero)\n")
    head = ["Prompt"] + [f"{NAMES[m]} {w}" for m in models for w in ("prefill", "attesa", "gen.")]
    body = []
    for n in lengths:
        row = [klabel(n)]
        for m in models:
            p = c(m, n, "prefill_tps")
            row += [num(p), seconds(n / p if p else None), num(c(m, n, "gen_steady_tps"), 1)]
        body.append(row)
    md.append(table(head, body))
    md.append("## Contesto che cresce di 8k alla volta\n")
    head = ["Contesto"] + [f"{NAMES[m]} {w}" for m in models for w in ("prefill", "gen.")]
    body = [[klabel(n)] + [num(sweep[m].get(n, {}).get(k), d) for m in models
                           for k, d in (("prefill_tps", 0), ("gen_steady_tps", 1))]
            for n in sorted(sweep[models[0]])]
    md.append(table(head, body))
    md.append("## Recall: tre codici nascosti al 10, 50 e 90% del testo\n")
    md.append(table(["Modello", "Token", "Codici trovati", "Prefill", "Gen."],
                    [[NAMES[r["model"]], r["length"], f"{len(r['found'])}/3", num(r["prefill_tps"]), num(r["gen_tps"], 1)]
                     for r in results if r["kind"] == "recall" and r["status"] == "ok"]))
    md.append("## Tipo di testo, 8k token\n")
    body = [[NAMES[m], "italiano", num(c(m, 8192, "prefill_tps")), num(c(m, 8192, "gen_steady_tps"), 1)] for m in models]
    body += [[NAMES[r["model"]], {"code": "codice C", "english": "inglese"}[r["id"].split("/")[-1]],
              num(r["rows"][0]["prefill_tps"]), num(r["rows"][0]["gen_steady_tps"], 1)]
             for r in results if r["kind"] == "text" and r["status"] == "ok"]
    md.append(table(["Modello", "Testo", "Prefill", "Gen."], sorted(body)))
    md.append("## Risposte vere in chat, fino a 256 token\n")
    md.append(table(["Modello", "Prova", "Gen.", "MTP"],
                    [[NAMES[r["model"]], r["id"].split("/")[-1], num(r["gen_tps"], 1),
                      html.escape(r["mtp_lines"][-1].split(":", 2)[-1].strip()) if r["mtp_lines"] else "–"]
                     for r in results if r["kind"] == "mtp" and r["status"] == "ok"]))
    variants = [m for m in sweep if m not in NAMES]
    if variants:
        md.append("## Altre quantizzazioni, contesto che raddoppia fino a 32k\n")
        body = []
        for m in variants:
            pts = sweep[m]
            body.append([m] + [f"{num(pts[n]['prefill_tps'])} / {num(pts[n]['gen_steady_tps'], 1)}" for n in sorted(pts)])
        md.append(table(["Prefill / gen."] + [klabel(n) for n in sorted(sweep[variants[0]])], body))
    bad = [r for r in results if r["status"] != "ok"]
    if bad:
        md.append("## Job falliti\n")
        md.append(table(["Job", "Esito"], [[r["id"], r["status"]] for r in bad]))
    (run / "summary.md").write_text("\n".join(md), encoding="utf-8")

    with open(run / "measurements.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["job", "model", "gguf", "kind", "status", "ctx_tokens", "prefill_tokens", "prefill_tps",
                    "gen_tokens", "gen_tps", "gen_steady_tps", "gen_first_ms", "recall_found"])
        for r in results:
            base = [r["id"], r["model"], r["gguf"], r["kind"], r["status"]]
            for x in r.get("rows") or [None]:
                if x:
                    w.writerow(base + [int(x["ctx_tokens"]), int(x["prefill_tokens"]), x["prefill_tps"],
                                       int(x["gen_tokens"]), x["gen_tps"], x["gen_steady_tps"], x["gen_first_ms"], ""])
                else:
                    w.writerow(base + [r.get("length", ""), "", r.get("prefill_tps", ""), "", r.get("gen_tps", ""),
                                       "", "", len(r["found"]) if "found" in r else ""])

    def series(points):
        return [{"name": NAMES[m], "color": f"var({COLORS[m]})", "points": points(m)} for m in models]

    charts = [
        {"title": "Attesa prima della risposta", "sub": "Prompt a freddo di varie lunghezze, in un colpo solo. Secondi, scala logaritmica.",
         "log": True, "xlog": True, "unit": "s",
         "series": series(lambda m: [[n, round(n / c(m, n, "prefill_tps"), 2)] for n in sorted(cold[m])])},
        {"title": "Prefill con prompt a freddo", "sub": "Token al secondo per lunghezza del prompt.", "xlog": True, "unit": "t/s",
         "series": series(lambda m: [[n, round(c(m, n, "prefill_tps"), 1)] for n in sorted(cold[m])])},
        {"title": "Generazione mentre il contesto cresce", "sub": "Token al secondo, 128 token generati ogni 8k di contesto.", "unit": "t/s",
         "series": series(lambda m: [[n, round(r["gen_steady_tps"], 1)] for n, r in sorted(sweep[m].items())])},
    ]
    data = json.dumps(charts, ensure_ascii=False).replace("<", "\\u003c")
    (run / "report.html").write_text(PAGE.replace("/*DATA*/", data), encoding="utf-8")


PAGE = """<!doctype html>
<html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Suite di contesto</title>
<style>
:root{--s1:var(--chart-1,#2a78d6);--s2:var(--chart-2,#1baf7a);--s3:var(--chart-3,#eb6834);--s4:var(--chart-4,#6a4ce2)}
section{margin:0 0 28px}
h2{font-size:15px;font-weight:600;margin:0 0 2px}
p{font-size:13px;margin:0 0 8px;color:var(--muted-foreground,#666)}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;margin:0 0 6px}
.legend i,.tip i{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:6px}
.plot{position:relative;height:250px}
svg{display:block;width:100%;height:250px;overflow:visible}
svg text{font-size:12px;fill:var(--muted-foreground,#666);font-variant-numeric:tabular-nums}
.tip{position:absolute;top:0;pointer-events:none;background:var(--popover,#fff);color:var(--popover-foreground,#111);
border:1px solid var(--border,#ddd);border-radius:var(--radius,8px);padding:8px 10px;font-size:12px;white-space:nowrap;display:none}
.tip b{font-variant-numeric:tabular-nums}
</style></head><body><div id="root"></div>
<script>
const charts=/*DATA*/,NS="http://www.w3.org/2000/svg";
const el=(t,a,p,txt)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(txt!=null)e.textContent=txt;p.append(e);return e};
const h=(t,c,p,txt)=>{const e=document.createElement(t);if(c)e.className=c;if(txt!=null)e.textContent=txt;p.append(e);return e};
const k=n=>n>=1024?Math.round(n/1024)+"k":""+n;
const val=(v,u)=>u==="s"?(v<60?v.toLocaleString("it",{maximumFractionDigits:1})+" s":Math.floor(v/60)+"m "+Math.round(v%60)+"s"):v.toLocaleString("it",{maximumFractionDigits:1})+" t/s";
for(const c of charts){
  const s=h("section","",document.getElementById("root"));h("h2","",s,c.title);h("p","",s,c.sub);
  const lg=h("div","legend",s);c.series.forEach((r,i)=>{const e=h("span","",lg);h("i","",e).style.background=r.color;e.append(r.name)});
  const plot=h("div","plot",s),svg=el("svg",{role:"img","aria-label":c.title},plot),tip=h("div","tip",plot);
  const draw=()=>{
    svg.textContent="";const W=plot.clientWidth,H=250,L=44,R=14,T=10,B=26;
    const xs=[...new Set(c.series.flatMap(r=>r.points.map(p=>p[0])))].sort((a,b)=>a-b);
    const ys=c.series.flatMap(r=>r.points.map(p=>p[1]));
    const fx=c.xlog?Math.log2:v=>v,x0=c.xlog?fx(xs[0]):0,x1=fx(xs.at(-1)),X=v=>L+(fx(v)-x0)/(x1-x0)*(W-L-R);
    let ticks,Y;
    if(c.log){const a=Math.floor(Math.log10(Math.min(...ys))),b=Math.ceil(Math.log10(Math.max(...ys)));
      ticks=[];for(let i=a;i<=b;i++)ticks.push(10**i);Y=v=>H-B-(Math.log10(v)-a)/(b-a)*(H-T-B)}
    else{const m=Math.max(...ys),st=[5,10,20,50,100,200,500].find(q=>m/q<=5)||1000,top=Math.ceil(m/st)*st;
      ticks=[];for(let i=0;i<=top;i+=st)ticks.push(i);Y=v=>H-B-v/top*(H-T-B)}
    for(const t of ticks){el("line",{x1:L,x2:W-R,y1:Y(t),y2:Y(t),stroke:"var(--border,#ddd)"},svg);el("text",{x:L-8,y:Y(t)+4,"text-anchor":"end"},svg,t.toLocaleString("it"))}
    const want=c.xlog?[128,512,2048,8192,32768,131072]:[8192,32768,65536,98304,131072];
    for(const v of want)if(v>=xs[0])el("text",{x:X(v),y:H-6,"text-anchor":"middle"},svg,k(v));
    const cross=el("line",{y1:T,y2:H-B,stroke:"var(--muted-foreground,#888)",visibility:"hidden"},svg);
    c.series.forEach((r,i)=>{el("polyline",{points:r.points.map(p=>X(p[0])+","+Y(p[1])).join(" "),fill:"none",stroke:r.color,"stroke-width":2,"stroke-linejoin":"round"},svg);
      for(const p of r.points)el("circle",{cx:X(p[0]),cy:Y(p[1]),r:3,fill:r.color},svg)});
    plot.onpointermove=e=>{const x=e.clientX-plot.getBoundingClientRect().left,n=xs.reduce((a,b)=>Math.abs(X(b)-x)<Math.abs(X(a)-x)?b:a);
      cross.setAttribute("x1",X(n));cross.setAttribute("x2",X(n));cross.setAttribute("visibility","visible");
      tip.textContent="";h("div","",tip,k(n)+" token");
      c.series.forEach((r,i)=>{const p=r.points.find(q=>q[0]===n);if(!p)return;const d=h("div","",tip);h("i","",d).style.background=r.color;h("b","",d,val(p[1],c.unit));d.append(" "+r.name)});
      tip.style.display="block";tip.style.left=Math.max(0,X(n)>W/2?X(n)-tip.offsetWidth-10:X(n)+10)+"px"};
    plot.onpointerleave=()=>{tip.style.display="none";cross.setAttribute("visibility","hidden")};
  };draw();new ResizeObserver(draw).observe(plot);
}
</script></body></html>
"""

if __name__ == "__main__":
    main()
