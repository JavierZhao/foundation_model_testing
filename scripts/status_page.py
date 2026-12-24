#!/usr/bin/env python3
"""Job status page for the COLLIDE-2V pipeline on NRP: one self-contained HTML file.

Reads the Kubernetes Jobs and pods labelled app=collide2v, the training progress files written by
src/callbacks/status_file.py (/data/status/runs/<job>.json) and the processed-data folders on the
PVC, and writes /data/status/index.html, served at https://collide2v-data.nrp-nautilus.io/status/.
A history file (/data/status/history.json) keeps finished Jobs on the page after Kubernetes deletes
them at their TTL. It also shows the namespace's A100 quota and who holds A100s (counts only), from
the namespace's ResourceQuota and the GPU requests of all its pods.

    # in the cluster (k8s/status/: CronJob every 5 min, read-only service account)
    python status_page.py --source incluster --data /data
    # locally, for a preview (needs kubectl; data columns are empty without the PVC)
    python scripts/status_page.py --source kubectl --data /nonexistent --out /tmp/status.html

Standard library only. The page is public: it shows names, states, counts, reasons and metrics,
never environment variables, overrides or secrets. Pods of other projects appear only as a number
of A100s per name prefix (or per display name, see --names).
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import ssl
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

SELECTOR = "app=collide2v"
A100 = "nvidia.com/a100"
SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
HISTORY_DAYS = 30


# ----------------------------------------------------------------------------- fetching

def fetch(source: str, namespace: Optional[str]) -> Dict[str, list]:
    def optional(fn, *args):
        """Quota section inputs: an older Role cannot read them; the rest of the page must still render."""
        try:
            return fn(*args)
        except Exception as ex:  # noqa: BLE001
            print(f"⚠️ could not read {args[0]}: {ex}")
            return None

    if source == "kubectl":
        def get(kind, selector=SELECTOR):
            cmd = ["kubectl", "get", kind, "-o", "json"] + (["-l", selector] if selector else []) + \
                  (["-n", namespace] if namespace else [])
            return json.loads(subprocess.check_output(cmd, timeout=60))["items"]
        return {"jobs": get("jobs"), "pods": get("pods"),
                "quotas": optional(get, "resourcequotas", None), "all_pods": optional(get, "pods", None)}
    ns = namespace or (SA_DIR / "namespace").read_text().strip()
    host = f"https://{os.environ['KUBERNETES_SERVICE_HOST']}:{os.environ.get('KUBERNETES_SERVICE_PORT', '443')}"
    ctx = ssl.create_default_context(cafile=str(SA_DIR / "ca.crt"))
    token = (SA_DIR / "token").read_text().strip()

    def get(path, selector=SELECTOR):
        req = urllib.request.Request(f"{host}{path}" + (f"?labelSelector={selector}" if selector else ""),
                                     headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
            return json.load(r)["items"]
    return {"jobs": get(f"/apis/batch/v1/namespaces/{ns}/jobs"),
            "pods": get(f"/api/v1/namespaces/{ns}/pods"),
            "quotas": optional(get, f"/api/v1/namespaces/{ns}/resourcequotas", None),
            "all_pods": optional(get, f"/api/v1/namespaces/{ns}/pods", None)}


# ----------------------------------------------------------------------------- summarising

def _ts(s: Optional[str]) -> Optional[dt.datetime]:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _short(s: str, n: int = 160) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def pod_reason(p: dict) -> Optional[str]:
    """Why a pod is not running happily, in a few words."""
    st = p.get("status", {})
    for c in st.get("containerStatuses", []) or []:
        w = (c.get("state") or {}).get("waiting")
        if w and w.get("reason") not in (None, "ContainerCreating", "PodInitializing"):
            return _short(f"{w['reason']}: {w.get('message', '')}")
        t = (c.get("state") or {}).get("terminated")
        if t and t.get("exitCode", 0) != 0:
            return f"{t.get('reason', 'Error')} (exit {t.get('exitCode')})"
    if st.get("phase") == "Pending":
        for cond in st.get("conditions", []) or []:
            if cond.get("type") == "PodScheduled" and cond.get("status") == "False":
                return _short(f"unschedulable: {cond.get('message', cond.get('reason', ''))}")
    return None


def summarise_job(job: dict, pods: List[dict]) -> Dict[str, Any]:
    md, spec, st = job["metadata"], job.get("spec", {}), job.get("status", {})
    ann, labels = md.get("annotations", {}) or {}, md.get("labels", {}) or {}
    mine = [p for p in pods if (p["metadata"].get("labels") or {}).get("job-name") == md["name"]]
    phases: Dict[str, int] = {}
    for p in mine:
        ph = p.get("status", {}).get("phase", "Unknown")
        phases[ph] = phases.get(ph, 0) + 1
    conds = {c["type"]: c for c in st.get("conditions", []) or [] if c.get("status") == "True"}
    total = spec.get("completions") or 1
    succeeded, failed, active = st.get("succeeded", 0) or 0, st.get("failed", 0) or 0, st.get("active", 0) or 0
    if "Failed" in conds:
        state = "failed"
    elif "Complete" in conds or "SuccessCriteriaMet" in conds:
        state = "succeeded"
    elif phases.get("Running"):
        state = "running"
    elif phases.get("Pending") or active:
        state = "pending"
    else:
        state = "unknown"
    reasons = sorted({r for r in (pod_reason(p) for p in mine) if r})
    if "Failed" in conds:
        reasons.insert(0, _short(f"job: {conds['Failed'].get('reason', '')} {conds['Failed'].get('message', '')}"))
    start, end = _ts(st.get("startTime")), _ts(st.get("completionTime"))
    created = _ts(md.get("creationTimestamp"))
    pending_since = min((_ts(p["metadata"]["creationTimestamp"]) for p in mine
                         if p.get("status", {}).get("phase") == "Pending"), default=None)
    return {
        "name": md["name"], "stage": labels.get("stage", "?"), "owner": ann.get("collide2v/owner", labels.get("owner", "?")),
        "label": ann.get("collide2v/label", labels.get("label", "?")), "commit": ann.get("collide2v/code-ref", "")[:8],
        "wandb_url": ann.get("collide2v/wandb-url"), "state": state, "total": total, "succeeded": succeeded,
        "failed_pods": failed, "pods": phases, "reasons": reasons[:4],
        "created": created.isoformat() if created else None, "start": start.isoformat() if start else None,
        "end": end.isoformat() if end else None,
        "pending_since": pending_since.isoformat() if pending_since else None, "seen": _now().isoformat(),
    }


def a100_summary(quotas: Optional[List[dict]], all_pods: Optional[List[dict]],
                 names: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """Namespace A100 quota and the A100s requested per group of pods (pending pods count against
    the quota too). Groups: COLLIDE-2V pods by their owner label; every other pod by the longest
    matching prefix in ``names`` ({name prefix: display name}), else by the first part of its name.
    Only counts leave this function: no pod names, images or commands."""
    if quotas is None or all_pods is None:
        return None
    hard = used = None
    for q in quotas:
        st = q.get("status") or {}
        if f"requests.{A100}" in (st.get("hard") or {}):
            hard, used = int(st["hard"][f"requests.{A100}"]), int((st.get("used") or {}).get(f"requests.{A100}", 0))
    names = names or {}
    groups: Dict[str, Dict[str, int]] = {}
    for p in all_pods:
        phase = (p.get("status") or {}).get("phase")
        if phase not in ("Running", "Pending"):
            continue
        n = sum(int(((c.get("resources") or {}).get("requests") or {}).get(A100, 0) or 0)
                for c in p["spec"].get("containers", []))
        if not n:
            continue
        md = p["metadata"]
        labels = md.get("labels") or {}
        if labels.get("app") == "collide2v":
            who = f"{labels.get('owner', '?')} (COLLIDE-2V)"
        else:
            match = max((k for k in names if md["name"].startswith(k)), key=len, default=None)
            who = names[match] if match else md["name"].split("-")[0] + "-*"
        g = groups.setdefault(who, {"running": 0, "pending": 0})
        g["running" if phase == "Running" else "pending"] += n
    rows = [{"who": w, **g} for w, g in sorted(groups.items(), key=lambda t: -(t[1]["running"] + t[1]["pending"]))]
    return {"hard": hard, "used": used, "groups": rows}


def data_progress(data: Path, label: str) -> Dict[str, Any]:
    """Files present vs expected for one data label (expected = split manifest size)."""
    root = data / "processed" / label
    out: Dict[str, Any] = {"label": label}
    man = root / "vectorized" / "split_manifest_global.json"
    if man.exists():
        try:
            m = json.loads(man.read_text())
            out["expected"] = sum(len(v) for s in m.values() for v in s.values())
            out["classes"] = len(m)
        except (OSError, ValueError):
            pass
    for stage in ("vectorized", "preprocessed"):
        d = root / stage
        out[stage] = sum(1 for _ in d.glob("*/*/*_x.npy")) if d.exists() else None
    out["normalization"] = (root / "preprocessed" / "norm_stats.done").exists()
    try:  # CephFS keeps recursive sizes as an xattr: free, no directory walk
        out["bytes"] = int(os.getxattr(root, "ceph.dir.rbytes"))
    except (OSError, AttributeError, ValueError):
        out["bytes"] = None
    return out


def train_progress(data: Path, job: str) -> Optional[dict]:
    f = data / "status" / "runs" / f"{job}.json"
    try:
        rec = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    keep = ("phase", "epoch", "max_epochs", "global_step", "updated", "wandb_url", "metrics", "error", "started")
    return {k: rec[k] for k in keep if k in rec}


def update_history(path: Path, current: List[dict]) -> List[dict]:
    try:
        hist = json.loads(path.read_text())
    except (OSError, ValueError):
        hist = {}
    live = {j["name"] for j in current}
    for j in current:
        hist[j["name"]] = j
    for name, j in hist.items():
        if name not in live and not j.get("gone"):
            j["gone"] = True
            if j["state"] in ("running", "pending", "unknown"):
                j["state"] = "deleted"
    cutoff = _now() - dt.timedelta(days=HISTORY_DAYS)
    hist = {k: v for k, v in hist.items() if (_ts(v.get("seen")) or _now()) > cutoff}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(hist, indent=1))
    os.replace(tmp, path)
    return list(hist.values())


# ----------------------------------------------------------------------------- rendering

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mute:#6b6b66;--line:#e4e3df;--card:#fff;
--ok:#1f7a4d;--okb:#e3f3ea;--run:#1d5fa8;--runb:#e4eefa;--pend:#8a6100;--pendb:#fbf0d6;
--bad:#b3261e;--badb:#fbe4e2;--gone:#6b6b66;--goneb:#efeeeb}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--mute:#9b9a94;--line:#2e2d2a;--card:#1e1e1c;
--okb:#173726;--ok:#7fd3a4;--runb:#172a40;--run:#8ab8ee;--pendb:#3a2e10;--pend:#e8c16a;--badb:#41201d;--bad:#f0a39c;
--goneb:#2a2a27;--gone:#9b9a94}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}h1{font-size:22px;margin:0 0 2px}
h2{font-size:16px;margin:30px 0 10px}.sub{color:var(--mute);margin:0 0 18px}
.strip{display:flex;gap:10px;flex-wrap:wrap}.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:110px}
.stat b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.stat span{color:var(--mute);font-size:12px}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--mute);font-weight:600}tr:last-child td{border-bottom:0}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}
.chip{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;font-weight:600;white-space:nowrap}
.succeeded{background:var(--okb);color:var(--ok)}.running{background:var(--runb);color:var(--run)}
.pending{background:var(--pendb);color:var(--pend)}.failed{background:var(--badb);color:var(--bad)}
.unknown,.deleted{background:var(--goneb);color:var(--gone)}
.bar{height:6px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:4px;min-width:90px}
.bar i{display:block;height:100%;background:var(--run)}.reason{color:var(--mute);font-size:12px;margin-top:3px}
.attn{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--bad);border-radius:8px;padding:10px 14px;margin:6px 0}
a{color:var(--run)}details summary{cursor:pointer;color:var(--mute);margin:8px 0}footer{color:var(--mute);font-size:12px;margin-top:30px}
"""


def _ago(iso: Optional[str]) -> str:
    t = _ts(iso)
    if not t:
        return ""
    s = int((_now() - t).total_seconds())
    return f"{s // 60} min ago" if s < 3600 else f"{s // 3600} h ago" if s < 86400 else f"{s // 86400} d ago"


def _dur(a: Optional[str], b: Optional[str]) -> str:
    ta, tb = _ts(a), _ts(b) or _now()
    if not ta:
        return ""
    s = int((tb - ta).total_seconds())
    return f"{s // 60} min" if s < 3600 else f"{s / 3600:.1f} h"


def _gb(b: Optional[int]) -> str:
    return "" if b is None else f"{b / 1e9:,.1f} GB"


def render(jobs: List[dict], data_rows: List[dict], pvc: Optional[dict], a100: Optional[dict] = None) -> str:
    e = html.escape
    order = {"failed": 0, "running": 1, "pending": 2, "unknown": 3, "succeeded": 4, "deleted": 5}
    jobs = sorted(jobs, key=lambda j: j.get("created") or "", reverse=True)  # newest first ...
    jobs = sorted(jobs, key=lambda j: (j.get("gone", False), order.get(j["state"], 9)))  # ... within state
    live = [j for j in jobs if not j.get("gone")]
    counts = {s: sum(1 for j in live if j["state"] == s) for s in ("running", "pending", "failed", "succeeded")}
    attn = []
    for j in live:
        if j["state"] == "failed" or j["failed_pods"]:
            attn.append(f"<b>{e(j['name'])}</b>: {j['failed_pods']} failed pod(s). {e('; '.join(j['reasons'][:2]))}")
        elif j["state"] == "pending" and j.get("pending_since") and \
                (_now() - _ts(j["pending_since"])).total_seconds() > 1800:
            attn.append(f"<b>{e(j['name'])}</b>: pending for {_dur(j['pending_since'], None)}. {e('; '.join(j['reasons'][:1]))}")

    def job_row(j):
        tr = j.get("train") or {}
        if j["stage"] == "train" and tr:
            ep, mx = tr.get("epoch"), tr.get("max_epochs")
            m = tr.get("metrics", {})
            prog = f"epoch {ep}" + (f" / {mx}" if mx and mx > 0 else "")
            bits = [f"{k} {v:.4f}" for k, v in m.items() if k in ("val/acc", "val/auroc", "val/loss")]
            pct = 100 * (ep + 1) / mx if (ep is not None and mx and mx > 0) else None
            progress = f"{e(prog)}<div class='reason'>{e(' · '.join(bits))}</div>" + \
                       (f"<div class='bar'><i style='width:{min(pct, 100):.0f}%'></i></div>" if pct else "")
        else:
            pct = 100 * j["succeeded"] / j["total"] if j["total"] else 0
            progress = f"{j['succeeded']} / {j['total']} pods" + \
                       f"<div class='bar'><i style='width:{pct:.0f}%'></i></div>"
        pods = ", ".join(f"{v} {k.lower()}" for k, v in sorted(j["pods"].items())) or ("gone" if j.get("gone") else "")
        if j["failed_pods"]:
            pods += f", {j['failed_pods']} failed attempts"
        url = tr.get("wandb_url") or j.get("wandb_url")
        links = f"<a href='{e(url)}'>wandb</a>" if url else ""
        reasons = "".join(f"<div class='reason'>{e(r)}</div>" for r in j["reasons"][:2])
        return (f"<tr><td><span class='chip {e(j['state'])}'>{e(j['state'])}</span></td>"
                f"<td><div class='mono'>{e(j['name'])}</div>{reasons}</td><td>{e(j['stage'])}</td>"
                f"<td class='mono'>{e(str(j['label']))}</td><td>{e(j['owner'])}</td><td class='num'>{progress}</td>"
                f"<td>{e(pods)}</td><td class='num'>{_dur(j.get('start') or j.get('created'), j.get('end'))}"
                f"<div class='reason'>{_ago(j.get('created'))}</div></td>"
                f"<td class='mono'>{e(j['commit'])}</td><td>{links}</td></tr>")

    head = ("<tr><th>State</th><th>Job</th><th>Stage</th><th>Data label</th><th>Owner</th><th>Progress</th>"
            "<th>Pods</th><th>Runtime</th><th>Commit</th><th></th></tr>")
    recent = [j for j in jobs if not j.get("gone")]
    old = [j for j in jobs if j.get("gone")]
    data_html = "".join(
        f"<tr><td class='mono'>{e(d['label'])}</td><td class='num'>{d.get('classes', '')}</td>"
        f"<td class='num'>{'' if d.get('vectorized') is None else d['vectorized']} / {d.get('expected', '?')}</td>"
        f"<td class='num'>{'' if d.get('preprocessed') is None else d['preprocessed']} / {d.get('expected', '?')}</td>"
        f"<td>{'yes' if d.get('normalization') else 'no'}</td><td class='num'>{_gb(d.get('bytes'))}</td></tr>"
        for d in data_rows)
    pvc_html = ""
    if pvc:
        pvc_html = (f"<div class='stat'><b>{pvc['used'] / 1e12:.2f} TB</b><span>of {pvc['size'] / 1e12:.1f} TB "
                    f"on the PVC</span></div>")
    a100_html = ""
    if a100:
        tot_r, tot_p = sum(g["running"] for g in a100["groups"]), sum(g["pending"] for g in a100["groups"])
        tiles = ""
        if a100.get("hard") is not None:
            tiles = (f"<div class='strip'><div class='stat'><b>{a100['used']} / {a100['hard']}</b><span>A100s requested "
                     f"of the namespace quota</span></div><div class='stat'><b>{a100['hard'] - a100['used']}</b>"
                     f"<span>left to request</span></div><div class='stat'><b>{tot_r}</b><span>running</span></div>"
                     f"<div class='stat'><b>{tot_p}</b><span>waiting for a free A100</span></div></div>")
        rows = "".join(f"<tr><td>{e(g['who'])}</td><td class='num'>{g['running']}</td><td class='num'>{g['pending']}</td>"
                       f"<td class='num'>{g['running'] + g['pending']}</td></tr>" for g in a100["groups"])
        a100_html = (f"<h2>A100 quota</h2>{tiles}<p class='sub' style='margin:10px 0 8px'>The quota counts waiting pods "
                     f"as well as running ones. All projects in the namespace are included.</p>"
                     f"<table style='max-width:620px'><tr><th>Who</th><th>Running</th><th>Waiting</th><th>Total</th></tr>"
                     f"{rows or '<tr><td colspan=4>No A100 requests.</td></tr>'}</table>")
    now = _now().strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="120">
<title>COLLIDE-2V jobs</title><style>{CSS}</style></head><body><main>
<h1>COLLIDE-2V jobs on NRP</h1><p class="sub">Namespace cms-ml · updated {now} · refreshes every 2 minutes ·
<a href="../">data browser</a></p>
<div class="strip"><div class="stat"><b>{counts['running']}</b><span>running</span></div>
<div class="stat"><b>{counts['pending']}</b><span>pending</span></div>
<div class="stat"><b>{counts['failed']}</b><span>failed</span></div>
<div class="stat"><b>{counts['succeeded']}</b><span>finished, not yet deleted</span></div>{pvc_html}</div>
{a100_html}
<h2>Needs attention</h2>{''.join(f"<div class='attn'>{a}</div>" for a in attn) or "<p class='sub'>Nothing.</p>"}
<h2>Jobs</h2><table>{head}{''.join(job_row(j) for j in recent) or '<tr><td colspan=10>No live jobs.</td></tr>'}</table>
<details><summary>{len(old)} earlier jobs (deleted from the cluster, last known state)</summary>
<table>{head}{''.join(job_row(j) for j in old)}</table></details>
<h2>Data on the PVC</h2><table><tr><th>Label</th><th>Classes</th><th>Vectorized files</th><th>Preprocessed files</th>
<th>Normalization fitted</th><th>Size</th></tr>{data_html or '<tr><td colspan=6>No data folders found.</td></tr>'}</table>
<footer>Generated by scripts/status_page.py. Pod logs: /data/logs/jobs/ on the PVC. Training metrics: wandb links.</footer>
</main></body></html>"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["incluster", "kubectl"], default="incluster")
    ap.add_argument("--namespace", default=None)
    ap.add_argument("--data", default="/data")
    ap.add_argument("--out", default=None, help="default: <data>/status/index.html")
    ap.add_argument("--names", default="/names/names.json",
                    help="optional JSON {pod name prefix: display name} for the A100 table (kept out of the repo)")
    a = ap.parse_args(argv)
    data = Path(a.data)
    raw = fetch(a.source, a.namespace)
    jobs = [summarise_job(j, raw["pods"]) for j in raw["jobs"]]
    names = json.loads(Path(a.names).read_text()) if a.names and Path(a.names).is_file() else {}
    a100 = a100_summary(raw.get("quotas"), raw.get("all_pods"), names)
    if (data / "status").parent.exists() and data.exists():
        jobs = update_history(data / "status" / "history.json", jobs)
    for j in jobs:
        if j["stage"] == "train":
            j["train"] = train_progress(data, j["name"]) if data.exists() else None
    labels = sorted(p.name for p in (data / "processed").iterdir() if p.is_dir()) if (data / "processed").exists() else []
    data_rows = [data_progress(data, lab) for lab in labels]
    pvc = None
    if data.exists():
        st = os.statvfs(data)
        pvc = {"size": st.f_blocks * st.f_frsize, "used": (st.f_blocks - st.f_bfree) * st.f_frsize}
    if data.exists():  # machine-readable copy for scripts/daily_report.py
        summ = data / "status" / "summary.json"
        summ.parent.mkdir(parents=True, exist_ok=True)
        tmp = summ.with_name(f".{summ.name}.tmp")
        tmp.write_text(json.dumps({"updated": _now().isoformat(), "data": data_rows, "pvc": pvc, "a100": a100}, indent=1))
        os.replace(tmp, summ)
    out = Path(a.out) if a.out else data / "status" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(render(jobs, data_rows, pvc, a100))
    os.replace(tmp, out)
    print(f"wrote {out}: {len(jobs)} jobs, {len(data_rows)} data labels")


if __name__ == "__main__":
    main()
