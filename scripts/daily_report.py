#!/usr/bin/env python3
"""Daily report for COLLIDE-2V: what ran, finished, failed, and what changed in the last 24 hours.

    python scripts/daily_report.py --out report.html [--notes notes.md] [--hours 24]

Sources (read-only): job history and data summary from the status page's files
(https://collide2v-data.nrp-nautilus.io/status/history.json, summary.json), wandb runs in the project
(needs a local `wandb login`), and commits on the fork's development branch (`git fetch` first).
--notes adds a short hand-written section (plain text; blank lines separate paragraphs, lines starting
with "- " become a list) at the top: assessment, decisions waiting, repairs made.
Writes one self-contained HTML page (same look as the status page) and prints a one-line summary.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from status_page import CSS, _dur, _gb, _ts  # noqa: E402

BASE = "https://collide2v-data.nrp-nautilus.io/status/"
e = html.escape


def get_json(name):
    try:
        with urllib.request.urlopen(BASE + name, timeout=30) as r:
            return json.load(r)
    except Exception as ex:  # noqa: BLE001: report what could not be read instead of failing
        return {"_error": str(ex)}


def wandb_runs(since, entity, project):
    try:
        import wandb
        api = wandb.Api(timeout=60)
        entity = entity or api.default_entity
        runs = api.runs(f"{entity}/{project}", filters={"updated_at": {"$gt": since.isoformat()}}, order="-created_at")
        out = []
        for r in runs:
            m = {k: r.summary.get(k) for k in ("val/acc", "val/auroc", "val/acc_best", "test/acc", "test/auroc", "epoch")}
            out.append({"name": r.name, "state": r.state, "url": r.url, "group": r.group,
                        "user": getattr(r.user, "username", ""), "created": r.created_at,
                        "metrics": {k: v for k, v in m.items() if isinstance(v, (int, float))}})
        return out, None
    except Exception as ex:  # noqa: BLE001
        return [], str(ex)


def commits(since, ref):
    try:
        out = subprocess.check_output(["git", "log", ref, f"--since={since.isoformat()}", "--format=%h%x09%an%x09%s"],
                                      text=True, timeout=30, cwd=Path(__file__).resolve().parents[1])
        return [line.split("\t", 2) for line in out.splitlines() if line.strip()]
    except Exception:  # noqa: BLE001
        return []


def notes_html(text):
    out, items = [], []
    for block in text.strip().split("\n\n"):
        lines = [x for x in block.splitlines() if x.strip()]
        if lines and all(x.lstrip().startswith("- ") for x in lines):
            out.append("<ul>" + "".join(f"<li>{e(x.lstrip()[2:])}</li>" for x in lines) + "</ul>")
        elif lines:
            out.append(f"<p>{e(' '.join(lines))}</p>")
    return "".join(out + items)


def build(hist, summary, runs, runs_err, cms, since, now, notes=""):
    jobs = list(hist.values()) if isinstance(hist, dict) and "_error" not in hist else []
    recent = [j for j in jobs if (_ts(j.get("end")) or _ts(j.get("seen")) or now) >= since
              or (_ts(j.get("created")) or now) >= since]
    started = [j for j in recent if (_ts(j.get("created")) or since) >= since]
    finished = [j for j in recent if j["state"] == "succeeded" and (_ts(j.get("end")) or since) >= since]
    failed = [j for j in recent if j["state"] == "failed" or j.get("failed_pods")]
    running = [j for j in jobs if j["state"] in ("running", "pending") and not j.get("gone")]

    def jrow(j):
        tr = j.get("train") or {}
        m = tr.get("metrics", {}) if tr else {}
        mt = " · ".join(f"{k} {v:.4f}" for k, v in m.items() if k in ("val/acc", "val/auroc", "test/acc"))
        url = tr.get("wandb_url") or j.get("wandb_url")
        return (f"<tr><td><span class='chip {e(j['state'])}'>{e(j['state'])}</span></td><td class='mono'>{e(j['name'])}"
                + "".join(f"<div class='reason'>{e(r)}</div>" for r in j.get("reasons", [])[:2])
                + f"</td><td>{e(j.get('stage', ''))}</td><td>{e(j.get('owner', ''))}</td>"
                f"<td class='num'>{j.get('succeeded', 0)} / {j.get('total', 1)}</td>"
                f"<td class='num'>{_dur(j.get('start') or j.get('created'), j.get('end'))}</td>"
                f"<td class='num'>{e(mt)}</td><td>{f'<a href={chr(39)}{e(url)}{chr(39)}>wandb</a>' if url else ''}</td></tr>")

    jhead = "<tr><th>State</th><th>Job</th><th>Stage</th><th>Owner</th><th>Pods done</th><th>Runtime</th><th>Metrics</th><th></th></tr>"
    jt = (f"<table>{jhead}{''.join(jrow(j) for j in sorted(recent, key=lambda j: j.get('created') or '', reverse=True))}</table>"
          if recent else "<p class='sub'>No jobs started, ran or finished in this window.</p>")
    rrows = "".join(
        f"<tr><td><span class='chip {'succeeded' if r['state'] == 'finished' else 'running' if r['state'] == 'running' else 'failed' if r['state'] in ('failed', 'crashed') else 'unknown'}'>{e(r['state'])}</span></td>"
        f"<td><a href='{e(r['url'])}'>{e(r['name'])}</a></td><td class='mono'>{e(r['group'] or '')}</td><td>{e(r['user'])}</td>"
        f"<td class='num'>{e(' · '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in r['metrics'].items()))}</td></tr>"
        for r in runs)
    rt = (f"<table><tr><th>State</th><th>Run</th><th>Group (data label)</th><th>User</th><th>Latest metrics</th></tr>{rrows}</table>"
          if runs else f"<p class='sub'>{'wandb could not be read: ' + e(runs_err) if runs_err else 'No wandb runs updated in this window.'}</p>")
    ct = ("<table><tr><th>Commit</th><th>Author</th><th>Message</th></tr>" + "".join(
        f"<tr><td class='mono'>{e(h)}</td><td>{e(a)}</td><td>{e(s)}</td></tr>" for h, a, s in cms) + "</table>"
          if cms else "<p class='sub'>No commits on the development branch in this window.</p>")
    drows = summary.get("data", []) if isinstance(summary, dict) else []
    dt_ = "".join(f"<tr><td class='mono'>{e(d['label'])}</td><td class='num'>{d.get('vectorized') or 0} / {d.get('expected', '?')}</td>"
                  f"<td class='num'>{d.get('preprocessed') or 0} / {d.get('expected', '?')}</td><td class='num'>{_gb(d.get('bytes'))}</td></tr>"
                  for d in drows)
    pvc = summary.get("pvc") if isinstance(summary, dict) else None
    pvc_s = f"{pvc['used'] / 1e12:.2f} of {pvc['size'] / 1e12:.1f} TB used" if pvc else "unknown"
    stat = lambda n, label: f"<div class='stat'><b>{n}</b><span>{label}</span></div>"  # noqa: E731
    day = now.astimezone().strftime("%A %B %-d, %Y")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>COLLIDE-2V daily report</title>
<style>{CSS} .notes{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:4px 16px}}</style></head><body><main>
<h1>COLLIDE-2V daily report</h1><p class="sub">{e(day)} · last {int((now - since).total_seconds() // 3600)} hours ·
<a href="https://collide2v-data.nrp-nautilus.io/status/">live status page</a></p>
{f"<h2>Notes</h2><div class='notes'>{notes_html(notes)}</div>" if notes.strip() else ""}
<div class="strip">{stat(len(started), 'jobs started')}{stat(len(finished), 'jobs finished')}{stat(len(failed), 'jobs with failures')}
{stat(len(running), 'running or pending now')}{stat(len(runs), 'wandb runs updated')}{stat(len(cms), 'commits')}</div>
<h2>Jobs</h2>{jt}
<h2>wandb runs</h2>{rt}
<h2>Code</h2>{ct}
<h2>Data on the PVC</h2><p class="sub">{e(pvc_s)}</p><table><tr><th>Label</th><th>Vectorized</th><th>Preprocessed</th><th>Size</th></tr>{dt_}</table>
<footer>Generated {now.strftime('%Y-%m-%d %H:%M UTC')} by scripts/daily_report.py from the status page's job history, wandb and git.</footer>
</main></body></html>"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--notes", default=None, help="file with a short hand-written notes section")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    ap.add_argument("--wandb-project", default="collide2v")
    ap.add_argument("--ref", default="fork/particle-level-pipeline-fixes")
    a = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    since = now - dt.timedelta(hours=a.hours)
    hist, summary = get_json("history.json"), get_json("summary.json")
    runs, err = wandb_runs(since, a.wandb_entity, a.wandb_project)
    cms = commits(since, a.ref)
    notes = Path(a.notes).read_text() if a.notes else ""
    Path(a.out).write_text(build(hist, summary, runs, err, cms, since, now, notes))
    print(f"wrote {a.out}: {len(hist) if isinstance(hist, dict) else 0} jobs in history, {len(runs)} wandb runs, "
          f"{len(cms)} commits{'; wandb error: ' + err if err else ''}")


if __name__ == "__main__":
    main()
