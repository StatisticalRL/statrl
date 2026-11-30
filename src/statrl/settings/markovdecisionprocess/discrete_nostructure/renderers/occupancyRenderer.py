"""Self-contained HTML renderer for Cesaro occupancy kernels."""
from __future__ import annotations

import html
import json
from pathlib import Path
import os
import numpy as np

from statrl.settings.markovdecisionprocess.discrete_nostructure.occupancy import (
    policy_transition_matrix,
    cesaro_averages,
    occupancy_distributions,
)


class OccupancyHTMLRenderer:
    """Render policy-induced Cesaro averages and state occupancies.

    The output is a standalone HTML file with a horizon slider and three views:
    the Cesaro matrix, the occupancy distribution from ``env.isd``, and (when
    available) a GridWorld spatial map. It is called directly, independently
    of the trajectory renderer lifecycle.

    Parameters
    ----------
    output_dir : path-like, default ``"renderings"``
        Output directory.
    filename : str, default ``"occupancy.html"``
        HTML filename.
    horizons : iterable of int, optional
        Defaults to ``1, 2, 4, ..., 1024``.
    initial_distribution : array-like, optional
        Defaults to ``env.isd``. Used for the state-occupancy view only.
    title : str, optional
        Display title. Defaults to the environment name.
    """

    def __init__(self, output_dir="renderings", filename="occupancy.html",
                 horizons=None, initial_distribution=None, title=None):
        self.output_dir = Path(output_dir)
        self.filename = str(filename)
        self.horizons = list(horizons) if horizons is not None else [2**k for k in range(11)]
        self.initial_distribution = initial_distribution
        self.title = title
        self.output_path = None

    def render(self, env, policy):
        """Compute the Cesaro matrices, write the HTML file, and return its path.

        ``policy`` may be a policy array, a deterministic action vector, or an
        agent exposing its policy as ``agent.policy``. A mere ``play(state)``
        method is deliberately not treated as a policy: it samples actions and
        does not in general expose their conditional distribution.
        """
        P_pi = policy_transition_matrix(env, policy)
        matrices = cesaro_averages(P_pi, self.horizons)
        mu = self.initial_distribution
        if mu is None:
            mu = getattr(env, "isd", None)
        distributions = None
        if mu is not None:
            distributions = occupancy_distributions(mu, matrices)

        model = self._model(env, matrices, distributions)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filename = self.filename if self.filename.lower().endswith(".html") else self.filename + ".html"
        self.output_path = self.output_dir / filename
        self.output_path.write_text(self._html(model), encoding="utf-8")
        return self.output_path

    def _model(self, env, matrices, distributions):
        nS = int(env.nS)
        name = self.title or getattr(env, "displayname", None) or getattr(env, "name", None) or env.__class__.__name__
        matrix_data = {str(h): np.asarray(C).tolist() for h, C in matrices.items()}
        dist_data = None if distributions is None else {str(h): np.asarray(d).tolist() for h, d in distributions.items()}

        grid = None
        if all(hasattr(env, attr) for attr in ("sizeX", "sizeY", "maze")):
            if hasattr(env, "mapping") and hasattr(env, "from_s"):
                # GridWorld's mapping converts its compact state index to the
                # flattened cell index expected by from_s().
                cells = [list(map(int, env.from_s(int(env.mapping[s])))) for s in range(nS)]
            elif hasattr(env, "from_s"):
                cells = [list(map(int, env.from_s(s))) for s in range(nS)]
            else:
                cells = [[s // int(env.sizeY), s % int(env.sizeY)] for s in range(nS)]
            grid = {
                "sizeX": int(env.sizeX), "sizeY": int(env.sizeY),
                "maze": np.asarray(env.maze, dtype=float).tolist(),
                "cells": cells,
                "goals": [int(s) for s in getattr(env, "goalstates", [])],
            }
        return {"name": str(name), "nS": nS, "horizons": list(matrices),
                "matrices": matrix_data, "distributions": dist_data, "grid": grid}

    @staticmethod
    def _html(model):
        data = json.dumps(model, ensure_ascii=False, separators=(",", ":"))
        title = html.escape(model["name"])
        return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — Cesàro occupancy</title>
<style>
:root{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:#202733;background:#f4f6f9}}
*{{box-sizing:border-box}}body{{margin:0}}header{{background:#fff;border-bottom:1px solid #dce1e8;padding:18px 24px}}
h1{{font-size:20px;margin:0 0 4px}}.muted{{color:#697586;font-size:13px}}main{{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:16px;padding:16px;max-width:1600px;margin:auto}}
.panel{{background:#fff;border:1px solid #dce1e8;border-radius:10px;padding:14px;min-width:0}}aside .panel{{margin-bottom:12px}}h2{{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:#657184;margin:0 0 12px}}
.controls{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}select,input{{font:inherit}}select{{padding:7px;border:1px solid #ccd3dd;border-radius:6px;background:#fff}}input[type=range]{{width:100%}}#canvas{{width:100%;height:auto;display:block;image-rendering:pixelated}}#grid{{width:100%;height:auto;display:block}}.legend{{display:flex;justify-content:space-between;font-size:12px;color:#667085;margin-top:8px}}
.metric{{font-size:13px;line-height:1.55}}.metric strong{{font-variant-numeric:tabular-nums}}.hint{{font-size:12px;color:#687386;line-height:1.5}}button{{padding:7px 10px;border:1px solid #ccd3dd;border-radius:6px;background:#fff;cursor:pointer}}
@media(max-width:850px){{main{{grid-template-columns:1fr}}}}
</style></head><body><header><h1>{title}</h1><div class="muted">Policy-induced Cesàro averages · {model['nS']} states · standalone visualization</div></header>
<main><section class="panel"><div class="controls"><label for="view">View</label><select id="view"><option value="matrix">Cesàro matrix</option><option value="distribution">Occupancy distribution</option><option value="grid" {'disabled' if model['grid'] is None or model['distributions'] is None else ''}>GridWorld occupancy map</option></select><span style="flex:1"></span><label for="horizon">Horizon</label><strong id="hlabel"></strong></div>
<input id="horizon" type="range" min="0" max="{len(model['horizons'])-1}" value="0" step="1">
<canvas id="canvas" width="900" height="760"></canvas><svg id="grid" viewBox="0 0 900 700" style="display:none"></svg>
<div class="legend"><span id="low">0</span><span id="high">1</span></div></section>
<aside><section class="panel"><h2>Selected horizon</h2><div class="metric" id="summary"></div></section><section class="panel"><h2>Interpretation</h2><p class="hint">Matrix entry (i, j) is the probability of being in state j after a time chosen uniformly from 1, …, h, when starting from state i.</p><p class="hint">The occupancy distribution is μ C̄ₕ, where μ is the initial distribution (by default env.isd). Each view uses the same horizon.</p><p class="hint">Rows of every Cesàro matrix sum to one. The plotted matrix is not P to the power h: it is the average of P, P², …, Pʰ.</p></section></aside></main>
<script>
const M={data}, H=M.horizons, $=id=>document.getElementById(id);let selected=0;
const canvas=$('canvas'),ctx=canvas.getContext('2d');
function color(v,max){{let x=max>0?Math.max(0,Math.min(1,v/max)):0;let r=Math.round(247-190*x),g=Math.round(249-105*x),b=Math.round(252-20*x);return `rgb(${{r}},${{g}},${{b}})`}}
function drawMatrix(A){{let n=A.length,margin=n>45?8:35,side=canvas.width-margin*2,cell=side/n;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);let max=Math.max(...A.flat());for(let i=0;i<n;i++)for(let j=0;j<n;j++){{ctx.fillStyle=color(A[i][j],max);ctx.fillRect(margin+j*cell,margin+i*cell,Math.ceil(cell),Math.ceil(cell))}}if(n<=45){{ctx.fillStyle='#344054';ctx.font='11px system-ui';ctx.textAlign='center';for(let j=0;j<n;j++)ctx.fillText(j,margin+(j+.5)*cell,margin-9);ctx.textAlign='right';for(let i=0;i<n;i++)ctx.fillText(i,margin-8,margin+(i+.65)*cell)}}$('low').textContent='0';$('high').textContent=max.toPrecision(4);}}
function drawDistribution(d){{
  const n=d.length, left=66, right=24, top=34, bottom=74;
  const plotW=canvas.width-left-right, plotH=canvas.height-top-bottom;
  const max=d.reduce((m,v)=>Math.max(m,v),0);
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);
  if(!n || !Number.isFinite(max) || max<=0){{drawNoDistribution('The occupancy distribution is empty or invalid.');return;}}
  ctx.font='12px system-ui';ctx.fillStyle='#475467';ctx.textAlign='right';
  for(let k=0;k<=4;k++){{
    const value=max*k/4, y=top+plotH*(1-k/4);
    ctx.strokeStyle='#e7ebf0';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(left+plotW,y);ctx.stroke();
    ctx.fillText(value.toPrecision(3),left-9,y+4);
  }}
  const slot=plotW/n, barW=Math.max(1,slot*.78);
  for(let i=0;i<n;i++){{
    const value=Math.max(0,d[i]), height=plotH*value/max;
    const x=left+i*slot+(slot-barW)/2, y=top+plotH-height;
    ctx.fillStyle=color(value,max);ctx.fillRect(x,y,barW,height);
    if(n<=30 && height>18){{ctx.fillStyle='#263244';ctx.font='11px system-ui';ctx.textAlign='center';ctx.fillText(value.toPrecision(2),x+barW/2,y-5);}}
  }}
  ctx.fillStyle='#475467';ctx.font='12px system-ui';ctx.textAlign='center';
  const stride=n<=60?1:Math.ceil(n/30);
  for(let i=0;i<n;i+=stride)ctx.fillText(String(i),left+(i+.5)*slot,top+plotH+20);
  ctx.fillText('State',left+plotW/2,canvas.height-14);
  ctx.save();ctx.translate(17,top+plotH/2);ctx.rotate(-Math.PI/2);ctx.fillText('Occupancy probability',0,0);ctx.restore();
  $('low').textContent='0';$('high').textContent=max.toPrecision(4);
}}
function drawNoDistribution(message){{
  ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.fillStyle='#475467';ctx.font='16px system-ui';ctx.textAlign='center';ctx.fillText(message,canvas.width/2,canvas.height/2);
  $('low').textContent='';$('high').textContent='';
}}
function drawGrid(d){{const G=M.grid,svg=$('grid'),pad=35,cw=830/G.sizeY,ch=620/G.sizeX,cell=Math.min(cw,ch),ox=(900-cell*G.sizeY)/2,oy=(700-cell*G.sizeX)/2,max=Math.max(...d);svg.innerHTML='';for(let x=0;x<G.sizeX;x++)for(let y=0;y<G.sizeY;y++){{let s=G.cells.findIndex(c=>c[0]===x&&c[1]===y),v=G.maze[x][y],r=document.createElementNS('http://www.w3.org/2000/svg','rect');r.setAttribute('x',ox+y*cell);r.setAttribute('y',oy+x*cell);r.setAttribute('width',cell);r.setAttribute('height',cell);r.setAttribute('stroke','#cbd2dc');r.setAttribute('fill',v<=0?'#252a31':v>=2?'#f4c542':s>=0?color(d[s],max):'#fff');svg.appendChild(r);if(s>=0){{let t=document.createElementNS('http://www.w3.org/2000/svg','text');t.setAttribute('x',ox+(y+.5)*cell);t.setAttribute('y',oy+(x+.5)*cell+4);t.setAttribute('font-size',Math.max(9,Math.min(15,cell*.22)));t.setAttribute('text-anchor','middle');t.setAttribute('fill',d[s]>max*.55?'white':'#263244');t.textContent=d[s].toPrecision(2);svg.appendChild(t)}}}}$('low').textContent='0';$('high').textContent=max.toPrecision(4);}}
function update(){{
  let h=H[selected],A=M.matrices[h],d=M.distributions?M.distributions[h]:null,view=$('view').value;
  $('hlabel').textContent='h = '+h;
  $('summary').innerHTML=`<strong>h = ${{h}}</strong><br>Maximum row-sum error: ${{Math.max(...A.map(r=>Math.abs(r.reduce((a,b)=>a+b,0)-1))).toExponential(2)}}`+(d?`<br>Occupancy mass: ${{d.reduce((a,b)=>a+b,0).toPrecision(8)}}<br>Most occupied state: ${{d.indexOf(d.reduce((a,b)=>Math.max(a,b),-Infinity))}}`:'<br><span style="color:#b54708">No initial distribution was supplied to the renderer.</span>');
  canvas.style.display=(view==='matrix'||view==='distribution'||(view==='grid'&&!d))?'block':'none';
  $('grid').style.display=(view==='grid'&&d)?'block':'none';
  if(view==='matrix')drawMatrix(A);
  else if(view==='distribution'&&d)drawDistribution(d);
  else if(view==='distribution')drawNoDistribution('No occupancy distribution available. Check env.isd or pass initial_distribution.');
  else if(view==='grid'&&d)drawGrid(d);
  else if(view==='grid')drawNoDistribution('GridWorld occupancy requires an initial distribution.');
}}
$('horizon').max=H.length-1;$('horizon').oninput=e=>{{selected=+e.target.value;update()}};$('view').onchange=update;update();
</script></body></html>'''
