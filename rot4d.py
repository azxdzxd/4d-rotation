import itertools, sys
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox
import numpy as np


def qm(a, b):
  w1, x1, y1, z1 = a
  w2, x2, y2, z2 = b
  return np.array((
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ))


def qc(q):
  w, x, y, z = q
  return np.array((w, -x, -y, -z))


vt = list(itertools.product((-1.0, 1.0), repeat=4))
vi = {v: i for i, v in enumerate(vt)}
verts = np.array(vt)
edges = [
    (i, j)
    for i in range(16)
    for j in range(i + 1, 16)
    if np.sum(np.abs(verts[i] - verts[j])) == 2
]
faces = [
    tuple(
        vi[
            tuple(
                s1 if k == a else s2 if k == b else u if k == c else v
                for k in range(4)
            )
        ]
        for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    )
    for (a, b), (c, d) in (
        ((i, j), tuple(k for k in range(4) if k not in (i, j)))
        for i, j in itertools.combinations(range(4), 2)
    )
    for s1, s2 in itertools.product((-1.0, 1.0), repeat=2)
]

BASIS = dict(zip('wxyz', np.eye(4) * 2.1))
AXES = {
    k: (
        tuple(s * (j == i) for j in range(3)),
        t,
        tuple(c for c in 'wxyz' if c not in k) if '.' not in k else (),
    )
    for i, a in enumerate('xyz')
    for k, s, t in (
        (('yz', 'zx', 'xy')[i], 1, 1),
        (('zy', 'xz', 'yx')[i], -1, 1),
        (f'{a}w', -1, -1),
        (f'w{a}', 1, -1),
        (f'p.{a}', 1, 0),
        (f'q.{a}', 1, 2),
    )
}
P_XYZ = np.array(
    (np.cos(np.deg2rad((90, 210, 330))), np.sin(np.deg2rad((90, 210, 330))))
)
P_OCT = np.array(
    (np.cos(np.deg2rad((0, 45, 90, 135))), np.sin(np.deg2rad((0, 45, 90, 135))))
)


def proj(p4, m):
  w, xyz = p4[:, 0], p4[:, 1:]
  if m == 'persp':
    return (xyz @ P_XYZ.T) * (4.0 / (4.0 - w))[:, None]
  if m == 'oct':
    return (p4 @ P_OCT.T) * 0.85
  if m == 'stereo':
    return ((xyz / 2.0) @ P_XYZ.T) * (1.6 / (1.5 - w / 2.0))[:, None]
  return xyz @ P_XYZ.T


fig = plt.figure(figsize=(7, 7))
ax = fig.add_axes((0.05, 0.13, 0.9, 0.8))
ax.set(xlim=(-2.6, 2.6), ylim=(-2.6, 2.6), aspect='equal')
ax.axis('off')
poly = PolyCollection([], alpha=0.12, edgecolors='none', zorder=1)
ax.add_collection(poly)
lines = [
    next(iter(ax.plot((), (), lw=2.2, solid_capstyle='round'))) for _ in edges
]
flines = [
    next(iter(ax.plot((), (), '--', lw=1.5, alpha=0.85, zorder=20)))
    for _ in range(2)
]
ftexts = [
    ax.text(0, 0, '', fontsize=9, fontweight='bold', ha='center', zorder=21)
    for _ in range(2)
]
title = ax.set_title('', fontsize=10)
HELP = (
    '[ 4D Simulator ]\nRot : <ax> <deg> [spd]\nTour: tour [spd]\nFile: run'
    ' <file>\nAxis: setaxis | resetaxis\nProj: proj persp|ortho|oct|stereo\nView:'
    ' lw <n> | alpha <0~1>\n      dark | light\nCtrl: stop | reset | help'
)
hbox = ax.text(
    0.5,
    0.5,
    HELP,
    transform=ax.transAxes,
    fontsize=8.5,
    family='monospace',
    ha='center',
    va='center',
    zorder=50,
    visible=False,
    bbox=dict(boxstyle='round,pad=0.8', alpha=0.94),
)
ax_cmd = fig.add_axes((0.25, 0.04, 0.65, 0.05))
cmd = TextBox(ax_cmd, 'Cmd (help / run file) > ')

ID = np.array((1.0, 0.0, 0.0, 0.0))
st = {
    'proj': 'persp',
    'p': ID.copy(),
    'q': ID.copy(),
    'rp': ID.copy(),
    'rq': ID.copy(),
    'cax': False,
    'anim': None,
    'ql': [],
    'loop': None,
    'fix': (),
    'dark': True,
    'lw': 2.2,
}


def theme(dark):
  st['dark'] = dark
  bg, box, fg, lc, sc = (
      ('#12141c', '#1e222f', '#e6e8f0', '#4da6ff', '#07080c')
      if dark
      else ('#ffffff', '#f4f4f4', '#111111', 'royalblue', '#ffffff')
  )
  fig.patch.set_facecolor(bg)
  ax.set_facecolor(bg)
  title.set_color(fg)
  poly.set_facecolor(lc)
  lw = st['lw']
  fx = [pe.withStroke(linewidth=lw + 1.6, foreground=sc)] if lw > 0 else []
  for l in lines:
    l.set_color(lc)
    l.set_linewidth(lw)
    l.set_path_effects(fx)
  for fl, ft, fc in zip(
      flines,
      ftexts,
      ('#ff6b8b', '#51cf66') if dark else ('#d6336c', '#2b8a3e'),
  ):
    fl.set_color(fc)
    ft.set_color(fc)
  hbox.set_color(fg)
  hbox.get_bbox_patch().set_facecolor(box)
  hbox.get_bbox_patch().set_edgecolor(lc)
  ax_cmd.set_facecolor(box)
  cmd.color = box
  cmd.label.set_color(fg)
  cmd.text_disp.set_color(fg)
  cmd.cursor.set_color(fg)
  fig.canvas.draw_idle()


def apply_pq(p, q):
  p, q = p / np.linalg.norm(p), q / np.linalg.norm(q)
  st['p'], st['q'] = p, q
  r4 = np.array([qm(qm(p, v), qc(q)) for v in verts])
  pts = proj(r4, st['proj'])
  zs = r4[:, 1] + r4[:, 2] + r4[:, 3]
  poly.set_verts([
      pts[list(qd)]
      for _, qd in sorted(
          ((sum(zs[i] for i in qd), qd) for qd in faces), key=lambda x: x
      )
  ])
  for l, (i, j) in zip(lines, edges):
    l.set_data((pts[i, 0], pts[j, 0]), (pts[i, 1], pts[j, 1]))
    l.set_zorder(10.0 + 0.5 * (zs[i] + zs[j]))
  rp, rq = st['rp'], st['rq']
  for idx in range(2):
    vis = idx < len(st['fix'])
    flines[idx].set_visible(vis)
    ftexts[idx].set_visible(vis)
    if vis:
      nm = st['fix'][idx]
      b = BASIS[nm]
      (x0, y0), (x1, y1) = proj(
          np.array([qm(qm(rp, -b), qc(rq)), qm(qm(rp, b), qc(rq))]), st['proj']
      )
      flines[idx].set_data((x0, x1), (y0, y1))
      ftexts[idx].set_position((x1 * 1.12, y1 * 1.12))
      ftexts[idx].set_text(f"Fixed:{nm.upper()}{'\'' if st['cax'] else ''}")
  pw, px, py, pz = p
  qw, qx, qy, qz = q
  tag = ' | Axis:Custom' if st['cax'] else ''
  title.set_text(
      f"[{st['proj']}{tag}] p=({pw:.2f},{px:.2f},{py:.2f},{pz:.2f})"
      f' q=({qw:.2f},{qx:.2f},{qy:.2f},{qz:.2f})'
  )
  fig.canvas.draw_idle()


def exec_now(tok):
  f, *r = tok
  if not r:
    if f in ('help', '?'):
      hbox.set_visible(not hbox.get_visible())
      fig.canvas.draw_idle()
    elif f in ('dark', 'light'):
      theme(f == 'dark')
    elif f == 'setaxis':
      st.update(rp=st['p'].copy(), rq=st['q'].copy(), cax=True)
      apply_pq(st['p'], st['q'])
    elif f == 'resetaxis':
      st.update(rp=ID.copy(), rq=ID.copy(), cax=False)
      apply_pq(st['p'], st['q'])
    elif f == 'reset':
      st.update(fix=(), rp=ID.copy(), rq=ID.copy(), cax=False)
      apply_pq(ID.copy(), ID.copy())
  elif len(r) == 1 and f in ('proj', 'alpha', 'lw'):
    v = next(iter(r))
    if f == 'proj' and v in ('persp', 'ortho', 'oct', 'stereo'):
      st['proj'] = v
      apply_pq(st['p'], st['q'])
    elif f == 'alpha':
      poly.set_alpha(float(np.clip(float(v), 0.0, 1.0)))
      apply_pq(st['p'], st['q'])
    elif f == 'lw':
      st['lw'] = float(np.clip(float(v), 0.0, 15.0))
      theme(st['dark'])


def next_q():
  while st['ql']:
    it = st['ql'].pop(0)
    if next(iter(it)) == 'cmd':
      _, t = it
      exec_now(t)
      continue
    _, tgt, deg, spd = it
    av, k, fix = AXES[tgt]
    st.update(
        fix=fix,
        anim={
            'p0': st['p'].copy(),
            'q0': st['q'].copy(),
            'ax': av,
            'k': k,
            't': deg,
            'd': 0.0,
            's': spd,
        },
    )
    return
  if st['loop']:
    st['ql'] = [
        ('rot', pl, 90.0, st['loop'])
        for pl in ('xy', 'yz', 'zx', 'xw', 'yw', 'zw')
    ]
    next_q()


def load_scr(path):
  try:
    with open(path, encoding='utf-8') as fp:
      ls = fp.readlines()
  except OSError as e:
    title.set_text(f'Err: {e}')
    return fig.canvas.draw_idle()
  st['ql'].clear()
  st.update(anim=None, loop=None)
  for raw in ls:
    ln, _, _ = raw.partition('#')
    ln = ln.strip().lower()
    if not ln:
      continue
    tok = ln.split()
    f, *r = tok
    if f in ('tour', 'all90') and len(r) <= 1:
      st['loop'] = abs(float(next(iter(r)))) if r else 90.0
      break
    elif len(r) in (1, 2) and f in AXES:
      ds, *sr = r
      st['ql'].append(
          ('rot', f, float(ds), abs(float(next(iter(sr)))) if sr else 60.0)
      )
    else:
      st['ql'].append(('cmd', tok))
  next_q()


def on_cmd(txt):
  raw = txt.strip()
  cmd.set_val('')
  if not raw:
    return
  pts = raw.split(maxsplit=1)
  if next(iter(pts)).lower() in ('run', 'load', 'script') and len(pts) == 2:
    _, fp = pts
    return load_scr(fp.strip('"\''))
  tok = raw.lower().split()
  f, *r = tok
  if not r and f == 'stop':
    st['ql'].clear()
    return st.update(anim=None, loop=None)
  if not r and f == 'reset':
    st['ql'].clear()
    st.update(anim=None, loop=None)
    return exec_now(tok)
  if f in ('tour', 'all90') and len(r) <= 1:
    st['ql'].clear()
    st.update(anim=None, loop=abs(float(next(iter(r)))) if r else 90.0)
    return next_q()
  if len(r) in (1, 2) and f in AXES:
    ds, *sr = r
    st['loop'] = None
    st['ql'] = [
        ('rot', f, float(ds), abs(float(next(iter(sr)))) if sr else 60.0)
    ]
    return next_q()
  exec_now(tok)


def step(_):
  a = st['anim']
  if not a:
    return
  rem = abs(a['t']) - abs(a['d'])
  done = a['s'] * 0.03 >= rem
  a['d'] = a['t'] if done else a['d'] + np.sign(a['t']) * a['s'] * 0.03
  rad = np.deg2rad(a['d']) / 2.0
  dq = np.array((np.cos(rad), *(np.array(a['ax']) * np.sin(rad))))
  rp, rq = st['rp'], st['rq']
  dp, dq1, dq2 = (
      qm(qm(rp, dq), qc(rp)),
      qm(qm(rq, dq), qc(rq)),
      qm(qm(rq, qc(dq)), qc(rq)),
  )
  p = qm(dp, a['p0']) if a['k'] in (-1, 0, 1) else a['p0']
  q = (
      qm(dq1, a['q0'])
      if a['k'] in (1, 2)
      else (qm(dq2, a['q0']) if a['k'] == -1 else a['q0'])
  )
  apply_pq(p, q)
  if done:
    st['anim'] = None
    next_q()


cmd.on_submit(on_cmd)
ani = FuncAnimation(fig, step, interval=30, cache_frame_data=False)
theme(True)
apply_pq(st['p'], st['q'])
if len(sys.argv) > 1:
  _, cp, *_ = sys.argv
  load_scr(cp)
plt.show()

