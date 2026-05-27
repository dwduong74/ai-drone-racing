"""3D interactive track visualizer using Plotly (drag to rotate in browser)."""
import sys
sys.path.insert(0, '/home/dwduong74/drone_context/gym-pybullet-drones')

import numpy as np
import plotly.graph_objects as go
from gym_pybullet_drones.envs.AIGPRaceAviary import TRACK_AIGP

GATE_SIZE = 1.5   # m
FRAME_W   = 0.12

gates = TRACK_AIGP
n = len(gates)

fig = go.Figure()

# ── Helper: gate corners ───────────────────────────────────────────────────────
def gate_corners(cx, cy, cz, yaw, size=GATE_SIZE):
    h = size / 2
    right = np.array([-np.sin(yaw), np.cos(yaw), 0])
    up    = np.array([0, 0, 1])
    c     = np.array([cx, cy, cz])
    tl = c - right*h + up*h
    tr = c + right*h + up*h
    br = c + right*h - up*h
    bl = c - right*h - up*h
    return np.array([tl, tr, br, bl, tl])   # closed loop


def add_gate(fig, cx, cy, cz, yaw, color='#7722ff', size=GATE_SIZE, label='', width=4):
    """Add gate as a square outline."""
    c = gate_corners(cx, cy, cz, yaw, size)
    fig.add_trace(go.Scatter3d(
        x=c[:,0], y=c[:,1], z=c[:,2],
        mode='lines',
        line=dict(color=color, width=width),
        name=label, showlegend=bool(label),
        hovertemplate=f'<b>{label}</b><br>x={cx:.1f} y={cy:.1f} z={cz:.1f}m<extra></extra>'
    ))
    # Frame bars (outer)
    c2 = gate_corners(cx, cy, cz, yaw, size + FRAME_W*2)
    fig.add_trace(go.Scatter3d(
        x=c2[:,0], y=c2[:,1], z=c2[:,2],
        mode='lines',
        line=dict(color=color, width=2),
        showlegend=False,
    ))
    if label:
        fig.add_trace(go.Scatter3d(
            x=[cx], y=[cy], z=[cz + size/2 + 0.25],
            mode='text',
            text=[label],
            textfont=dict(color='white', size=11),
            showlegend=False,
        ))


def add_double_gate(fig, cx, cy, yaw, z_lo, z_hi, label=''):
    """
    One tall frame structure with two square openings stacked vertically —
    exactly like the A2RL Split S / Ladder gates in the competition photo.
    """
    h     = GATE_SIZE / 2
    fw    = FRAME_W
    right = np.array([-np.sin(yaw), np.cos(yaw)])

    # ── Outer tall frame (single rectangle enclosing both openings) ──
    #   left/right uprights run from floor to top
    z_bot = z_lo - h - fw
    z_top = z_hi + h + fw
    half_w = h + fw

    for side in [-1, 1]:
        px = cx + side * right[0] * half_w
        py = cy + side * right[1] * half_w
        fig.add_trace(go.Scatter3d(
            x=[px, px], y=[py, py], z=[z_bot, z_top],
            mode='lines', line=dict(color='#aa44ff', width=6),
            showlegend=False,
        ))

    # Top bar
    def _bar(z, w=None, color='#aa44ff', width=5):
        ww = half_w if w is None else w
        fig.add_trace(go.Scatter3d(
            x=[cx - right[0]*ww, cx + right[0]*ww],
            y=[cy - right[1]*ww, cy + right[1]*ww],
            z=[z, z],
            mode='lines', line=dict(color=color, width=width),
            showlegend=False,
        ))

    _bar(z_top)                           # top bar
    _bar(z_bot)                           # bottom bar
    _bar((z_lo + z_hi) / 2, color='white', width=4)  # middle divider

    # ── Inner openings — lower ──
    c_lo = gate_corners(cx, cy, z_lo, yaw)
    fig.add_trace(go.Scatter3d(
        x=c_lo[:,0], y=c_lo[:,1], z=c_lo[:,2],
        mode='lines', line=dict(color='#ccaaff', width=3),
        showlegend=False,
    ))

    # ── Inner openings — upper ──
    c_hi = gate_corners(cx, cy, z_hi, yaw)
    fig.add_trace(go.Scatter3d(
        x=c_hi[:,0], y=c_hi[:,1], z=c_hi[:,2],
        mode='lines', line=dict(color='#ffffff', width=3),
        showlegend=False,
    ))

    if label:
        fig.add_trace(go.Scatter3d(
            x=[cx], y=[cy], z=[z_top + 0.25],
            mode='text', text=[f'<b>{label}</b>'],
            textfont=dict(color='cyan', size=12),
            showlegend=False,
        ))


# ── Flight path ────────────────────────────────────────────────────────────────
xs = np.append(gates[:,0], gates[0,0])
ys = np.append(gates[:,1], gates[0,1])
zs = np.append(gates[:,2], gates[0,2])
fig.add_trace(go.Scatter3d(
    x=xs, y=ys, z=zs,
    mode='lines',
    line=dict(color='red', width=3, dash='dot'),
    name='Flight path',
))

# ── Direction arrow through each gate ─────────────────────────────────────────
def add_arrow(fig, cx, cy, cz, yaw, color='#00ffcc', length=1.2):
    """Draw an arrow showing the fly-through direction of a gate."""
    # Arrow goes along the gate's normal (cos yaw, sin yaw)
    dx, dy = np.cos(yaw) * length, np.sin(yaw) * length
    # Shaft
    fig.add_trace(go.Scatter3d(
        x=[cx - dx*0.4, cx + dx*0.6],
        y=[cy - dy*0.4, cy + dy*0.6],
        z=[cz, cz],
        mode='lines',
        line=dict(color=color, width=4),
        showlegend=False,
    ))
    # Arrowhead (cone approximated by 3 lines)
    head_len = length * 0.25
    head_ang = np.radians(25)
    for angle in [np.pi - head_ang, np.pi + head_ang]:
        hx = np.cos(yaw + angle) * head_len
        hy = np.sin(yaw + angle) * head_len
        tip_x = cx + dx * 0.6
        tip_y = cy + dy * 0.6
        fig.add_trace(go.Scatter3d(
            x=[tip_x, tip_x + hx],
            y=[tip_y, tip_y + hy],
            z=[cz, cz],
            mode='lines',
            line=dict(color=color, width=4),
            showlegend=False,
        ))


# ── Gates ──────────────────────────────────────────────────────────────────────
LABELS = ['G1','G2','G3','G4','G5','G6','','','G9','G10','','']
SKIP = {7, 11}   # drawn as part of double gate

for i, g in enumerate(gates):
    cx, cy, cz, yaw = g
    if i in SKIP:
        continue
    if i == 6:   # Split S double gate
        z_lo = min(gates[6,2], gates[7,2])
        z_hi = max(gates[6,2], gates[7,2])
        add_double_gate(fig, cx, cy, yaw, z_lo, z_hi, label='Split S (G7+G8)')
        add_arrow(fig, cx, cy, z_lo, yaw, color='#00ffcc')
        add_arrow(fig, cx, cy, z_hi, yaw, color='#00ffcc')
    elif i == 10:  # Ladder double gate
        z_lo = min(gates[10,2], gates[11,2])
        z_hi = max(gates[10,2], gates[11,2])
        add_double_gate(fig, cx, cy, yaw, z_lo, z_hi, label='Ladder (G11+G12)')
        add_arrow(fig, cx, cy, z_lo, yaw, color='#00ffcc')
        add_arrow(fig, cx, cy, z_hi, yaw, color='#00ffcc')
    else:
        add_gate(fig, cx, cy, cz, yaw, label=LABELS[i] or f'G{i+1}')
        add_arrow(fig, cx, cy, cz, yaw)

# ── START marker — 2m behind Gate 1 facing it ─────────────────────────────────
g1 = gates[0]
yaw0 = g1[3]
sx = g1[0] - np.cos(yaw0) * 2.0
sy = g1[1] - np.sin(yaw0) * 2.0
sz = g1[2]
fig.add_trace(go.Scatter3d(
    x=[sx], y=[sy], z=[sz],
    mode='markers+text',
    marker=dict(color='yellow', size=10, symbol='square'),
    text=['START'], textposition='top center',
    textfont=dict(color='yellow', size=12),
    name='START',
))
# Arrow from START toward G1
fig.add_trace(go.Scatter3d(
    x=[sx, g1[0]], y=[sy, g1[1]], z=[sz, sz],
    mode='lines',
    line=dict(color='yellow', width=3, dash='dot'),
    showlegend=False,
))

# ── Drone marker at gate 0 ─────────────────────────────────────────────────────
fig.add_trace(go.Scatter3d(
    x=[gates[0,0]], y=[gates[0,1]], z=[gates[0,2]],
    mode='markers',
    marker=dict(color='lime', size=7, symbol='diamond'),
    name='Drone start',
))

# ── Floor grid ─────────────────────────────────────────────────────────────────
for x in np.linspace(-11, 10, 8):
    fig.add_trace(go.Scatter3d(
        x=[x, x], y=[-5, 16], z=[0, 0],
        mode='lines', line=dict(color='#222233', width=1),
        showlegend=False,
    ))
for y in np.linspace(-5, 16, 8):
    fig.add_trace(go.Scatter3d(
        x=[-11, 10], y=[y, y], z=[0, 0],
        mode='lines', line=dict(color='#222233', width=1),
        showlegend=False,
    ))

# ── Layout ─────────────────────────────────────────────────────────────────────
fig.update_layout(
    title=dict(text='AIGP Race Track — 3D Interactive (drag to rotate)',
               font=dict(color='white', size=16)),
    paper_bgcolor='#080810',
    plot_bgcolor='#080810',
    scene=dict(
        xaxis=dict(title='X (m)', backgroundcolor='#080810',
                   gridcolor='#222', color='#aaa'),
        yaxis=dict(title='Y (m)', backgroundcolor='#080810',
                   gridcolor='#222', color='#aaa'),
        zaxis=dict(title='Z (m)', backgroundcolor='#080810',
                   gridcolor='#222', color='#aaa', range=[0, 2.8]),
        bgcolor='#080810',
        camera=dict(eye=dict(x=1.5, y=-1.8, z=1.2)),
        aspectmode='data',
    ),
    legend=dict(font=dict(color='white'), bgcolor='#111122'),
    margin=dict(l=0, r=0, t=40, b=0),
)

out = '/tmp/track_3d.html'
fig.write_html(out, auto_open=False)
print(f'Saved: {out}')
print('Open in browser: firefox /tmp/track_3d.html')

# Also save static PNG
try:
    fig.write_image('/tmp/track_3d.png', width=1400, height=900, scale=1.5)
    print('PNG: /tmp/track_3d.png')
except Exception as e:
    print(f'PNG skipped: {e}')
