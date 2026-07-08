#!/usr/bin/env python
# -*- encoding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import math

# ============================================================
#  Robot Arm Dimensions (cm)
# ============================================================
L_ARM = 10.6    # ID2 -> ID3
L_FORE = 9.0    # ID3 -> ID4
L_CLAW = 17.5   # ID4 -> claw tip

# Joint positions (for visualization - arm in a representative pose)
# ID1 at origin, arm extends in XZ plane
JOINTS = {
    "ID1": np.array([0.0, 0.0, 0.0]),       # Base rotation
    "ID2": np.array([0.0, 0.0, 3.0]),       # Shoulder
    "ID3": np.array([0.0, 0.0, 3.0 + L_ARM]), # Elbow (straight up)
    "ID4": np.array([0.0, 0.0, 3.0 + L_ARM + L_FORE]), # Wrist
    "ID5": np.array([0.0, 0.0, 3.0 + L_ARM + L_FORE]), # Claw rotate (same as ID4)
    "ID6": np.array([0.0, 0.0, 3.0 + L_ARM + L_FORE + L_CLAW]), # Claw tip
}

LINK_SEGMENTS = [
    ("ID1", "ID2", "Base"),
    ("ID2", "ID3", "Upper Arm"),
    ("ID3", "ID4", "Forearm"),
    ("ID4", "ID6", "Claw"),
]

JOINT_COLORS = {
    "ID1": "#e74c3c",
    "ID2": "#e67e22",
    "ID3": "#f1c40f",
    "ID4": "#2ecc71",
    "ID5": "#3498db",
    "ID6": "#9b59b6",
}

JOINT_DESCRIPTIONS = {
    "ID1": "Base Rotation",
    "ID2": "Shoulder",
    "ID3": "Elbow",
    "ID4": "Wrist",
    "ID5": "Claw Rotate",
    "ID6": "Claw Tip",
}


def create_cylinder(p1, p2, radius, segments=24):
    """Create cylinder surface between two 3D points."""
    p1, p2 = np.array(p1), np.array(p2)
    v = p2 - p1
    length = np.linalg.norm(v)
    if length < 1e-8:
        return None, None, None
    v = v / length

    # Find a vector not parallel to v
    if abs(v[2]) < 0.99:
        ref = np.array([0, 0, 1])
    else:
        ref = np.array([1, 0, 0])
    u = np.cross(v, ref)
    u = u / np.linalg.norm(u)
    w = np.cross(v, u)

    theta = np.linspace(0, 2 * np.pi, segments)
    x = np.outer(np.sin(theta), np.ones(2))
    y = np.outer(np.cos(theta), np.ones(2))
    z = np.outer(np.ones(segments), [0, length])

    pts = np.zeros((segments, 2, 3))
    for i in range(segments):
        for j in range(2):
            pts[i, j] = (p1 +
                         u * radius * np.sin(theta[i]) +
                         w * radius * np.cos(theta[i]) +
                         v * z[i, j])
    return pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]


def create_base(radius=3.0, height=1.0, segments=36):
    """Create a flat base cylinder."""
    theta = np.linspace(0, 2 * np.pi, segments)
    x = np.outer(np.sin(theta), np.ones(2))
    y = np.outer(np.cos(theta), np.ones(2))
    z = np.outer(np.ones(segments), [-height / 2, height / 2])
    x = radius * x
    y = radius * y
    return x, y, z


def draw_claw(ax, tip_pos, direction, width=3.0, height=2.0, depth=1.5):
    """Draw a simple claw/gripper at the tip."""
    tip = np.array(tip_pos)
    d = np.array(direction)
    if np.linalg.norm(d) < 1e-8:
        d = np.array([0, 0, 1])
    d = d / np.linalg.norm(d)

    if abs(d[2]) < 0.99:
        right = np.cross(d, [0, 0, 1])
    else:
        right = np.cross(d, [1, 0, 0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, d)

    # Two claw fingers
    offset = width * 0.4
    for side in [-1, 1]:
        p1 = tip - d * height + right * side * offset
        p2 = tip + right * side * offset
        p3 = tip + right * side * offset + up * depth * 0.3
        p4 = tip - d * height + right * side * offset + up * depth * 0.3
        verts = [np.array([p1, p2, p3, p4])]
        claw = Poly3DCollection(verts,
                                facecolors="#95a5a6",
                                edgecolors="#7f8c8d",
                                alpha=0.9,
                                linewidths=0.5)
        ax.add_collection3d(claw)


def main():
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("#f8f9fa")

    # --- Draw base ---
    bx, by, bz = create_base(radius=3.0, height=1.2)
    ax.plot_surface(bx, by, bz,
                    color="#bdc3c7",
                    alpha=0.8,
                    edgecolor="#95a5a6",
                    linewidth=0.3)

    # --- Draw arm segments as cylinders ---
    cyl_radius = 0.5
    for start_key, end_key, label in LINK_SEGMENTS:
        if start_key not in JOINTS or end_key not in JOINTS:
            continue
        p1 = JOINTS[start_key]
        p2 = JOINTS[end_key]
        cx, cy, cz = create_cylinder(p1, p2, cyl_radius)
        if cx is not None:
            ax.plot_surface(cx, cy, cz,
                            color="#34495e",
                            alpha=0.85,
                            edgecolor="#2c3e50",
                            linewidth=0.3)

    # --- Draw joints as spheres (approximated as small markers) ---
    for jid, pos in JOINTS.items():
        ax.scatter(*pos,
                   s=200,
                   c=JOINT_COLORS.get(jid, "#e74c3c"),
                   edgecolors="#2c3e50",
                   linewidths=1.5,
                   zorder=10,
                   alpha=0.95)

    # --- Draw claw at tip ---
    tip_pos = JOINTS["ID6"]
    claw_dir = JOINTS["ID6"] - JOINTS["ID4"]
    draw_claw(ax, tip_pos, claw_dir)

    # --- Labels ---
    offset_right = np.array([1.2, 0, 0])
    offset_left = np.array([-1.5, 0, 0])
    offset_up = np.array([0, 0, 1.0])

    for jid, pos in JOINTS.items():
        desc = JOINT_DESCRIPTIONS.get(jid, jid)
        label = "%s (%s)" % (desc, jid)
        off = offset_right if jid in ["ID1", "ID5", "ID6"] else offset_left
        ax.text(*(pos + off + offset_up * 0.5),
                label,
                fontsize=9,
                fontweight="bold",
                color="#2c3e50",
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="white",
                          edgecolor="#bdc3c7",
                          alpha=0.85))

    # --- Dimension lines ---
    dim_pairs = [
        ("ID2", "ID3", "10.6 cm", 1.5),
        ("ID3", "ID4", "9.0 cm", 1.5),
        ("ID4", "ID6", "17.5 cm", 1.5),
    ]
    for start_key, end_key, dim_text, h_offset in dim_pairs:
        p1 = JOINTS[start_key]
        p2 = JOINTS[end_key]
        mid = (p1 + p2) / 2
        off = np.array([h_offset, 0, 0.3])
        # Line parallel to segment
        ax.plot([p1[0] + off[0], p2[0] + off[0]],
                [p1[1] + off[1], p2[1] + off[1]],
                [p1[2] + off[2], p2[2] + off[2]],
                color="#e74c3c",
                linewidth=1.5,
                linestyle="--",
                alpha=0.7)
        ax.text(*(mid + off + np.array([0, 0, 0.8])),
                dim_text,
                fontsize=10,
                fontweight="bold",
                color="#e74c3c",
                ha="center")

    # --- Axis labels and limits ---
    all_pts = np.array(list(JOINTS.values()))
    max_range = np.max(np.abs(all_pts)) + 5
    ax.set_xlim(-max_range, max_range)
    ax.set_ylim(-max_range, max_range)
    ax.set_zlim(-1, max_range + 2)

    ax.set_xlabel("X (cm)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Y (cm)", fontsize=11, fontweight="bold")
    ax.set_zlabel("Z (cm)", fontsize=11, fontweight="bold")

    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#bdc3c7")
    ax.yaxis.pane.set_edgecolor("#bdc3c7")
    ax.zaxis.pane.set_edgecolor("#bdc3c7")

    # --- Legend ---
    legend_elements = []
    for jid, color in JOINT_COLORS.items():
        desc = JOINT_DESCRIPTIONS.get(jid, jid)
        legend_elements.append(
            plt.Line2D([0], [0],
                       marker="o",
                       color="w",
                       markerfacecolor=color,
                       markersize=8,
                       label="%s (%s)" % (desc, jid)))
    ax.legend(handles=legend_elements,
              loc="upper left",
              fontsize=9,
              framealpha=0.9,
              edgecolor="#bdc3c7")

    # --- Title ---
    ax.set_title("STS3020 6-DOF Robotic Arm 3D Model\n"
                 "Base Rotation | 3-joint Torso | Claw Rotate + Grip",
                 fontsize=14,
                 fontweight="bold",
                 pad=20,
                 color="#2c3e50")

    # --- Info box ---
    info_text = ("Arm Configuration:\n"
                 "  ID1: Base Rotation\n"
                 "  ID2-ID4: 3-Joint Torso\n"
                 "  ID5: Claw Rotation\n"
                 "  ID6: Claw Open/Close\n\n"
                 "Link Lengths:\n"
                 "  Upper Arm:  10.6 cm\n"
                 "  Forearm:     9.0 cm\n"
                 "  Claw:       17.5 cm")
    ax.text2D(0.02, 0.98,
              info_text,
              transform=ax.transAxes,
              fontsize=8,
              verticalalignment="top",
              bbox=dict(boxstyle="round,pad=0.5",
                        facecolor="white",
                        edgecolor="#bdc3c7",
                        alpha=0.9))

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
