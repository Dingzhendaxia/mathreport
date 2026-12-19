"""exp1_verify.py - 试验一：示意图（图 1–2）、解析解收敛阶、烟囱网格无关性、求解器性能与假收敛检验（图 3–4）。"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np

from solver import (
    analyze_matrix, assemble_chimney, assemble_rect_laplace, build_chimney_mesh,
    postprocess, richardson, save_csv, solve_cg, solve_gauss_seidel, solve_gepp,
    solve_jacobi, solve_scipy,
)


def setup_plot():
    plt.rcParams.update({
        "font.family": "serif",
        # 宋体排首位以保证 PDF/PNG 中文完整渲染（mathtext 使用 STIX 期刊数学字体）
        "font.serif": ["STSong", "SimSun", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.titlepad": 7.0,
        "axes.labelsize": 9.5,
        "axes.labelpad": 5.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.70,
        "ytick.major.width": 0.70,
        "xtick.minor.width": 0.50,
        "ytick.minor.width": 0.50,
        "xtick.major.size": 3.6,
        "ytick.major.size": 3.6,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#222222",
        "grid.color": "#D0D7DE",
        "grid.linestyle": ":",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.75,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "legend.labelspacing": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig, fig_dir, stem):
    for ax in fig.axes:
        ax.tick_params(axis="both", which="both", colors="#222222", labelcolor="#111111")
        for label in (ax.title, ax.xaxis.label, ax.yaxis.label,
                      ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()):
            label.set_color("#111111")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def draw_fig1(fig_dir):
    """绘制图 1：方形烟囱横截面几何模型与 1/4 对称计算域（纯黑白工程制图风）。"""
    setup_plot()
    BLACK = "#000000"
    plt.rcParams["hatch.linewidth"] = 0.40

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.9))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.20, wspace=0.24)

    # (a) 全截面结构与对称轴
    ax1.add_patch(Rectangle((-0.60, -0.60), 1.20, 1.20, facecolor="white", edgecolor=BLACK, lw=1.35, zorder=2))
    ax1.add_patch(Polygon(
        [(0, 0.40), (0, 0.60), (0.60, 0.60), (0.60, 0), (0.40, 0), (0.40, 0.40)],
        closed=True, facecolor="white", edgecolor=BLACK, hatch="///", lw=0.40, zorder=3
    ))
    ax1.add_patch(Rectangle((-0.60, -0.60), 1.20, 1.20, facecolor="none", edgecolor=BLACK, lw=1.2, zorder=5))
    ax1.add_patch(Rectangle((-0.40, -0.40), 0.80, 0.80, facecolor="white", edgecolor=BLACK, lw=2.5, zorder=4))
    ax1.plot([0, 0], [0.40, 0.60], color=BLACK, ls="--", lw=1.6, zorder=6)
    ax1.plot([0.40, 0.60], [0, 0], color=BLACK, ls="--", lw=1.6, zorder=6)

    ax1.text(0.28, 0.50, "$1/4$ 计算域 $\\Omega$", ha="center", va="center", fontsize=8.1, color=BLACK,
             bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none"), zorder=7)
    ax1.text(-0.30, 0.50, "耐火砖壁 ($k_1$)", ha="center", va="center", fontsize=8.0, color=BLACK, zorder=7)
    ax1.text(0.0, 0.0, "高温含硫烟气\n$T_{\\infty,1},\\; h_1$",
             ha="center", va="center", fontsize=8.8, color=BLACK, zorder=8)
    ax1.text(0.0, -0.72, "室外冷空气：$T_{\\infty,2},\\; h_2$",
             ha="center", va="center", fontsize=8.6, color=BLACK,
             bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none"), zorder=8)

    ax1.set_xlim(-0.82, 0.82)
    ax1.set_ylim(-0.84, 0.80)
    ax1.set_xticks([-0.6, -0.4, 0.0, 0.4, 0.6])
    ax1.set_xticklabels(["$-b$", "$-a$", "$0$", "$a$", "$b$"])
    ax1.set_yticks([-0.6, -0.4, 0.0, 0.4, 0.6])
    ax1.set_yticklabels(["$-b$", "$-a$", "$0$", "$a$", "$b$"])
    ax1.set_aspect("equal")
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$y$")
    ax1.set_title("(a)")
    ax1.grid(True, which="major")
    leg1 = [
        Patch(facecolor="white", edgecolor=BLACK, lw=1.0, label="耐火粘土砖壁 ($k_1$)"),
        Patch(facecolor="white", edgecolor=BLACK, hatch="///", lw=0.9, label="$1/4$ 对称计算域 $\\Omega$"),
        Line2D([0], [0], color=BLACK, lw=1.5, ls="--", label="对称边界"),
    ]
    ax1.legend(handles=leg1, loc="upper center", bbox_to_anchor=(0.5, -0.17),
               ncol=3, fontsize=8.0, frameon=False, columnspacing=1.1, handletextpad=0.5)

    # (b) 1/4 对称 L 型计算域
    ax2.add_patch(Polygon(
        [(0, 0.40), (0, 0.60), (0.60, 0.60), (0.60, 0), (0.40, 0), (0.40, 0.40)],
        closed=True, facecolor="white", edgecolor=BLACK, hatch="///", lw=0.40, zorder=2
    ))
    ax2.add_patch(Rectangle((0, 0), 0.40, 0.40, facecolor="white", edgecolor="none", zorder=1))
    ax2.plot([0, 0.40, 0.40], [0.40, 0.40, 0], color=BLACK, lw=2.5, zorder=5)
    ax2.plot([0, 0.60, 0.60], [0.60, 0.60, 0], color=BLACK, lw=1.2, zorder=5)
    ax2.plot([0, 0], [0.40, 0.60], color=BLACK, lw=1.7, ls="--", zorder=6)
    ax2.plot([0.40, 0.60], [0, 0], color=BLACK, lw=1.7, ls="--", zorder=6)
    ax2.plot([0.40, 0.40, 0.60, 0.60], [0.40, 0.0, 0.60, 0.0],
             "o", color=BLACK, ms=5.4, mfc="white", mew=1.35, zorder=7)

    ax2.text(0.30, 0.50, "耐火砖 ($k_1$)", ha="center", va="center", fontsize=8.6, color=BLACK,
             bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none"), zorder=7)
    ax2.text(0.18, 0.19, "烟气腔\n（非计算域）", ha="center", va="center", fontsize=8.5, color=BLACK)
    ax2.text(0.37, 0.37, "内部角点 $(a,a)$", ha="right", va="top", fontsize=8.2, color=BLACK, zorder=8)
    ax2.text(0.37, 0.02, "内壁中点 $(a,0)$", ha="right", va="bottom", fontsize=8.2, color=BLACK, zorder=8)
    ax2.text(0.60, 0.635, "外部角点 $(b,b)$", ha="center", va="bottom", fontsize=8.2, color=BLACK, zorder=8)
    ax2.text(0.60, -0.04, "外壁中点 $(b,0)$", ha="center", va="top", fontsize=8.2, color=BLACK, zorder=8)

    ax2.set_xlim(-0.06, 0.72)
    ax2.set_ylim(-0.14, 0.74)
    ax2.set_xticks([0.0, 0.4, 0.6])
    ax2.set_xticklabels(["$0$", "$a$", "$b$"])
    ax2.set_yticks([0.0, 0.4, 0.6])
    ax2.set_yticklabels(["$0$", "$a$", "$b$"])
    ax2.set_aspect("equal")
    ax2.set_xlabel("$x$")
    ax2.set_ylabel("$y$")
    ax2.set_title("(b)")
    ax2.grid(True, which="major")
    leg2 = [
        Line2D([0], [0], color=BLACK, lw=2.5, label="$\\Gamma_{\\mathrm{in}}$: 内壁对流 ($h_1, T_{\\infty,1}$)"),
        Line2D([0], [0], color=BLACK, lw=1.2, label="$\\Gamma_{\\mathrm{out}}$: 外壁对流 ($h_2, T_{\\infty,2}$)"),
        Line2D([0], [0], color=BLACK, lw=1.7, ls="--", label="$\\Gamma_{\\mathrm{sym}}$: 对称绝热 ($\\partial T/\\partial n=0$)"),
    ]
    ax2.legend(handles=leg2, loc="upper center", bbox_to_anchor=(0.48, -0.17),
               ncol=2, fontsize=8.0, frameon=False, columnspacing=1.0, handletextpad=0.5)
    save_fig(fig, fig_dir, "fig1_geometry_domain")


def _setup_cv_ax(ax, tag):
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.18, 1.22)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(tag, fontsize=9.8, pad=4, color="#000000")


def draw_fig2(fig_dir):
    """绘制图 2：热平衡法 5 类典型节点控制容积离散示意图（纯黑白工程制图风）。"""
    setup_plot()
    BLACK = "#000000"
    plt.rcParams["hatch.linewidth"] = 0.40

    fig = plt.figure(figsize=(10.2, 4.9))
    gs = gridspec.GridSpec(2, 6, figure=fig, left=0.02, right=0.98, top=0.93, bottom=0.03,
                           wspace=0.18, hspace=0.22)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[0, 4:6])
    ax_d = fig.add_subplot(gs[1, 1:3])
    ax_e = fig.add_subplot(gs[1, 3:5])

    cv_kw = dict(facecolor="white", edgecolor=BLACK, hatch="///", ls="--", lw=1.0, zorder=3)
    cad_dim = dict(arrowstyle="<|-|>,head_length=0.38,head_width=0.14", color=BLACK, lw=0.75, shrinkA=0, shrinkB=0)
    flux_arr = dict(arrowstyle="-|>,head_length=0.38,head_width=0.14", color=BLACK, lw=0.80)
    lbl_bg = dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none")

    # (a) 均质内节点
    _setup_cv_ax(ax_a, "(a)")
    ax_a.add_patch(Rectangle((-0.5, -0.5), 1.0, 1.0, **cv_kw))
    ax_a.plot([-1.0, 1.0], [0, 0], color=BLACK, lw=0.75, zorder=4)
    ax_a.plot([0, 0], [-1.0, 1.0], color=BLACK, lw=0.75, zorder=4)
    ax_a.plot([-1, 1, 0, 0], [0, 0, 1, -1], "o", color=BLACK, mfc="white", mew=1.15, ms=4.8, zorder=5)
    ax_a.plot(0, 0, "o", color=BLACK, ms=5.2, zorder=6)
    ax_a.text(0.10, 0.14, "$P$", fontsize=8.6, color=BLACK, bbox=lbl_bg, zorder=7)
    ax_a.text(1.10, 0, "$E$", va="center", fontsize=8.5, color=BLACK)
    ax_a.text(-1.22, 0, "$W$", va="center", fontsize=8.5, color=BLACK)
    ax_a.text(0.09, 0.98, "$N$", fontsize=8.5, color=BLACK)
    ax_a.text(0.09, -1.04, "$S$", fontsize=8.5, color=BLACK)
    ax_a.annotate("", xy=(0, 0.64), xytext=(0.5, 0.64), arrowprops=cad_dim)
    ax_a.text(0.25, 0.72, "$h/2$", ha="center", fontsize=7.8, color=BLACK)
    ax_a.annotate("", xy=(-0.64, 0), xytext=(-0.64, 0.5), arrowprops=cad_dim)
    ax_a.text(-0.92, 0.25, "$h/2$", va="center", fontsize=7.8, color=BLACK)

    # (b) 对称绝热边界节点
    _setup_cv_ax(ax_b, "(b)")
    ax_b.add_patch(Rectangle((-0.5, 0.0), 1.0, 0.5, **cv_kw))
    ax_b.plot([-1.18, 1.18], [0, 0], color=BLACK, ls="--", lw=1.7, zorder=4)
    ax_b.plot([0, 0], [0, 1.0], color=BLACK, lw=0.75, zorder=4)
    ax_b.plot([-1, 1, 0], [0, 0, 1], "o", color=BLACK, mfc="white", mew=1.15, ms=4.8, zorder=5)
    ax_b.plot(0, 0, "o", color=BLACK, ms=5.2, zorder=6)
    ax_b.text(0.10, 0.14, "$P$", fontsize=8.6, color=BLACK, bbox=lbl_bg, zorder=7)
    ax_b.text(1.08, 0.09, "$E$", fontsize=8.5, color=BLACK)
    ax_b.text(-1.22, 0.09, "$W$", fontsize=8.5, color=BLACK)
    ax_b.text(0.09, 0.98, "$N$", fontsize=8.5, color=BLACK)
    ax_b.text(0.0, -0.42, "$\\partial T/\\partial n = 0$", ha="center", fontsize=8.4, color=BLACK)

    # (c) 平直内壁对流边界节点
    _setup_cv_ax(ax_c, "(c)")
    ax_c.add_patch(Rectangle((0.0, -0.5), 0.5, 1.0, **cv_kw))
    ax_c.plot([0, 0], [-1.08, 1.08], color=BLACK, lw=2.5, zorder=4)
    ax_c.plot([0, 1.0], [0, 0], color=BLACK, lw=0.75, zorder=4)
    ax_c.plot([1, 0, 0], [0, 1, -1], "o", color=BLACK, mfc="white", mew=1.15, ms=4.8, zorder=5)
    ax_c.plot(0, 0, "o", color=BLACK, ms=5.2, zorder=6)
    ax_c.text(0.10, 0.14, "$P$", fontsize=8.6, color=BLACK, bbox=lbl_bg, zorder=7)
    ax_c.text(1.08, 0, "$E$", va="center", fontsize=8.5, color=BLACK)
    ax_c.text(0.09, 0.98, "$N$", fontsize=8.5, color=BLACK)
    ax_c.text(0.09, -1.04, "$S$", fontsize=8.5, color=BLACK)
    for y_arr in [-0.28, 0.0, 0.28]:
        ax_c.annotate("", xy=(-0.06, y_arr), xytext=(-0.54, y_arr), arrowprops=flux_arr)
    ax_c.text(-0.62, 0.62, "$h_1,\\; T_{\\infty,1}$", ha="center", va="center", fontsize=8.3, color=BLACK)

    # (d) 内部角点
    _setup_cv_ax(ax_d, "(d)")
    ax_d.add_patch(Polygon([(-0.5, 0), (-0.5, 0.5), (0.5, 0.5), (0.5, -0.5), (0, -0.5), (0, 0)],
                           closed=True, **cv_kw))
    ax_d.plot([-1.15, 0, 0], [0, 0, -1.08], color=BLACK, lw=2.5, zorder=4)
    ax_d.plot([0, 1.0], [0, 0], color=BLACK, lw=0.75, zorder=4)
    ax_d.plot([0, 0], [0, 1.0], color=BLACK, lw=0.75, zorder=4)
    ax_d.plot([-1, 1, 0, 0], [0, 0, 1, -1], "o", color=BLACK, mfc="white", mew=1.15, ms=4.8, zorder=5)
    ax_d.plot(0, 0, "o", color=BLACK, ms=5.2, zorder=6)
    ax_d.text(0.10, 0.14, "$P$", fontsize=8.6, color=BLACK, bbox=lbl_bg, zorder=7)
    ax_d.text(1.08, 0, "$E$", va="center", fontsize=8.5, color=BLACK)
    ax_d.text(-1.22, 0.09, "$W$", fontsize=8.5, color=BLACK)
    ax_d.text(0.09, 0.98, "$N$", fontsize=8.5, color=BLACK)
    ax_d.text(0.09, -1.04, "$S$", fontsize=8.5, color=BLACK)
    ax_d.annotate("", xy=(-0.36, -0.06), xytext=(-0.36, -0.34), arrowprops=flux_arr)
    ax_d.annotate("", xy=(-0.06, -0.38), xytext=(-0.34, -0.38), arrowprops=flux_arr)
    ax_d.text(-0.68, -0.72, "$h_1,\\; T_{\\infty,1}$", ha="center", va="center", fontsize=8.3, color=BLACK)

    # (e) 外部角点
    _setup_cv_ax(ax_e, "(e)")
    ax_e.add_patch(Rectangle((-0.5, -0.5), 0.5, 0.5, **cv_kw))
    ax_e.plot([-1.15, 0, 0], [0, 0, -1.08], color=BLACK, lw=1.2, zorder=4)
    ax_e.plot([-1, 0], [0, -1], "o", color=BLACK, mfc="white", mew=1.15, ms=4.8, zorder=5)
    ax_e.plot(0, 0, "o", color=BLACK, ms=5.2, zorder=6)
    ax_e.text(0.10, 0.14, "$P$", fontsize=8.6, color=BLACK, zorder=7)
    ax_e.text(-1.22, 0.09, "$W$", fontsize=8.5, color=BLACK)
    ax_e.text(0.09, -1.04, "$S$", fontsize=8.5, color=BLACK)
    ax_e.annotate("", xy=(-0.25, 0.46), xytext=(-0.25, 0.06), arrowprops=flux_arr)
    ax_e.annotate("", xy=(0.46, -0.25), xytext=(0.06, -0.25), arrowprops=flux_arr)
    ax_e.text(0.58, 0.52, "$h_2,\\; T_{\\infty,2}$", ha="center", va="center", fontsize=8.3, color=BLACK)
    save_fig(fig, fig_dir, "fig2_control_volumes")


def run_exp1(data_dir, fig_dir):
    """执行数值验证，输出图 1–4 和五张数据表。"""
    setup_plot()
    draw_fig1(fig_dir)
    draw_fig2(fig_dir)

    smooth_rows = verify_smooth_solution(data_dir)
    grid_rows, extrapolation = check_grid_independence(data_dir)
    comparison = compare_solvers(data_dir, fig_dir)
    draw_fig3(fig_dir, smooth_rows)
    return {
        "smooth": smooth_rows,
        "grid_rows": grid_rows,
        "richardson": extrapolation,
        **comparison,
    }


def verify_smooth_solution(data_dir):
    """用单位方板解析解检验空间收敛阶。"""
    T_ex_fn = lambda x, y: 100.0 + 400.0 * np.sin(np.pi * x) * np.sinh(np.pi * y) / np.sinh(np.pi)
    smooth_rows = []
    for n in [10, 20, 40, 80]:
        A, b, xg, yg = assemble_rect_laplace(n, lambda x, y: float(T_ex_fn(x, y)))
        T_num, _, _, _, _ = solve_cg(A, b, tol=1e-13)
        Xi, Yi = np.meshgrid(xg[1:-1], yg[1:-1])
        err = np.abs(T_num - T_ex_fn(Xi, Yi).ravel())
        smooth_rows.append({
            "n": n, "h": 1.0 / n, "N": (n - 1) ** 2,
            "e_inf": float(np.max(err)), "p_inf": None,
            "e_l2": float(np.sqrt(np.mean(err**2))), "p_l2": None,
        })
    for k in range(1, len(smooth_rows)):
        smooth_rows[k]["p_inf"] = float(np.log2(smooth_rows[k - 1]["e_inf"] / smooth_rows[k]["e_inf"]))
        smooth_rows[k]["p_l2"] = float(np.log2(smooth_rows[k - 1]["e_l2"] / smooth_rows[k]["e_l2"]))
    save_csv(data_dir / "exp1_smooth_convergence.csv", smooth_rows)
    return smooth_rows


def check_grid_independence(data_dir):
    """对四级烟囱网格计算特征量，用最细三级做 Richardson 外推。"""
    grid_rows = []
    for h in [0.04, 0.02, 0.01, 0.005]:
        mesh = build_chimney_mesh(h=h)
        A, b = assemble_chimney(mesh)
        props = analyze_matrix(A)
        T_cg, it_cg, _, res_cg, _ = solve_cg(A, b, tol=1e-12, max_iter=15000)
        T_ref, _, _, _ = solve_scipy(A, b)
        m = postprocess(mesh, T_cg)
        grid_rows.append({
            "h": h, "N": mesh["N"], "nnz": props["nnz"], "half_bw": props["half_bw"],
            "sym_err": props["sym_err"], "cond2": props["cond2"],
            "rho_J": props.get("rho_J", None), "rho_GS": props.get("rho_GS", None),
            "T_in_mid": m["T_in_mid"], "T_in_cor": m["T_in_cor"],
            "T_out_mid": m["T_out_mid"], "T_out_cor": m["T_out_cor"],
            "Q_in_trap": m["Q_in_trap"], "delta_Q_trap": m["delta_Q_trap"],
            "delta_Q_simp": m["delta_Q_simp"], "diag_sym_err": m["diag_sym_err"],
            "diff_vs_scipy": float(np.max(np.abs(T_cg - T_ref))), "cg_iters": it_cg, "rel_res_inf": res_cg,
        })
    p_Tcor, Tcor_ext = richardson(grid_rows[1]["T_in_cor"], grid_rows[2]["T_in_cor"], grid_rows[3]["T_in_cor"])
    p_Q, Q_ext = richardson(grid_rows[1]["Q_in_trap"], grid_rows[2]["Q_in_trap"], grid_rows[3]["Q_in_trap"])
    save_csv(data_dir / "exp1_grid_independence.csv", grid_rows)
    return grid_rows, {
        "p_T_in_cor": p_Tcor, "T_in_cor_ext": Tcor_ext,
        "p_Q": p_Q, "Q_ext": Q_ext,
    }


def compare_solvers(data_dir, fig_dir):
    """比较两种规模的求解器，在 561 个节点上检验停机判据。"""
    mesh_mid = build_chimney_mesh(h=0.02)
    A_mid, b_mid = assemble_chimney(mesh_mid)
    props_561 = analyze_matrix(A_mid)
    idx_cor = mesh_mid["node_to_idx"][(mesh_mid["na"], mesh_mid["na"])]

    x_ref_m, _, dt_ref_m, res_ref_m = solve_scipy(A_mid, b_mid)
    x_gepp_m, _, dt_gepp_m, res_gepp_m = solve_gepp(A_mid, b_mid)
    x_jac_m, it_jac_m, dt_jac_m, res_jac_m, hist_jac = solve_jacobi(A_mid, b_mid, tol=1e-10, record=True)
    x_gs_m, it_gs_m, dt_gs_m, res_gs_m, hist_gs = solve_gauss_seidel(A_mid, b_mid, tol=1e-10, record=True)
    x_cg_m, it_cg_m, dt_cg_m, res_cg_m, hist_cg = solve_cg(A_mid, b_mid, tol=1e-10, record=True)

    solver_rows_561 = []
    for name, x, it, dt, res in [
        ("GEPP", x_gepp_m, 1, dt_gepp_m, res_gepp_m),
        ("Jacobi", x_jac_m, it_jac_m, dt_jac_m, res_jac_m),
        ("Gauss-Seidel", x_gs_m, it_gs_m, dt_gs_m, res_gs_m),
        ("CG", x_cg_m, it_cg_m, dt_cg_m, res_cg_m),
        ("SciPy-spsolve", x_ref_m, 1, dt_ref_m, res_ref_m),
    ]:
        solver_rows_561.append({
            "method": name, "N": mesh_mid["N"], "iterations": it,
            "elapsed_ms": dt * 1000.0, "rel_res_inf": res,
            "max_diff_vs_scipy": float(np.max(np.abs(x - x_ref_m))),
            "T_in_cor": float(x[idx_cor]),
        })
    save_csv(data_dir / "exp1_solvers_N561.csv", solver_rows_561)

    mesh_f = build_chimney_mesh(h=0.01)
    Af, bf = assemble_chimney(mesh_f)
    x_ref_f, _, dt_ref_f, res_ref_f = solve_scipy(Af, bf)
    x_gepp_f, _, dt_gepp_f, res_gepp_f = solve_gepp(Af, bf)
    x_cg_f, it_cg_f, dt_cg_f, res_cg_f, _ = solve_cg(Af, bf, tol=1e-10)
    solver_rows_2121 = [
        {"method": name, "N": mesh_f["N"], "iterations": it, "elapsed_ms": dt * 1000.0,
         "rel_res_inf": res, "max_diff_vs_scipy": float(np.max(np.abs(x - x_ref_f)))}
        for name, x, it, dt, res in [
            ("GEPP", x_gepp_f, 1, dt_gepp_f, res_gepp_f),
            ("CG", x_cg_f, it_cg_f, dt_cg_f, res_cg_f),
            ("SciPy-spsolve", x_ref_f, 1, dt_ref_f, res_ref_f),
        ]
    ]
    save_csv(data_dir / "exp1_solvers_N2121.csv", solver_rows_2121)

    tol_rows = []
    for mode, tvals in [("step_diff", [1e-4, 1e-6, 1e-8]), ("rel_res", [1e-4, 1e-10])]:
        for tv in tvals:
            xj, itj, _, resj, _ = solve_jacobi(A_mid, b_mid, tol=tv, stop_mode=mode)
            tol_rows.append({
                "solver": "Jacobi", "criterion": mode, "tol": tv, "iterations": itj,
                "true_err_inf": float(np.max(np.abs(xj - x_ref_m))),
                "T_in_cor_err": abs(float(xj[idx_cor] - x_ref_m[idx_cor])),
                "rel_res_inf": resj,
            })
    for tv in [1e-4, 1e-6, 1e-8, 1e-10]:
        xc, itc, _, resc, _ = solve_cg(A_mid, b_mid, tol=tv)
        tol_rows.append({
            "solver": "CG", "criterion": "rel_res", "tol": tv, "iterations": itc,
            "true_err_inf": float(np.max(np.abs(xc - x_ref_m))),
            "T_in_cor_err": abs(float(xc[idx_cor] - x_ref_m[idx_cor])),
            "rel_res_inf": resc,
        })
    save_csv(data_dir / "exp1_false_convergence.csv", tol_rows)

    draw_fig4(fig_dir, hist_jac, hist_gs, hist_cg, tol_rows)
    return {
        "props_561": props_561,
        "solvers_561": solver_rows_561,
        "solvers_2121": solver_rows_2121,
        "tol_rows": tol_rows,
    }


def draw_fig3(fig_dir, smooth_rows):
    """图 3：光滑解误差随网格加密的变化。"""
    fig, ax1 = plt.subplots(1, 1, figsize=(5.2, 3.85))
    fig.subplots_adjust(left=0.15, right=0.96, top=0.95, bottom=0.15)

    hs = np.array([r["h"] for r in smooth_rows])
    einf = np.array([r["e_inf"] for r in smooth_rows])
    el2 = np.array([r["e_l2"] for r in smooth_rows])

    ax1.loglog(hs, einf, "o-", color="#000000", lw=1.35, ms=5.0,
               mfc="white", mew=1.25, label="$L_\\infty$ 误差")
    ax1.loglog(hs, el2, "s--", color="#000000", lw=1.35, ms=4.6,
               mfc="white", mew=1.25, label="$L_2$ 误差")
    h_ref = np.array([hs[-1], hs[0]])
    ax1.loglog(h_ref, el2[-1] * 0.52 * (h_ref / h_ref[0]) ** 2, ":", color="#000000", lw=1.35,
               label="$O(h^2)$")

    ax1.invert_xaxis()
    ax1.set_xticks(hs)
    ax1.set_xticklabels(["0.10", "0.05", "0.025", "0.0125"])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.tick_params(axis="x", which="minor", top=False, bottom=False)
    ax1.set_ylim(2.2e-3, 2.8)
    ax1.set_xlabel("网格步长 $h\\;(\\mathrm{m})$")
    ax1.set_ylabel("离散误差 ($^\\circ\\mathrm{C}$)")
    leg3 = ax1.legend(loc="upper right", bbox_to_anchor=(0.95, 0.94),
                      frameon=True, fancybox=False, edgecolor="#000000",
                      facecolor="white", framealpha=1.0, fontsize=8.2)
    leg3.get_frame().set_linewidth(0.70)
    ax1.grid(True, which="major")
    save_fig(fig, fig_dir, "fig3_convergence_and_sparsity")


def draw_fig4(fig_dir, hist_jac, hist_gs, hist_cg, tol_rows):
    """图 4：迭代残差历程与停机判据对比。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.85))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.16, wspace=0.28)

    for name, hist, ls in [
        ("Jacobi", hist_jac, "--"),
        ("Gauss–Seidel", hist_gs, "-."),
        ("CG", hist_cg, "-"),
    ]:
        ax1.semilogy(np.arange(1, len(hist) + 1), hist, color="#000000", ls=ls, lw=1.35, label=name)
    ax1.axhline(1e-10, color="#000000", ls=":", lw=1.35, label="$\\varepsilon=10^{-10}$")
    ax1.set_xlim(0, 1950)
    ax1.set_ylim(1e-11, 2.5)
    ax1.set_xlabel("迭代步数 $k$")
    ax1.set_ylabel("相对残差 $\\|A\\mathbf{T}^{(k)}-\\mathbf{b}\\|_\\infty / \\|\\mathbf{b}\\|_\\infty$")
    ax1.set_title("(a)")
    ax1.grid(True, which="major")
    leg1 = ax1.legend(loc="upper right", bbox_to_anchor=(0.95, 0.94),
                      frameon=True, fancybox=False, edgecolor="#000000",
                      facecolor="white", framealpha=1.0, fontsize=8.2)
    leg1.get_frame().set_linewidth(0.70)

    j_step = [r for r in tol_rows if r["solver"] == "Jacobi" and r["criterion"] == "step_diff"]
    j_res = [r for r in tol_rows if r["solver"] == "Jacobi" and r["criterion"] == "rel_res"]
    c_res = [r for r in tol_rows if r["solver"] == "CG"]
    # 纯黑白统一线宽（lw=1.35），以线型区分
    ax2.loglog([r["tol"] for r in j_step], [r["true_err_inf"] for r in j_step],
               ls="--", color="#000000", lw=1.35, zorder=4,
               label="Jacobi 相邻迭代差判据")
    ax2.loglog([r["tol"] for r in j_res], [r["true_err_inf"] for r in j_res],
               "-.", color="#000000", lw=1.35, zorder=5,
               label="Jacobi 相对残差判据")
    ax2.loglog([r["tol"] for r in c_res], [r["true_err_inf"] for r in c_res],
               "-", color="#000000", lw=1.35, zorder=6,
               label="CG 相对残差判据")
    t_line = np.array([1e-10, 1e-4])
    ax2.loglog(t_line, t_line, ":", color="#000000", lw=1.35, label="$\\|\\mathbf{e}\\|_\\infty = \\varepsilon$")
    ax2.invert_xaxis()
    ax2.set_xlabel("收敛容差 $\\varepsilon$")
    ax2.set_ylabel("真实最大代数误差 $\\|\\mathbf{T}-\\mathbf{T}^*\\|_\\infty\\;(^\\circ\\mathrm{C})$")
    ax2.set_title("(b)")
    ax2.grid(True, which="major")
    leg2 = ax2.legend(loc="upper right", bbox_to_anchor=(0.95, 0.94),
                      frameon=True, fancybox=False, edgecolor="#000000",
                      facecolor="white", framealpha=1.0, fontsize=8.2)
    leg2.get_frame().set_linewidth(0.70)
    save_fig(fig, fig_dir, "fig4_solvers_comparison")
