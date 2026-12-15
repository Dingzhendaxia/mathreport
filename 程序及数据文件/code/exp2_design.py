"""exp2_design.py - 试验二：烟囱温度场诊断、k1 扫描与求根、双层保温改造。"""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
import numpy as np

from exp1_verify import COLORS, save_fig, setup_plot
from solver import (
    assemble_chimney, bisection, build_chimney_mesh, compute_grad_flux,
    eval_chimney, postprocess, save_csv, secant, solve_cg,
)


def estimate_1d_wall(delta1=0.20, k1=1.40, h1=30.0, T_inf1=180.0, h2=25.0, T_inf2=-10.0, perim=3.20):
    """一维平壁串联热阻估算。"""
    R1, Rw1, R2 = 1.0 / h1, delta1 / k1, 1.0 / h2
    R_tot = R1 + Rw1 + R2
    q = (T_inf1 - T_inf2) / R_tot
    return {
        "R_tot": R_tot, "q_1d": q,
        "T_w_in_1d": T_inf1 - q * R1, "T_w_out_1d": T_inf2 + q * R2,
        "Q_1d": q * perim,
    }


def run_exp2(data_dir, fig_dir):
    setup_plot()
    T_dew = 135.0

    # 1. 一维平壁估算与二维基准场诊断 (h=0.01 m, N=2121)
    est_1d = estimate_1d_wall()
    mesh_base, T_base, m_base = eval_chimney(k1=1.40, delta2=0.0, h=0.01)
    Tg_base, _, _, grad_base, qx_base, qy_base, _ = compute_grad_flux(mesh_base, T_base, k1=1.40)

    y_in = mesh_base["y"][: mesh_base["na"] + 1]
    T_in_prof = Tg_base[: mesh_base["na"] + 1, mesh_base["na"]]
    idx_below = np.where(T_in_prof <= T_dew)[0]
    if len(idx_below) > 0 and idx_below[0] > 0:
        i1 = int(idx_below[0])
        y_dew = float(y_in[i1 - 1] + (T_dew - T_in_prof[i1 - 1]) / (T_in_prof[i1] - T_in_prof[i1 - 1]) * (y_in[i1] - y_in[i1 - 1]))
        cond_len = float(mesh_base["a"] - y_dew)
        cond_pct = cond_len / mesh_base["a"] * 100.0
    else:
        y_dew, cond_len, cond_pct = mesh_base["a"], 0.0, 0.0

    # 2. 耐火砖导热系数 k1 参数扫描
    k1_rows = []
    for k1_val in np.linspace(0.60, 2.00, 15):
        A, b = assemble_chimney(mesh_base, k1=float(k1_val))
        T_v, _, _, _, _ = solve_cg(A, b, tol=1e-11)
        m = postprocess(mesh_base, T_v, k1=float(k1_val))
        m["k1"] = float(k1_val)
        k1_rows.append(m)
    save_csv(data_dir / "exp2_sweep_k1.csv", k1_rows)

    # 3. 临界导热系数 k1_max 非线性求根 (二分法 & 割线法)
    idx_cor = mesh_base["node_to_idx"][(mesh_base["na"], mesh_base["na"])]

    def g_k1(k1_val):
        A, b = assemble_chimney(mesh_base, k1=float(k1_val))
        T_v, _, _, _, _ = solve_cg(A, b, tol=1e-11)
        return float(T_v[idx_cor] - T_dew)

    bis_root, bis_f, bis_it, bis_hist = bisection(g_k1, 0.60, 1.40)
    sec_root, sec_f, sec_it, sec_hist = secant(g_k1, 0.80, 1.00)
    _, _, m_crit = eval_chimney(k1=sec_root, delta2=0.0, h=0.01)

    save_csv(data_dir / "exp2_root_bisection.csv", [{"iter": i, "k1": k, "g_val": gv} for i, k, gv in bis_hist])
    save_csv(data_dir / "exp2_root_secant.csv", [{"iter": i, "k1": k, "g_val": gv} for i, k, gv in sec_hist])

    # 4. 双层轻质保温层厚度扫描 (k2=0.25, delta2=0..80 mm)
    ins_rows, Q_base = [], None
    T_ins40, mesh_ins40, m_ins40 = None, None, None
    for d2 in [0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08]:
        mesh_i, T_i, mi = eval_chimney(k1=1.40, delta2=d2, k2=0.25, h=0.01)
        if Q_base is None:
            Q_base = mi["Q_in_trap"]
        mi["delta2_mm"] = d2 * 1000.0
        mi["energy_saving_pct"] = (Q_base - mi["Q_in_trap"]) / Q_base * 100.0
        ins_rows.append(mi)
        if abs(d2 - 0.04) < 1e-9:
            mesh_ins40, T_ins40, m_ins40 = mesh_i, T_i, mi
    save_csv(data_dir / "exp2_insulation.csv", ins_rows)

    from solver import quarter_to_full, vec_to_grid

    def panel(fig, col, row=0, single=False):
        return fig.add_axes([0.08 + 0.48 * col, 0.23 if single else (0.58 if row == 0 else 0.13), 0.34, 0.68 if single else 0.34])

    def scale(fig, ax, values, **kw):
        box = ax.get_position()
        cax = fig.add_axes([box.x1 + .012, box.y0, .011, box.height])
        return fig.colorbar(values, cax=cax, **kw)

    # ---------- 图 5：基准单层烟囱温度场、内壁分布与温度梯度 ----------
    from solver import quarter_to_full, vec_to_grid
    fig = plt.figure(figsize=(12, 12))
    ax_f = panel(fig, 0)
    Xf, Yf, Tf = quarter_to_full(mesh_base, Tg_base)
    cf = ax_f.contourf(Xf, Yf, Tf, levels=np.linspace(-10, 175, 40), cmap="RdYlBu_r", extend="both")
    cs = ax_f.contour(Xf, Yf, Tf, levels=[25, 50, 75, 100, 125], colors="#1E293B", linewidths=0.70, alpha=0.82)
    ax_f.clabel(cs, inline=True, fontsize=7.5, fmt=r"$%d\,^\circ\mathrm{C}$",
                manual=[(-0.56, 0.0), (-0.52, -0.32), (0.0, -0.53), (-0.48, 0.22), (0.14, -0.435)])
    cs_dew = ax_f.contour(Xf, Yf, Tf, levels=[T_dew], colors="white", linewidths=2.0, linestyles="--", zorder=5)
    for col in getattr(cs_dew, "collections", [cs_dew]):
        col.set_path_effects([pe.withStroke(linewidth=3.2, foreground="#1E293B")])

    st = 9
    Xq, Yq = np.meshgrid(mesh_base["x"][::st], mesh_base["y"][::st])
    qxs, qys = qx_base[::st, ::st].copy(), qy_base[::st, ::st].copy()
    mask = ((Xq <= 0.55) & (Yq <= 0.55)) & ((Xq >= 0.41) | (Yq >= 0.41))
    qxs[~mask], qys[~mask] = np.nan, np.nan
    ax_f.quiver(Xq, Yq, qxs, qys, color="#1E293B", alpha=0.65, scale=21000, width=0.0038, headwidth=3.6, zorder=6)

    ax_f.add_patch(Rectangle((-0.40, -0.40), 0.80, 0.80, facecolor="#FDF2F2", edgecolor=COLORS["crimson"], lw=1.3, zorder=4))
    ax_f.add_patch(Rectangle((-0.60, -0.60), 1.20, 1.20, facecolor="none", edgecolor="#1E293B", lw=1.2, zorder=5))
    ax_f.text(0, 0.12, "高温烟气腔\n$T_{\\infty,1}=180\\,^\\circ\\mathrm{C}$", ha="center", va="center", fontsize=9.0, color=COLORS["crimson"], zorder=6)
    ax_f.text(0, -0.15, f"内壁角点: ${m_base['T_in_cor']:.2f}\\,^\\circ\\mathrm{{C}}$\n(低于酸露点 ${T_dew - m_base['T_in_cor']:.2f}\\,^\\circ\\mathrm{{C}}$)\n白虚线: $135\\,^\\circ\\mathrm{{C}}$ 酸露点线",
              ha="center", va="center", fontsize=8.0, color="#7F1D1D",
              bbox=dict(boxstyle="round,pad=0.34", facecolor="white", edgecolor="#CBD5E1", alpha=0.95), zorder=6)
    ax_f.plot(0.40, 0.40, "o", color="white", markeredgecolor="#1E293B", markeredgewidth=1.1, ms=6.2, zorder=7)
    ax_f.plot(0.40, 0.00, "s", color=COLORS["amber"], markeredgecolor="white", markeredgewidth=0.9, ms=5.8, zorder=7)
    cbar = scale(fig, ax_f, cf)
    cbar.set_ticks([0, 30, 60, 90, 120, 150]); cbar.set_label("温度 $T\\;(^\\circ\\mathrm{C})$")
    ax_f.set_aspect("equal"); ax_f.set_xlim(-0.68, 0.68); ax_f.set_ylim(-0.68, 0.68)
    ax_f.set_xlabel("$x\\;(\\mathrm{m})$"); ax_f.set_ylabel("$y\\;(\\mathrm{m})$")
    ax_f.set_title("(a) 基准单层烟囱全截面温度场")

    ax_p = panel(fig, 1)
    ax_p.plot(y_in, T_in_prof, "-", color=COLORS["navy"], lw=2.1, label="二维数值解 $T(a, y)$")
    ax_p.axhline(est_1d["T_w_in_1d"], color=COLORS["teal"], ls="-.", lw=1.6, label=f"一维平壁估算 (${est_1d['T_w_in_1d']:.2f}\\,^\\circ\\mathrm{{C}}$)")
    ax_p.axhline(T_dew, color=COLORS["crimson"], ls="--", lw=1.6, label="硫酸露点 ($135\\,^\\circ\\mathrm{C}$)")
    ax_p.axvspan(y_dew, mesh_base["a"], color=COLORS["crimson"], alpha=0.22, label=f"每段角隅风险长度 {cond_len * 1000:.2f} mm")
    ax_p.plot([y_dew, 0.40], [T_dew, m_base["T_in_cor"]], "o", color=COLORS["crimson"], ms=5.2, markeredgecolor="white", markeredgewidth=0.7, zorder=7)
    ax_p.annotate(f"露点交点 {y_dew:.4f} m", xy=(y_dew, T_dew), xytext=(0.257, 137.5),
                  fontsize=8.0, color=COLORS["crimson"],
                  arrowprops=dict(arrowstyle="-", color=COLORS["crimson"], lw=0.8))
    ax_p.annotate(f"${m_base['T_in_cor']:.2f}\\,^\\circ\\mathrm{{C}}$", xy=(0.40, m_base["T_in_cor"]), xytext=(0.27, 121.0),
                  fontsize=8.2, color=COLORS["crimson"], arrowprops=dict(arrowstyle="->", color=COLORS["crimson"], lw=0.9))
    ax_p.set_xlabel("沿内壁坐标 $y\\;(\\mathrm{m})$（0 为中点，0.40 m 为角点）")
    ax_p.set_ylabel("内壁温度 ($^\\circ\\mathrm{C}$)"); ax_p.set_title("(b) 内壁温度分布与一维估算对比")
    ax_p.set_xlim(0.0, 0.41); ax_p.set_ylim(119, 156)
    ax_p.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax_p.grid(True)

    ax_g = panel(fig, 0, 1)
    Xg, Yg = np.meshgrid(mesh_base["x"], mesh_base["y"])
    cfg = ax_g.contourf(Xg, Yg, grad_base, levels=28, cmap="YlOrRd")
    ax_g.contour(Xg, Yg, grad_base, levels=10, colors="#7C2D12", linewidths=0.45, alpha=0.50)
    ax_g.add_patch(Rectangle((0, 0), 0.40, 0.40, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9))
    ax_g.plot(m_base["max_grad_x"], m_base["max_grad_y"], "*", color=COLORS["navy"], ms=10.5, markeredgecolor="white", markeredgewidth=0.7, zorder=7)
    ax_g.text(0.20, 0.20, f"$|\\nabla T|_{{\\max}} = {m_base['max_grad']:.1f}\\;\\mathrm{{K/m}}$\n位于内凹角点邻域", ha="center", va="center", fontsize=8.1, color="#334155")
    scale(fig, ax_g, cfg, ticks=[240, 480, 720, 960]).set_label("$|\\nabla T|\\;(\\mathrm{K/m})$")
    ax_g.set_aspect("equal"); ax_g.set_xlim(0, 0.60); ax_g.set_ylim(0, 0.60)
    ax_g.set_xlabel("$x\\;(\\mathrm{m})$"); ax_g.set_ylabel("$y\\;(\\mathrm{m})$"); ax_g.set_title("(c) $1/4$ 域温度梯度幅值分布")
    zoom = panel(fig, 1, 1)
    zoom.plot(y_in, T_in_prof, color=COLORS["navy"], lw=2, label="二维内壁温度")
    zoom.axhline(T_dew, color=COLORS["crimson"], ls="--", lw=1.5, label="酸露点 135 °C")
    zoom.axvspan(y_dew, mesh_base["a"], color=COLORS["crimson"], alpha=.18, label=f"风险长度 {cond_len * 1000:.2f} mm")
    zoom.scatter([y_dew, mesh_base["a"]], [T_dew, m_base["T_in_cor"]], color=COLORS["crimson"], zorder=6)
    zoom.set(xlim=(.35, .402), ylim=(122, 143), xlabel="沿内壁坐标 y (m)", ylabel="内壁温度 (°C)", title="(d) 内凹角点附近的结露风险")
    zoom.grid(True)
    ax_p.legend(loc="lower left", fontsize=7.8, framealpha=1)
    zoom.legend(loc="lower left", fontsize=7.8, framealpha=1)
    save_fig(fig, fig_dir, "fig5_baseline_field")

    # ---------- 图 6：导热系数 k1 敏感性扫描 & 二分/割线求根 (1x2 布局) ----------
    fig = plt.figure(figsize=(12, 6))
    ax1 = panel(fig, 0, single=True)
    ax2 = panel(fig, 1, single=True)
    k1_arr = np.array([r["k1"] for r in k1_rows])
    Tcor_k1 = np.array([r["T_in_cor"] for r in k1_rows])
    Q_k1 = np.array([r["Q_in_trap"] for r in k1_rows])

    ax1.tick_params(right=False)
    l1 = ax1.plot(k1_arr, Tcor_k1, "o-", color=COLORS["navy"], lw=2.0, ms=4.6, label="内壁角点温度 $T_{\\mathrm{in,cor}}$")
    l2 = ax1.axhline(T_dew, color=COLORS["crimson"], ls="--", lw=1.5, label="酸露点 $135\\,^\\circ\\mathrm{C}$")
    ax1.axvline(sec_root, color=COLORS["teal"], ls=":", lw=1.4)
    lr = ax1.plot(sec_root, T_dew, "*", color=COLORS["amber"], ms=11.5, markeredgecolor=COLORS["navy"], markeredgewidth=0.6, zorder=8, label=f"临界值 $k_{{1,\\max}} = {sec_root:.4f}$")
    risk_x = np.r_[sec_root, k1_arr[k1_arr > sec_root]]
    risk_t = np.r_[T_dew, Tcor_k1[k1_arr > sec_root]]
    risk = ax1.fill_between(risk_x, risk_t, T_dew, color=COLORS["crimson"], alpha=0.15,
                            label="角点低于酸露点")
    ax1.set_xlim(0.57, 2.03)
    ax1.set_xlabel("耐火砖导热系数 $k_1\\;(\\mathrm{W/(m\\cdot K)})$")
    ax1.set_ylabel("内壁角点温度 $T_{\\mathrm{in,cor}}\\;(^\\circ\\mathrm{C})$", color=COLORS["navy"])
    ax1.set_ylim(112, 149); ax1.grid(True)

    ax1_r = ax1.twinx()
    ax1_r.tick_params(axis="y", labelcolor="#6C4F8C")
    l3 = ax1_r.plot(k1_arr, Q_k1, "s--", color="#6C4F8C", lw=1.7, ms=4.4, label="单位高度散热量 $Q$ (W/m)")
    ax1_r.set_ylabel("单位高度总散热量 $Q\\;(\\mathrm{W/m})$", color="#6C4F8C"); ax1_r.set_ylim(1300, 4300)
    lines1 = l1 + [l2] + lr + l3 + [risk]
    ax1_r.legend(lines1, ["内壁角点温度", "酸露点 135 °C", f"临界值 {sec_root:.4f}",
                          "单位高度散热量", "角点低于酸露点"],
                 loc="upper left", bbox_to_anchor=(0.27, 0.98), fontsize=7.8, framealpha=1)
    ax1.set_title("(a) 导热系数 $k_1$ 敏感性扫描与临界求根")

    it_b, g_b = [h[0] for h in bis_hist], [max(abs(h[2]), 1e-12) for h in bis_hist]
    it_s, g_s = [h[0] - 1 for h in sec_hist[1:]], [max(abs(h[2]), 1e-12) for h in sec_hist[1:]]
    ax2.semilogy(it_b, g_b, "o-", ms=4.5, lw=1.8, color=COLORS["steel"], label=f"二分法 ({bis_it} 步, $|g|={abs(bis_f):.2e}$)")
    ax2.semilogy(it_s, g_s, "s-", ms=5.0, lw=2.0, color=COLORS["crimson"], label=f"割线法 ({sec_it} 步, $|g|={abs(sec_f):.2e}$)")
    ax2.axhline(1e-8, color="#475569", ls=":", lw=1.1, label="目标残差阈值 $10^{-8}\\,^\\circ\\mathrm{C}$")
    ax2.set_xlim(0, 20.6); ax2.set_xticks(range(0, 21, 2)); ax2.set_ylim(1e-10, 20.0)
    ax2.set_xlabel("求根迭代步数"); ax2.set_ylabel("残差 $|g(k_1)|\\;(^\\circ\\mathrm{C})$")
    ax2.set_title("(b) 临界方程 $g(k_1)=T_{\\mathrm{in,cor}}(k_1)-135=0$ 求根收敛")
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=1); ax2.grid(True, which="major")
    save_fig(fig, fig_dir, "fig6_param_sweep_and_root_layout")

    # ---------- 图 7：双层外敷保温层改造对比 ----------
    fig = plt.figure(figsize=(12, 12))
    before = panel(fig, 0)
    ax1 = panel(fig, 1)
    cf_before = before.contourf(Xf, Yf, Tf, levels=np.linspace(-10, 175, 40), cmap="RdYlBu_r", extend="both")
    before.add_patch(Rectangle((-.4, -.4), .8, .8, facecolor="#FDF2F2", edgecolor=COLORS["crimson"], lw=1.3))
    before.plot(.4, .4, "o", color=COLORS["crimson"], markeredgecolor="white", ms=6)
    before.text(0, 0, f"内角点 {m_base['T_in_cor']:.2f} °C\n低于露点 {T_dew - m_base['T_in_cor']:.2f} °C", ha="center", va="center", color=COLORS["crimson"])
    before.set(xlim=(-.68,.68), ylim=(-.68,.68), aspect="equal", xlabel="x (m)", ylabel="y (m)", title="(a) 基准单层烟囱温度场")
    scale(fig, before, cf_before, ticks=[0,30,60,90,120,150]).set_label("温度 (°C)")
    Xi, Yi, Ti = quarter_to_full(mesh_ins40, vec_to_grid(mesh_ins40, T_ins40))
    cf2 = ax1.contourf(Xi, Yi, Ti, levels=np.linspace(-10, 175, 40), cmap="RdYlBu_r", extend="both")
    cs2 = ax1.contour(Xi, Yi, Ti, levels=[30, 60, 90, 120, 145], colors="#1E293B", linewidths=0.72)
    # clabel 的 levels 必须与上面 contour 的 levels 完全一致（含 30）；
    # 否则 manual 标注会按 5 层路径去索引 4 层标签表，触发 IndexError。
    ax1.clabel(cs2, levels=[30, 60, 90, 120, 145], inline=True, fontsize=7.4, fmt=r"$%d\,^\circ\mathrm{C}$",
               manual=[(-0.565, -0.565), (-0.545, -0.35), (0.0, -0.535), (0.14, -0.435)])
    ax1.add_patch(Rectangle((-0.40, -0.40), 0.80, 0.80, facecolor="#FDF2F2", edgecolor=COLORS["crimson"], lw=1.3, zorder=4))
    ax1.add_patch(Rectangle((-0.60, -0.60), 1.20, 1.20, facecolor="none", edgecolor="#111827", lw=1.4, ls="--", zorder=5))
    ax1.add_patch(Rectangle((-0.64, -0.64), 1.28, 1.28, facecolor="none", edgecolor="#1E293B", lw=1.2, zorder=5))
    ax1.plot(0.40, 0.40, "o", color=COLORS["teal"], markeredgecolor="white", markeredgewidth=0.9, ms=6.2, zorder=7)
    ax1.text(0, 0.0, f"改造后 ($\\delta_2=40\\,\\mathrm{{mm}}$)\n内角点: ${m_ins40['T_in_cor']:.2f}\\,^\\circ\\mathrm{{C}}$\n安全裕度: $+{m_ins40['T_in_cor'] - T_dew:.2f}\\,^\\circ\\mathrm{{C}}$\n虚线为砖/保温层界面",
             ha="center", va="center", fontsize=8.0, color="#14532D",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.95), zorder=6)
    cbar2 = scale(fig, ax1, cf2)
    cbar2.set_ticks([0, 30, 60, 90, 120, 150]); cbar2.set_label("温度 $T\\;(^\\circ\\mathrm{C})$")
    ax1.set_aspect("equal"); ax1.set_xlim(-0.68, 0.68); ax1.set_ylim(-0.68, 0.68)
    ax1.set_xlabel("$x\\;(\\mathrm{m})$"); ax1.set_ylabel("$y\\;(\\mathrm{m})$")
    ax1.set_title("(b) 外敷 $40\\,\\mathrm{mm}$ 轻质保温层全截面温度场")

    ax2 = panel(fig, 0, 1)
    ax2_r = panel(fig, 1, 1)

    d2_mm = np.array([r["delta2_mm"] for r in ins_rows])
    Tcor_ins = np.array([r["T_in_cor"] for r in ins_rows])
    Tmid_ins = np.array([r["T_in_mid"] for r in ins_rows])
    save_pct = np.array([r["energy_saving_pct"] for r in ins_rows])

    ax2.tick_params(right=False)
    ax2.axvline(40.0, color=COLORS["amber"], ls=":", lw=1.2, alpha=0.85)
    b1 = ax2.plot(d2_mm, Tcor_ins, "o-", color=COLORS["navy"], lw=2.1, ms=5.5, label="内壁角点温度 $T_{\\mathrm{in,cor}}$", zorder=5)
    b2 = ax2.plot(d2_mm, Tmid_ins, "^--", color=COLORS["steel"], lw=1.6, ms=5.2, label="内壁中点温度 $T_{\\mathrm{in,mid}}$", zorder=5)
    b3 = ax2.axhline(T_dew, color=COLORS["crimson"], ls="--", lw=1.5, label="硫酸露点 ($135\\,^\\circ\\mathrm{C}$)", zorder=4)
    target = ax2.axhline(140, color=COLORS["teal"], ls="-.", lw=1.4,
                         label="设计目标 140 °C（含 5 °C 裕度）", zorder=4)
    ax2.annotate(f"推荐 $\\delta_2=40\\,\\mathrm{{mm}}$\n(${m_ins40['T_in_cor']:.2f}\\,^\\circ\\mathrm{{C}}$)",
                 xy=(40.0, m_ins40["T_in_cor"]), xytext=(46.0, 151.5),
                 fontsize=7.8, color=COLORS["navy"], arrowprops=dict(arrowstyle="->", color=COLORS["navy"], lw=0.85))
    ax2.set_xlabel("外敷轻质保温层厚度 $\\delta_2\\;(\\mathrm{mm})$ ($k_2=0.25\\,\\mathrm{W/(m\\cdot K)}$)")
    ax2.set_ylabel("内壁特征温度 ($^\\circ\\mathrm{C}$)", color=COLORS["navy"])
    ax2.annotate(f"20 mm · {Tcor_ins[2]:.2f} °C", xy=(20, Tcor_ins[2]), xytext=(22, 125),
                 fontsize=7.8, color=COLORS["navy"],
                 arrowprops=dict(arrowstyle="-", color=COLORS["navy"], lw=0.8))
    ax2.set_ylim(119, 173); ax2.grid(True)

    ax2_r.set_xlabel(ax2.get_xlabel())
    ax2.set_xlim(-4, 84)
    ax2_r.set_xlim(-4, 84)
    ax2.set_xticks([0,20,40,60,80])
    ax2_r.set_xticks([0,20,40,60,80])
    ax2_r.axvline(40.0, color=COLORS["amber"], ls=":", lw=1.2, alpha=0.85)
    ax2_r.grid(True, axis="y")
    ax2_r.set_axisbelow(True)
    bars = ax2_r.bar(d2_mm, save_pct, width=5.2, color="#E9C46A", alpha=0.35, edgecolor="#92400E", lw=0.8, label="相对原工况节能率 (%)", zorder=2)
    for rect, d, pct in zip(bars, d2_mm, save_pct):
        if abs(d - 40.0) < 1e-6:
            rect.set_facecolor("#C87528"); rect.set_alpha(0.55)
        if pct > 0.5:
            ax2_r.text(rect.get_x() + rect.get_width() / 2.0, pct + 1.5, (f"{pct:.2f}%" if d == 40 else f"{pct:.1f}%"), ha="center", va="bottom", fontsize=7.4, color="#78350F")
    ax2_r.set_ylim(0, 64); ax2_r.set_yticks([0, 20, 40, 60])
    ax2_r.set_ylabel("单位高度散热量节能率 (%)", color="#92400E")
    ax2.legend(b1 + b2 + [b3, target], ["内壁角点温度", "内壁中点温度",
                                      "酸露点 135 °C", "设计目标 140 °C"],
               loc="lower right", fontsize=7.9, framealpha=1)
    ax2_r.legend([bars], ["相对原工况节能率"], loc="upper left", fontsize=7.9, framealpha=1)
    ax2.set_title("(c) 保温厚度与内壁温度")
    ax2_r.set_title("(d) 保温厚度与节能率")
    save_fig(fig, fig_dir, "fig7_insulation_comparison")


    return {
        "est_1d": est_1d, "metrics_base": m_base,
        "y_dew": y_dew, "cond_len": cond_len, "cond_pct": cond_pct,
        "k1_sweep": k1_rows,
        "critical_k1": {
            "bisection_root": bis_root, "bisection_iters": bis_it, "bisection_g": bis_f,
            "secant_root": sec_root, "secant_iters": sec_it, "secant_g": sec_f,
            "metrics_crit": m_crit,
        },
        "insulation_rows": ins_rows,
    }
