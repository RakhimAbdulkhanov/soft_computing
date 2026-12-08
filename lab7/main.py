import numpy as np
import matplotlib.pyplot as plt


# трапецієподібна функція приналежності
def trapmf(x, a, b, c, d):
    y = np.zeros_like(x, dtype=float)
    if b > a:
        mask = (x > a) & (x < b)
        y[mask] = (x[mask] - a) / (b - a)
    y[(x >= b) & (x <= c)] = 1.0
    if d > c:
        mask = (x > c) & (x < d)
        y[mask] = (d - x[mask]) / (d - c)
    return y


# гаусівська функція приналежності
def gaussmf(x, c, sigma):
    return np.exp(-0.5 * ((x - c) / sigma) ** 2)


# обчислення виходу системи Сугено (дефазифікація центром ваги для синглтонів)
def eval_sugeno(S, Q, mf_S, mf_Q, rules):
    mu_S = [fn(S) for fn in mf_S]
    mu_Q = [fn(Q) for fn in mf_Q]
    num = np.zeros_like(S, dtype=float)
    den = np.zeros_like(S, dtype=float)
    for s_idx, q_idx, a, b, w in rules:
        # істинність умови правила через оператор min та вагу правила w
        c_i = w * np.minimum(mu_S[s_idx], mu_Q[q_idx])
        T_i = a * S + b * Q
        num += c_i * T_i
        den += c_i
    return num / den


# перевірка меж, монотонності та гладкості поверхні на сітці
def analyze_surface(SS, QQ, T, step):
    dT_dS = np.diff(T, axis=1) / step
    dT_dQ = np.diff(T, axis=0) / step
    viol_S = int(np.sum(dT_dS < -1e-9))
    viol_Q = int(np.sum(dT_dQ < -1e-9))
    over_20_mask = T > 20.0 + 1e-9
    over_20_cnt = int(np.sum(over_20_mask))
    over_20_pct = float(np.mean(over_20_mask) * 100.0)
    max_grad = float(max(np.max(np.abs(dT_dS)), np.max(np.abs(dT_dQ))))
    idx_max = np.unravel_index(np.argmax(T), T.shape)
    return {
        "min_T": float(np.min(T)),
        "max_T": float(np.max(T)),
        "max_S": float(SS[idx_max]),
        "max_Q": float(QQ[idx_max]),
        "over_20_cnt": over_20_cnt,
        "over_20_pct": over_20_pct,
        "viol_S": viol_S,
        "viol_Q": viol_Q,
        "max_grad": max_grad,
    }


def get_systems():
    # базова система: трапецієподібні ФП та вихідні правила з умови
    base_mf_S = [
        lambda x: trapmf(x, 0.0, 0.0, 1.5, 3.5),
        lambda x: trapmf(x, 2.0, 3.5, 5.0, 6.5),
        lambda x: trapmf(x, 5.5, 7.0, 8.5, 9.5),
        lambda x: trapmf(x, 8.5, 9.5, 10.0, 10.0),
    ]
    base_mf_Q = [
        lambda x: trapmf(x, 0.0, 0.0, 4.5, 5.5),
        lambda x: trapmf(x, 4.5, 5.5, 10.0, 10.0),
    ]
    base_rules = [
        (0, 0, 0.6, 0.6, 1.0),
        (0, 1, 0.8, 0.6, 1.0),
        (1, 0, 0.8, 0.8, 1.0),
        (1, 1, 1.0, 0.8, 1.0),
        (2, 0, 1.2, 1.2, 1.0),
        (2, 1, 1.2, 1.0, 1.0),
        (3, 0, 1.0, 1.2, 1.0),
        (3, 1, 1.0, 1.0, 1.0),
    ]

    # налаштована система: гладкі гаусівські ФП та монотонні коефіцієнти і ваги
    tuned_mf_S = [
        lambda x: gaussmf(x, 0.0, 1.5),
        lambda x: gaussmf(x, 3.3, 1.5),
        lambda x: gaussmf(x, 6.7, 1.5),
        lambda x: gaussmf(x, 10.0, 1.5),
    ]
    tuned_mf_Q = [
        lambda x: gaussmf(x, 0.0, 3.2),
        lambda x: gaussmf(x, 10.0, 3.2),
    ]
    tuned_rules = [
        (0, 0, 0.4, 0.4, 1.0),
        (0, 1, 0.5, 0.6, 0.9),
        (1, 0, 0.6, 0.5, 0.9),
        (1, 1, 0.7, 0.7, 1.0),
        (2, 0, 0.8, 0.6, 0.9),
        (2, 1, 0.9, 0.9, 1.0),
        (3, 0, 0.9, 0.7, 0.9),
        (3, 1, 1.0, 1.0, 1.0),
    ]
    return (base_mf_S, base_mf_Q, base_rules), (tuned_mf_S, tuned_mf_Q, tuned_rules)


def plot_membership_functions(x, base_mf_S, base_mf_Q, tuned_mf_S, tuned_mf_Q):
    s_labels = ["погане", "задовільне", "добре", "відмінне"]
    q_labels = ["погана", "чудова"]
    s_colors = ["#C0392B", "#D68910", "#2E86C1", "#1E8449"]
    q_colors = ["#C0392B", "#1E8449"]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2))
    configs = [
        (axes[0, 0], base_mf_S, s_labels, s_colors,
         "Базова: ФП для S (обслуговування)", "S"),
        (axes[0, 1], base_mf_Q, q_labels, q_colors,
         "Базова: ФП для Q (якість страв)", "Q"),
        (axes[1, 0], tuned_mf_S, s_labels, s_colors,
         "Налаштована: ФП для S (обслуговування)", "S"),
        (axes[1, 1], tuned_mf_Q, q_labels, q_colors,
         "Налаштована: ФП для Q (якість страв)", "Q"),
    ]
    for ax, mfs, labels, colors, title, xlabel in configs:
        for fn, lbl, col in zip(mfs, labels, colors):
            ax.plot(x, fn(x), label=lbl, color=col, linewidth=2.0)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(f"{xlabel}, бали")
        ax.set_ylabel("Ступінь приналежності")
        ax.set_xlim(0, 10)
        ax.set_ylim(-0.04, 1.08)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.5, loc="best")
    fig.suptitle("Функції приналежності вхідних змінних S та Q", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_surfaces(SS, QQ, T_base, T_tuned):
    fig = plt.figure(figsize=(12.6, 5.5))
    panels = [
        (1, T_base, "Базова система Сугено: T*(S, Q)"),
        (2, T_tuned, "Налаштована система Сугено: T*(S, Q)"),
    ]
    surf = None
    for pos, T_mat, title in panels:
        ax = fig.add_subplot(1, 2, pos, projection="3d")
        surf = ax.plot_surface(
            SS, QQ, T_mat, cmap="viridis", vmin=0.0, vmax=20.2,
            linewidth=0, antialiased=True, alpha=0.95,
        )
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.set_xlabel("Обслуговування S", labelpad=7)
        ax.set_ylabel("Якість страв Q", labelpad=7)
        ax.set_zlabel("Чайові T*, %", labelpad=5)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_zlim(0, 21)
        ax.view_init(elev=26, azim=-132)
    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.05, top=0.87, wspace=0.18)
    cbar_ax = fig.add_axes([0.90, 0.16, 0.018, 0.64])
    fig.colorbar(surf, cax=cbar_ax, ticks=[0, 4, 8, 12, 16, 20], label="T*, %")
    fig.suptitle("Поверхні входи - вихід T* = f(S, Q)", fontsize=12)
    return fig


def plot_slices_and_contours(s_grid, SS, QQ, T_base, T_tuned, base_sys, tuned_sys):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    q_levels = [2.0, 5.0, 8.0, 10.0]
    slice_colors = ["#C0392B", "#D68910", "#2E86C1", "#1E8449"]

    # зрізи T*(S) при фіксованих значеннях Q
    for ax, sys_params, title in [
        (axes[0, 0], base_sys, "Базова: зрізи T*(S) при фіксованому Q"),
        (axes[0, 1], tuned_sys, "Налаштована: зрізи T*(S) при фіксованому Q"),
    ]:
        mf_S, mf_Q, rules = sys_params
        for q_val, col in zip(q_levels, slice_colors):
            q_arr = np.full_like(s_grid, q_val)
            t_arr = eval_sugeno(s_grid, q_arr, mf_S, mf_Q, rules)
            ax.plot(s_grid, t_arr, label=f"Q = {q_val:.0f}", color=col, linewidth=2.0)
        ax.axhline(
            20.0, color="crimson", linestyle="--",
            linewidth=1.2, label="Межа T = 20%",
        )
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Обслуговування S")
        ax.set_ylabel("Чайові T*, %")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 21.5)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.5, loc="upper left")

    # контурні карти T*(S, Q)
    levels = np.linspace(0, 20, 21)
    for ax, T_mat, title in [
        (axes[1, 0], T_base, "Базова: контурна карта T*(S, Q)"),
        (axes[1, 1], T_tuned, "Налаштована: контурна карта T*(S, Q)"),
    ]:
        cf = ax.contourf(SS, QQ, T_mat, levels=np.linspace(0, 20.5, 22), cmap="viridis")
        cs = ax.contour(
            SS, QQ, T_mat, levels=levels[::2],
            colors="white", linewidths=0.7, alpha=0.8,
        )
        ax.clabel(cs, inline=True, fontsize=7.5, fmt="%.0f%%")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Обслуговування S")
        ax.set_ylabel("Якість страв Q")
        fig.colorbar(cf, ax=ax, ticks=[0, 4, 8, 12, 16, 20], label="T*, %")

    fig.suptitle(
        "Порівняння монотонності та гладкості: зрізи і контурні карти",
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def main():
    base_sys, tuned_sys = get_systems()
    base_mf_S, base_mf_Q, base_rules = base_sys
    tuned_mf_S, tuned_mf_Q, tuned_rules = tuned_sys

    step = 0.1
    s_grid = np.linspace(0.0, 10.0, 101)
    q_grid = np.linspace(0.0, 10.0, 101)
    SS, QQ = np.meshgrid(s_grid, q_grid)

    T_base = eval_sugeno(SS, QQ, base_mf_S, base_mf_Q, base_rules)
    T_tuned = eval_sugeno(SS, QQ, tuned_mf_S, tuned_mf_Q, tuned_rules)

    m_base = analyze_surface(SS, QQ, T_base, step)
    m_tuned = analyze_surface(SS, QQ, T_tuned, step)

    print("Метрики поверхні T*(S, Q) на сітці 101x101 (крок 0.1):")
    for label, m in [("Базова", m_base), ("Налаштована", m_tuned)]:
        print(
            f"  {label:12s}: min={m['min_T']:.2f}%, max={m['max_T']:.2f}% "
            f"({m['max_S']:.1f}, {m['max_Q']:.1f}), >20%: {m['over_20_cnt']} т. "
            f"({m['over_20_pct']:.2f}%)"
        )
        print(
            f"  {'':12s}  порушення монотонності: S={m['viol_S']}, "
            f"Q={m['viol_Q']}, max|grad|={m['max_grad']:.2f}"
        )

    test_points = [
        (0.0, 0.0),
        (2.0, 2.0),
        (2.0, 8.0),
        (5.0, 5.0),
        (7.0, 3.0),
        (7.0, 8.0),
        (8.5, 9.5),
        (8.5, 10.0),
        (10.0, 10.0),
    ]
    print("\nКонтрольні точки (S, Q) -> T* (%):")
    print(
        f"  {'(S, Q)':12s} | {'Базова, %':>10s} | "
        f"{'Налаштована, %':>14s} | {'Різниця, %':>10s}"
    )
    for s_val, q_val in test_points:
        s_a = np.array([s_val])
        q_a = np.array([q_val])
        t_b = float(eval_sugeno(s_a, q_a, base_mf_S, base_mf_Q, base_rules)[0])
        t_t = float(eval_sugeno(s_a, q_a, tuned_mf_S, tuned_mf_Q, tuned_rules)[0])
        print(
            f"  ({s_val:4.1f}, {q_val:4.1f}) | {t_b:10.2f} | "
            f"{t_t:14.2f} | {t_t - t_b:+10.2f}"
        )

    # побудова трьох графіків для аналізу системи
    plot_membership_functions(s_grid, base_mf_S, base_mf_Q, tuned_mf_S, tuned_mf_Q)
    plot_surfaces(SS, QQ, T_base, T_tuned)
    plot_slices_and_contours(s_grid, SS, QQ, T_base, T_tuned, base_sys, tuned_sys)
    plt.show()


if __name__ == "__main__":
    main()
