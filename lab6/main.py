import numpy as np
import matplotlib.pyplot as plt


# трапецієподібна функція приналежності з обробкою вертикальних границь
def trap_mf(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    left = np.where(x >= a, 1.0, 0.0) if a == b else (x - a) / (b - a)
    right = np.where(x <= d, 1.0, 0.0) if c == d else (d - x) / (d - c)
    return np.clip(np.minimum(left, right), 0.0, 1.0)


# трикутна функція як частковий випадок трапеції
def tri_mf(x, a, b, c):
    return trap_mf(x, a, b, b, c)


def eval_mf(x, params):
    if len(params) == 3:
        return tri_mf(x, *params)
    return trap_mf(x, *params)


# база правил контролера змішувача (R1-R5 за рис. 1)
INPUT_TERMS = [
    ("R1", "гаряча", (60, 70, 100, 100)),
    ("R2", "не дуже гаряча", (50, 60, 70)),
    ("R3", "тепла", (35, 50, 60)),
    ("R4", "прохолодна", (20, 35, 50)),
    ("R5", "холодна", (0, 0, 10, 30)),
]

OUTPUT_TERMS = [
    ("R1", "великий кут вправо", (45, 75, 90, 90)),
    ("R2", "невеликий кут вправо", (0, 30, 60)),
    ("R3", "кут не змінювати", (-30, 0, 30)),
    ("R4", "невеликий кут вліво", (-60, -30, 0)),
    ("R5", "великий кут вліво", (-90, -90, -75, -45)),
]


# фазифікація температури: ступені істинності умов c_i
def fuzzify_temperature(t):
    return [float(eval_mf(t, params)) for _, _, params in INPUT_TERMS]


# активізація (min або prod), max-акумуляція та дефазифікація центром ваги
def fuzzy_infer(t, phi_grid, out_mfs, method="mamdani"):
    c_vals = fuzzify_temperature(t)
    if method == "mamdani":
        activated = [np.minimum(ci, mf) for ci, mf in zip(c_vals, out_mfs)]
    elif method == "larsen":
        activated = [ci * mf for ci, mf in zip(c_vals, out_mfs)]
    else:
        raise ValueError(f"Невідомий метод: {method}")

    accumulated = np.max(activated, axis=0)
    area = float(np.trapezoid(accumulated, phi_grid))
    if area == 0.0:
        return 0.0, c_vals, activated, accumulated

    centroid = float(np.trapezoid(phi_grid * accumulated, phi_grid) / area)
    return centroid, c_vals, activated, accumulated


def main():
    phi_grid = np.linspace(-90.0, 90.0, 3601)
    t_grid = np.linspace(0.0, 100.0, 1001)
    out_mfs = [eval_mf(phi_grid, params) for _, _, params in OUTPUT_TERMS]

    # розрахунок характеристик керування phi(t) для обох алгоритмів
    phi_mamdani = np.array([fuzzy_infer(t, phi_grid, out_mfs, "mamdani")[0] for t in t_grid])
    phi_larsen = np.array([fuzzy_infer(t, phi_grid, out_mfs, "larsen")[0] for t in t_grid])

    diff = phi_mamdani - phi_larsen
    abs_diff = np.abs(diff)
    idx_max = int(np.argmax(abs_diff))
    t_max_diff = float(t_grid[idx_max])
    max_diff = float(abs_diff[idx_max])
    mean_abs_diff = float(np.mean(abs_diff))
    rmse_diff = float(np.sqrt(np.mean(diff ** 2)))

    # таблиця контрольних точок
    sample_temps = [5.0, 15.0, 22.5, 25.0, 35.0, 42.5, 50.0, 55.0, 60.0, 65.0, 75.0, 90.0]
    hdr = (
        f"{'t, C':>6s} | {'Мамдані, град':>14s} | {'Ларсен, град':>13s} | "
        f"{'Різниця (М-Л)':>14s} | Активні правила"
    )
    print(hdr)
    print("-" * 82)
    for t in sample_temps:
        m_val, c_vals, _, _ = fuzzy_infer(t, phi_grid, out_mfs, "mamdani")
        l_val, _, _, _ = fuzzy_infer(t, phi_grid, out_mfs, "larsen")
        delta = m_val - l_val
        if abs(delta) < 1e-9:
            delta = 0.0
        active = ", ".join(
            f"{rid}={ci:.2f}" for (rid, _, _), ci in zip(INPUT_TERMS, c_vals) if ci > 0.0
        )
        print(f"{t:6.1f} | {m_val:14.2f} | {l_val:13.2f} | {delta:+14.2f} | {active}")

    print("-" * 82)
    print(f"Максимальна абсолютна різниця: {max_diff:.2f} град (при t = {t_max_diff:.1f} C)")
    print(f"Середня абсолютна різниця (MAE): {mean_abs_diff:.2f} град")
    print(f"Середньоквадратична різниця (RMSE): {rmse_diff:.2f} град")
    print(f"Діапазон вихідного кута: [{phi_mamdani.min():.2f}, {phi_mamdani.max():.2f}] град")

    # графік 1: вхідні та вихідні функції приналежності (звірка з рис. 1)
    colors = ["#C0392B", "#E67E22", "#27AE60", "#2980B9", "#1B4F72"]
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0))

    for (_, label, params), col in zip(reversed(INPUT_TERMS), reversed(colors)):
        ax1.plot(t_grid, eval_mf(t_grid, params), label=label, color=col, linewidth=2.0)
    ax1.set_title("Вхідна змінна: температура води")
    ax1.set_xlabel("Температура t, °C")
    ax1.set_ylabel("Ступінь приналежності μ")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.02, 1.06)
    ax1.set_xticks(np.arange(0, 101, 10))
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18),
        ncol=3, fontsize=8.5, framealpha=0.92,
    )

    for (_, label, params), col in zip(reversed(OUTPUT_TERMS), reversed(colors)):
        ax2.plot(phi_grid, eval_mf(phi_grid, params), label=label, color=col, linewidth=2.0)
    ax2.set_title("Вихідна змінна: кут повороту крана")
    ax2.set_xlabel("Кут повороту φ, град")
    ax2.set_ylabel("Ступінь приналежності μ")
    ax2.set_xlim(-90, 90)
    ax2.set_ylim(-0.02, 1.06)
    ax2.set_xticks(np.arange(-90, 91, 30))
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18),
        ncol=2, fontsize=8.5, framealpha=0.92,
    )

    fig1.tight_layout()

    # графік 2: ілюстрація min- та prod-активізації для змішаної температури t = 65 C
    t_demo = 65.0
    m_demo, c_demo, _, agg_m = fuzzy_infer(t_demo, phi_grid, out_mfs, "mamdani")
    l_demo, _, _, agg_l = fuzzy_infer(t_demo, phi_grid, out_mfs, "larsen")

    fig2, (ax_m, ax_l) = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    panels = [
        (ax_m, agg_m, m_demo, "Мамдані (min-активізація)", "#2E86C1"),
        (ax_l, agg_l, l_demo, "Ларсен (prod-активізація)", "#D35400"),
    ]
    for ax, agg, cent, title, col in panels:
        for (rid, label, _), mf, ci in zip(OUTPUT_TERMS, out_mfs, c_demo):
            if ci > 0.0:
                ax.plot(
                    phi_grid, mf, linestyle="--", color="#7F8C8D", linewidth=1.3,
                    label=f"{rid} ({label}, c={ci:.2f})",
                )
        ax.fill_between(
            phi_grid, 0.0, agg, color=col, alpha=0.35, label="Акумульована фігура"
        )
        ax.plot(phi_grid, agg, color=col, linewidth=2.2)
        ax.axvline(
            cent, color="#922B21", linestyle="-.", linewidth=1.8,
            label=f"Центр ваги φ* = {cent:.2f}°",
        )
        ax.set_title(f"{title} при t = {t_demo:.0f} °C")
        ax.set_xlabel("Кут повороту φ, град")
        ax.set_xlim(-10, 92)
        ax.set_ylim(0.0, 1.08)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="upper left", fontsize=8.3, framealpha=0.92)
    ax_m.set_ylabel("Ступінь приналежності μ")
    fig2.tight_layout()

    # графік 3: порівняння характеристик керування phi(t) та різниці між алгоритмами
    fig3, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.0, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.8, 1.2]}
    )
    ax_top.plot(
        t_grid, phi_mamdani, label="Алгоритм Мамдані (min-активізація)",
        color="#2E86C1", linewidth=2.2,
    )
    ax_top.plot(
        t_grid, phi_larsen, label="Алгоритм Ларсена (prod-активізація)",
        color="#D35400", linewidth=2.0, linestyle="--",
    )
    ax_top.scatter([t_max_diff], [phi_mamdani[idx_max]], color="#2E86C1", zorder=5, s=36)
    ax_top.scatter([t_max_diff], [phi_larsen[idx_max]], color="#D35400", zorder=5, s=36)
    ax_top.annotate(
        f"макс. розбіжність: {max_diff:.2f}°\nпри t = {t_max_diff:.1f} °C",
        xy=(t_max_diff, (phi_mamdani[idx_max] + phi_larsen[idx_max]) / 2),
        xytext=(31.0, -72.0),
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "#444444"},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FDFEFE", "edgecolor": "#BDC3C7"},
    )
    ax_top.axhline(0, color="#7F8C8D", linewidth=0.9, alpha=0.7)
    ax_top.set_title("Залежність кута повороту крана від температури води")
    ax_top.set_ylabel("Кут повороту φ, град")
    ax_top.set_ylim(-85, 85)
    ax_top.set_yticks(np.arange(-75, 76, 25))
    ax_top.grid(True, linestyle="--", alpha=0.45)
    ax_top.legend(loc="upper left", fontsize=9.5, framealpha=0.92)

    ax_bot.axhline(0, color="#555555", linewidth=1.0)
    ax_bot.plot(
        t_grid, diff, color="#7D3C98", linewidth=1.8,
        label="Δφ = φ(Мамдані) - φ(Ларсен)",
    )
    ax_bot.fill_between(t_grid, 0, diff, color="#7D3C98", alpha=0.18)
    ax_bot.set_xlabel("Температура води t, °C")
    ax_bot.set_ylabel("Δφ, град")
    ax_bot.set_xlim(0, 100)
    ax_bot.set_xticks(np.arange(0, 101, 10))
    ax_bot.set_ylim(-6.5, 7.0)
    ax_bot.grid(True, linestyle="--", alpha=0.45)
    ax_bot.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    fig3.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
