import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# п-подібна кусково-квадратична функція приналежності
def pi_membership(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    res = np.zeros_like(x)
    m1 = (x > a) & (x <= (a + b) / 2.0)
    m2 = (x > (a + b) / 2.0) & (x <= b)
    m3 = (x > b) & (x <= c)
    m4 = (x > c) & (x <= (c + d) / 2.0)
    m5 = (x > (c + d) / 2.0) & (x < d)
    res[m1] = 2.0 * ((x[m1] - a) / (b - a)) ** 2
    res[m2] = 1.0 - 2.0 * ((x[m2] - b) / (b - a)) ** 2
    res[m3] = 1.0
    res[m4] = 1.0 - 2.0 * ((x[m4] - c) / (d - c)) ** 2
    res[m5] = 2.0 * ((x[m5] - d) / (d - c)) ** 2
    return res


# s-подібна функція приналежності (b = (a + c) / 2 для неперервності)
def s_membership(x, a, c):
    x = np.asarray(x, dtype=float)
    b = (a + c) / 2.0
    res = np.zeros_like(x)
    m1 = (x > a) & (x <= b)
    m2 = (x > b) & (x < c)
    res[m1] = 2.0 * ((x[m1] - a) / (c - a)) ** 2
    res[m2] = 1.0 - 2.0 * ((c - x[m2]) / (c - a)) ** 2
    res[x >= c] = 1.0
    return res


# z-подібна функція приналежності (b = (a + c) / 2 для неперервності)
def z_membership(x, a, c):
    x = np.asarray(x, dtype=float)
    b = (a + c) / 2.0
    res = np.zeros_like(x)
    res[x <= a] = 1.0
    m1 = (x > a) & (x <= b)
    m2 = (x > b) & (x < c)
    res[m1] = 1.0 - 2.0 * ((x[m1] - a) / (c - a)) ** 2
    res[m2] = 2.0 * ((c - x[m2]) / (c - a)) ** 2
    return res


# розрахунок пріоритетів і перевірка узгодженості матриці сааті
def saaty_membership(A):
    n = A.shape[0]
    geom = np.prod(A, axis=1) ** (1.0 / n)
    mu_raw = geom / np.sum(geom)
    mu_norm = mu_raw / np.max(mu_raw)
    # відношення узгодженості cr для n=7 (ri=1.32)
    lam_max = float(np.max(np.real(np.linalg.eigvals(A))))
    ci = (lam_max - n) / (n - 1)
    cr = ci / 1.32
    return mu_raw, mu_norm, cr


# знаходження носія, ядра та границь за точними означеннями
def find_fuzzy_properties(heights, mu_norm, eps=1e-9):
    support = heights[mu_norm > eps]
    core = heights[np.isclose(mu_norm, 1.0, atol=eps)]
    boundary = heights[(mu_norm > eps) & (mu_norm < 1.0 - eps)]
    return support, core, boundary


def main():
    # завдання 1: статистичне опитування 6 експертів ("чоловік середнього зросту")
    heights_avg = np.arange(150, 205, 5)
    expert_ratings = np.array([
        [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],  # експерт 1: 170-180
        [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0],  # експерт 2: 165-185
        [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],  # експерт 3: 170-180
        [0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0],  # експерт 4: 160-180
        [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0],  # експерт 5: 165-185
        [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],  # експерт 6: 170-180
    ])

    k_experts = expert_ratings.shape[0]
    mu_avg_raw = np.sum(expert_ratings, axis=0) / k_experts
    sup_mu = np.max(mu_avg_raw)
    mu_avg = mu_avg_raw / sup_mu if sup_mu > 0 else mu_avg_raw

    # підбираєм параметри п-подібної функції методом найменших квадратів
    pi_params, _ = curve_fit(
        pi_membership,
        heights_avg.astype(float),
        mu_avg,
        p0=[157.0, 170.0, 180.0, 189.0],
        bounds=([150.0, 165.0, 175.0, 185.0], [164.0, 174.0, 184.0, 200.0]),
    )
    pi_rmse = float(np.sqrt(np.mean((pi_membership(heights_avg, *pi_params) - mu_avg) ** 2)))
    x_dense_avg = np.linspace(150.0, 200.0, 250)
    pi_approx = pi_membership(x_dense_avg, *pi_params)

    print("Завдання 1: Чоловік середнього зросту")
    for h, s, m in zip(heights_avg, np.sum(expert_ratings, axis=0), mu_avg):
        print(f"Зріст {h:3d} см | голосів: {s}/6 | mu = {m:.3f}")
    print(f"П-апроксимація: a={pi_params[0]:.2f}, b={pi_params[1]:.2f}, c={pi_params[2]:.2f}, d={pi_params[3]:.2f} | RMSE = {pi_rmse:.4f}")

    # завдання 2: матриці попарних порівнянь за шкалою сааті (1-9)
    heights_tall = np.array([170, 175, 180, 185, 190, 195, 200])
    A_tall = np.array([
        [1.0, 1/2, 1/3, 1/5, 1/7, 1/8, 1/9],
        [2.0, 1.0, 1/2, 1/3, 1/5, 1/6, 1/7],
        [3.0, 2.0, 1.0, 1/2, 1/3, 1/4, 1/5],
        [5.0, 3.0, 2.0, 1.0, 1/2, 1/3, 1/3],
        [7.0, 5.0, 3.0, 2.0, 1.0, 1/2, 1/2],
        [8.0, 6.0, 4.0, 3.0, 2.0, 1.0, 1/2],
        [9.0, 7.0, 5.0, 3.0, 2.0, 2.0, 1.0],
    ])
    mu_tall, mu_tall_norm, cr_tall = saaty_membership(A_tall)

    s_params, _ = curve_fit(
        s_membership,
        heights_tall.astype(float),
        mu_tall_norm,
        p0=[168.0, 205.0],
        bounds=([150.0, 185.0], [185.0, 225.0]),
    )
    s_rmse = float(np.sqrt(np.mean((s_membership(heights_tall, *s_params) - mu_tall_norm) ** 2)))
    x_dense_tall = np.linspace(165.0, 205.0, 250)
    s_approx = s_membership(x_dense_tall, *s_params)

    heights_short = np.array([150, 155, 160, 165, 170, 175, 180])
    # для низької людини перевага йде у зворотному напрямку зросту
    A_short = A_tall[::-1, ::-1].copy()
    mu_short, mu_short_norm, cr_short = saaty_membership(A_short)

    z_params, _ = curve_fit(
        z_membership,
        heights_short.astype(float),
        mu_short_norm,
        p0=[145.0, 182.0],
        bounds=([125.0, 165.0], [165.0, 200.0]),
    )
    z_rmse = float(np.sqrt(np.mean((z_membership(heights_short, *z_params) - mu_short_norm) ** 2)))
    x_dense_short = np.linspace(145.0, 185.0, 250)
    z_approx = z_membership(x_dense_short, *z_params)

    print(f"\nЗавдання 2а: Висока людина (CR = {cr_tall:.4f})")
    for h, m, mn in zip(heights_tall, mu_tall, mu_tall_norm):
        print(f"Зріст {h:3d} см | mu = {m:.4f} | mu_norm = {mn:.4f}")
    print(f"S-апроксимація: a={s_params[0]:.2f}, c={s_params[1]:.2f} | RMSE = {s_rmse:.4f}")

    print(f"\nЗавдання 2б: Низька людина (CR = {cr_short:.4f})")
    for h, m, mn in zip(heights_short, mu_short, mu_short_norm):
        print(f"Зріст {h:3d} см | mu = {m:.4f} | mu_norm = {mn:.4f}")
    print(f"Z-апроксимація: a={z_params[0]:.2f}, c={z_params[1]:.2f} | RMSE = {z_rmse:.4f}")

    # носій, ядро та границі для всіх трьох нечітких множин
    sets_info = [
        ("Чоловік середнього зросту", heights_avg, mu_avg),
        ("Висока людина", heights_tall, mu_tall_norm),
        ("Низька людина", heights_short, mu_short_norm),
    ]
    print("\nХарактеристики нечітких множин (носій, ядро, границі):")
    for title, h_arr, mu_arr in sets_info:
        sup, core, bnd = find_fuzzy_properties(h_arr, mu_arr)
        print(f"{title}:")
        print(f"  Носій (mu > 0): {sup.tolist()} см")
        print(f"  Ядро (mu = 1): {core.tolist()} см")
        print(f"  Границі (0 < mu < 1): {bnd.tolist()} см")

    # графік 1: чоловік середнього зросту (п-подібна)
    plt.figure(figsize=(8, 4.5))
    plt.plot(x_dense_avg, pi_approx, color="#27AE60", linewidth=2.2,
             label=f"Апроксимація П(x), RMSE={pi_rmse:.3f}")
    plt.scatter(heights_avg, mu_avg, color="#1E8449", s=60, edgecolors="k", zorder=5,
                label="Експертні оцінки mu(x)")
    plt.title("Нечітка множина 'Чоловік середнього зросту' (П-подібна)")
    plt.xlabel("Зріст (см)")
    plt.ylabel("Ступінь приналежності mu(x)")
    plt.ylim(-0.05, 1.08)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # графік 2: висока (s-подібна) та низька (z-подібна) людина
    plt.figure(figsize=(8, 4.5))
    plt.plot(x_dense_tall, s_approx, color="#2980B9", linewidth=2.2,
             label=f"Висока людина S(x), RMSE={s_rmse:.3f}")
    plt.scatter(heights_tall, mu_tall_norm, color="#1B4F72", s=55, edgecolors="k", zorder=5,
                label="Оцінки Сааті (висока)")
    plt.plot(x_dense_short, z_approx, color="#C0392B", linewidth=2.2,
             label=f"Низька людина Z(x), RMSE={z_rmse:.3f}")
    plt.scatter(heights_short, mu_short_norm, color="#78281F", s=55, edgecolors="k", zorder=5,
                label="Оцінки Сааті (низька)")
    plt.title("Нечіткі множини 'Висока' (S-подібна) та 'Низька' (Z-подібна)")
    plt.xlabel("Зріст (см)")
    plt.ylabel("Ступінь приналежності mu(x)")
    plt.ylim(-0.05, 1.08)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=9)
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
