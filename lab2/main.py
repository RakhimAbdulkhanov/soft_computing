import numpy as np
import matplotlib.pyplot as plt

# завдання 1: статистичне опитування експертів для нечіткої множини "чоловік середнього зросту"
heights_avg = np.arange(150, 205, 5)  # 150, 155, ..., 200 см
n_heights = len(heights_avg)

# оцінки 6 експертів (1 - належить до середнього зросту, 0 - ні)
expert_ratings = np.array([
    [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],  # експерт 1: 170-180
    [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0],  # експерт 2: 165-185
    [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],  # експерт 3: 170-180
    [0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0],  # експерт 4: 160-180
    [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0],  # експерт 5: 165-185
    [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],  # експерт 6: 170-180
])

k_experts = expert_ratings.shape[0]

# розрахунок ступеня приналежності за частотною формулою
mu_avg_raw = np.sum(expert_ratings, axis=0) / k_experts

# перевірка на субнормальність та нормалізація
sup_mu = np.max(mu_avg_raw)
mu_avg = mu_avg_raw / sup_mu if sup_mu > 0 else mu_avg_raw


# п-подібна функція приналежності
def pi_membership(x, a, b, c, d):
    res = np.zeros_like(x, dtype=float)
    for i, val in enumerate(x):
        if val <= a or val >= d:
            res[i] = 0.0
        elif a < val <= (a + b) / 2:
            res[i] = 2.0 * ((val - a) / (b - a)) ** 2
        elif (a + b) / 2 < val <= b:
            res[i] = 1.0 - 2.0 * ((val - b) / (b - a)) ** 2
        elif b < val <= c:
            res[i] = 1.0
        elif c < val <= (c + d) / 2:
            res[i] = 1.0 - 2.0 * ((val - c) / (d - c)) ** 2
        elif (c + d) / 2 < val < d:
            res[i] = 2.0 * ((val - d) / (d - c)) ** 2
    return res


# апроксимуєм нечітку множину середнього зросту
x_dense_avg = np.linspace(150, 200, 200)
# параметри: a=155 (початок), b=172 (вихід на плато), c=178 (спад), d=190 (кінець)
pi_approx = pi_membership(x_dense_avg, 155, 170, 177, 190)

print("Завдання 1: Чоловік середнього зросту")
for h, m in zip(heights_avg, mu_avg):
    print(f"Зріст: {h:3d} см -> Ступінь приналежності mu: {m:.3f}")

# завдання 2: матриці попарних порівнянь за шкалою сааті (1-9)
# а) висока людина (170..200 см)
heights_tall = np.array([170, 175, 180, 185, 190, 195, 200])
n_tall = len(heights_tall)

# будуєм обернено-симетричну матрицю порівнянь
A_tall = np.array([
    [1.0, 1/3, 1/5, 1/7, 1/8, 1/9, 1/9],
    [3.0, 1.0, 1/3, 1/5, 1/7, 1/8, 1/9],
    [5.0, 3.0, 1.0, 1/3, 1/5, 1/7, 1/8],
    [7.0, 5.0, 3.0, 1.0, 1/3, 1/5, 1/7],
    [8.0, 7.0, 5.0, 3.0, 1.0, 1/3, 1/5],
    [9.0, 8.0, 7.0, 5.0, 3.0, 1.0, 1/3],
    [9.0, 9.0, 8.0, 7.0, 5.0, 3.0, 1.0],
])

# метод геометричного середнього для власного вектора
geom_tall = np.prod(A_tall, axis=1) ** (1.0 / n_tall)
mu_tall = geom_tall / np.sum(geom_tall)
mu_tall_norm = mu_tall / np.max(mu_tall)


# s-подібна функція приналежності для високої людини
def s_membership(x, a, b, c):
    res = np.zeros_like(x, dtype=float)
    for i, val in enumerate(x):
        if val <= a:
            res[i] = 0.0
        elif a < val <= b:
            res[i] = 2.0 * ((val - a) / (c - a)) ** 2
        elif b < val < c:
            res[i] = 1.0 - 2.0 * ((c - val) / (c - a)) ** 2
        else:
            res[i] = 1.0
    return res


x_dense_tall = np.linspace(165, 205, 200)
s_approx = s_membership(x_dense_tall, 168, 185, 200)

# б) низька людина (150..180 см)
heights_short = np.array([150, 155, 160, 165, 170, 175, 180])
n_short = len(heights_short)

A_short = np.array([
    [1.0, 3.0, 5.0, 7.0, 8.0, 9.0, 9.0],
    [1/3, 1.0, 3.0, 5.0, 7.0, 8.0, 9.0],
    [1/5, 1/3, 1.0, 3.0, 5.0, 7.0, 8.0],
    [1/7, 1/5, 1/3, 1.0, 3.0, 5.0, 7.0],
    [1/8, 1/7, 1/5, 1/3, 1.0, 3.0, 5.0],
    [1/9, 1/8, 1/7, 1/5, 1/3, 1.0, 3.0],
    [1/9, 1/9, 1/8, 1/7, 1/5, 1/3, 1.0],
])

geom_short = np.prod(A_short, axis=1) ** (1.0 / n_short)
mu_short = geom_short / np.sum(geom_short)
mu_short_norm = mu_short / np.max(mu_short)


# z-подібна функція приналежності для низької людини
def z_membership(x, a, b, c):
    res = np.zeros_like(x, dtype=float)
    for i, val in enumerate(x):
        if val <= a:
            res[i] = 1.0
        elif a < val <= b:
            res[i] = 1.0 - 2.0 * ((val - a) / (c - a)) ** 2
        elif b < val < c:
            res[i] = 2.0 * ((c - val) / (c - a)) ** 2
        else:
            res[i] = 0.0
    return res


x_dense_short = np.linspace(145, 185, 200)
z_approx = z_membership(x_dense_short, 150, 165, 180)


# функція для знаходження носія, ядра та границь
def find_fuzzy_properties(heights, mu_norm):
    support = heights[mu_norm > 0.05]  # носій (mu > 0)
    core = heights[mu_norm >= 0.95]     # ядро (mu = 1)
    boundary = heights[(mu_norm > 0.05) & (mu_norm < 0.95)]  # границі (0 < mu < 1)
    return support, core, boundary


sup_t, core_t, bnd_t = find_fuzzy_properties(heights_tall, mu_tall_norm)
sup_s, core_s, bnd_s = find_fuzzy_properties(heights_short, mu_short_norm)

print("\nВластивості нечіткої множини 'Висока людина':")
print(f"Носій (support): {sup_t} см")
print(f"Ядро (core): {core_t} см")
print(f"Границі (boundary): {bnd_t} см")

print("\nВластивості нечіткої множини 'Низька людина':")
print(f"Носій (support): {sup_s} см")
print(f"Ядро (core): {core_s} см")
print(f"Границі (boundary): {bnd_s} см")

# графічна візуалізація функцій приналежності
plt.figure(figsize=(14, 5))

# підграфік 1: середня людина (п-подібна)
plt.subplot(1, 2, 1)
plt.plot(x_dense_avg, pi_approx, "g-", linewidth=2.2, label="Апроксимація П(x)")
plt.scatter(heights_avg, mu_avg, color="#27AE60", s=60, edgecolors="k", zorder=5, label="Експертні оцінки mu(x)")
plt.title("Нечітка множина 'Чоловік середнього зросту' (П-подібна)")
plt.xlabel("Зріст (см)")
plt.ylabel("Ступінь приналежності mu")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()

# підграфік 2: висока та низька людина (s- та z-подібні)
plt.subplot(1, 2, 2)
plt.plot(x_dense_tall, s_approx, "b-", linewidth=2, label="Висока людина S(x)")
plt.scatter(heights_tall, mu_tall_norm, color="#2980B9", s=50, edgecolors="k", zorder=5)
plt.plot(x_dense_short, z_approx, "r-", linewidth=2, label="Низька людина Z(x)")
plt.scatter(heights_short, mu_short_norm, color="#C0392B", s=50, edgecolors="k", zorder=5)
plt.title("Нечіткі множини 'Висока' (S-подібна) та 'Низька' (Z-подібна)")
plt.xlabel("Зріст (см)")
plt.ylabel("Ступінь приналежності mu")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()

plt.tight_layout()
plt.show()
