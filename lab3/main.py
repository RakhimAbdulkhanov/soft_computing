import numpy as np
import matplotlib.pyplot as plt


# z-подібна функція приналежності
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


# s-подібна функція приналежності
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


# п-подібна функція для додаткової множини C (середній зріст)
def pi_membership(x, a, b, c, d):
    return np.minimum(s_membership(x, a, b), z_membership(x, c, d))


# базові операції над нечіткими множинами
def fuzzy_complement(mu):
    return 1.0 - mu


def fuzzy_intersection(mu_a, mu_b):
    return np.minimum(mu_a, mu_b)


def fuzzy_union(mu_a, mu_b):
    return np.maximum(mu_a, mu_b)


def fuzzy_difference(mu_a, mu_b):
    # різниця A \ B = A перетин не B
    return np.minimum(mu_a, 1.0 - mu_b)


def fuzzy_sym_difference(mu_a, mu_b):
    # симетрична різниця (A \ B) U (B \ A)
    return np.maximum(fuzzy_difference(mu_a, mu_b), fuzzy_difference(mu_b, mu_a))


def fuzzy_concentrate(mu):
    return mu ** 2


def fuzzy_dilate(mu):
    return np.sqrt(mu)


def main():
    # універсум зросту [150, 200] см
    x = np.linspace(150.0, 200.0, 501)

    # задаєм A (низька), B (висока) і C (середня для перевірки властивостей)
    mu_a = z_membership(x, 155.0, 180.0)
    mu_b = s_membership(x, 170.0, 195.0)
    mu_c = pi_membership(x, 158.0, 170.0, 180.0, 192.0)

    # рахуєм всі операції для висловлювань і різниць
    mu_a_and_b = fuzzy_intersection(mu_a, mu_b)
    mu_a_or_b = fuzzy_union(mu_a, mu_b)
    mu_not_b = fuzzy_complement(mu_b)
    mu_dil_a = fuzzy_dilate(mu_a)
    mu_con_b = fuzzy_concentrate(mu_b)
    mu_diff_ab = fuzzy_difference(mu_a, mu_b)
    mu_sym_ab = fuzzy_sym_difference(mu_a, mu_b)

    # виводим значення в контрольних точках зросту
    sample_heights = [155, 165, 175, 185, 195]
    print("Значення функцій приналежності в контрольних точках:")
    print(f"{'Зріст':>5} | {'A':>5} | {'B':>5} | {'A&B':>5} | {'A|B':>5} | {'!B':>5} | {'DIL(A)':>6} | {'CON(B)':>6} | {'A\\B':>5} | {'A^B':>5}")
    for h in sample_heights:
        idx = int(round((h - 150.0) / 0.1))
        print(
            f"{h:5d} | {mu_a[idx]:5.3f} | {mu_b[idx]:5.3f} | {mu_a_and_b[idx]:5.3f} | "
            f"{mu_a_or_b[idx]:5.3f} | {mu_not_b[idx]:5.3f} | {mu_dil_a[idx]:6.3f} | "
            f"{mu_con_b[idx]:6.3f} | {mu_diff_ab[idx]:5.3f} | {mu_sym_ab[idx]:5.3f}"
        )

    # перевіряєм основні алгебраїчні властивості
    properties = [
        ("Комутативність перетину (A n B = B n A)",
         fuzzy_intersection(mu_a, mu_b),
         fuzzy_intersection(mu_b, mu_a)),
        ("Комутативність об'єднання (A U B = B U A)",
         fuzzy_union(mu_a, mu_b),
         fuzzy_union(mu_b, mu_a)),
        ("Асоціативність перетину ((A n B) n C = A n (B n C))",
         fuzzy_intersection(fuzzy_intersection(mu_a, mu_b), mu_c),
         fuzzy_intersection(mu_a, fuzzy_intersection(mu_b, mu_c))),
        ("Асоціативність об'єднання ((A U B) U C = A U (B U C))",
         fuzzy_union(fuzzy_union(mu_a, mu_b), mu_c),
         fuzzy_union(mu_a, fuzzy_union(mu_b, mu_c))),
        ("Дистрибутивність перетину (A n (B U C) = (A n B) U (A n C))",
         fuzzy_intersection(mu_a, fuzzy_union(mu_b, mu_c)),
         fuzzy_union(fuzzy_intersection(mu_a, mu_b), fuzzy_intersection(mu_a, mu_c))),
        ("Дистрибутивність об'єднання (A U (B n C) = (A U B) n (A U C))",
         fuzzy_union(mu_a, fuzzy_intersection(mu_b, mu_c)),
         fuzzy_intersection(fuzzy_union(mu_a, mu_b), fuzzy_union(mu_a, mu_c))),
        ("Інволюція (not(not(A)) = A)",
         fuzzy_complement(fuzzy_complement(mu_a)),
         mu_a),
        ("Інволюція (not(not(B)) = B)",
         fuzzy_complement(fuzzy_complement(mu_b)),
         mu_b),
        ("Закон де Моргана 1 (not(A U B) = not(A) n not(B))",
         fuzzy_complement(fuzzy_union(mu_a, mu_b)),
         fuzzy_intersection(fuzzy_complement(mu_a), fuzzy_complement(mu_b))),
        ("Закон де Моргана 2 (not(A n B) = not(A) U not(B))",
         fuzzy_complement(fuzzy_intersection(mu_a, mu_b)),
         fuzzy_union(fuzzy_complement(mu_a), fuzzy_complement(mu_b))),
    ]

    print("\nПеревірка властивостей операцій над нечіткими множинами:")
    for name, lhs, rhs in properties:
        max_diff = float(np.max(np.abs(lhs - rhs)))
        ok = np.allclose(lhs, rhs, atol=1e-12)
        status = "виконується" if ok else "НЕ виконується"
        print(f"  {name}: max |LHS - RHS| = {max_diff:.2e} -> {status}")

    # графік 1: вихідні нечіткі множини A і B
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, mu_a, "b-", linewidth=2.2, label="A: низька людина Z(x; 155, 180)")
    plt.plot(x, mu_b, "r-", linewidth=2.2, label="B: висока людина S(x; 170, 195)")
    plt.title("Вихідні нечіткі множини A та B на універсумі [150, 200]")
    plt.xlabel("Зріст (см)")
    plt.ylabel("Ступінь приналежності mu(x)")
    plt.ylim(-0.05, 1.08)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # графік 2: різниця та симетрична різниця
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, mu_diff_ab, color="#1f77b4", linewidth=2.2, label="Різниця A \\ B")
    plt.plot(x, mu_sym_ab, color="#9467bd", linewidth=2.2, linestyle="--", label="Симетрична різниця A △ B")
    plt.title("Різниця та симетрична різниця нечітких множин A і B")
    plt.xlabel("Зріст (см)")
    plt.ylabel("Ступінь приналежності mu(x)")
    plt.ylim(-0.05, 1.08)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # графік 3: висловлювання з пункту 3
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    statements = [
        ("Низька і висока людина (A ∩ B)", mu_a_and_b, "#2ca02c"),
        ("Низька або висока людина (A ∪ B)", mu_a_or_b, "#d62728"),
        ("Не висока людина (¬B)", mu_not_b, "#ff7f0e"),
        ("Злегка низька людина (DIL(A))", mu_dil_a, "#1f77b4"),
        ("Дуже висока людина (CON(B))", mu_con_b, "#8c564b"),
    ]
    for ax, (title, vals, color) in zip(axes.flat, statements):
        ax.plot(x, mu_a, color="gray", linestyle=":", linewidth=1.2, alpha=0.6, label="A")
        ax.plot(x, mu_b, color="gray", linestyle="--", linewidth=1.2, alpha=0.6, label="B")
        ax.plot(x, vals, color=color, linewidth=2.3, label="Результат")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Зріст (см)")
        ax.set_ylabel("mu(x)")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    plt.suptitle("Функції приналежності для заданих лінгвістичних висловлювань", fontsize=12)
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
