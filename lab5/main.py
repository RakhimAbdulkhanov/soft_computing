import numpy as np
import matplotlib.pyplot as plt


# максимінна композиція двох квадратних матриць A o B
def max_min_compose(A, B):
    n = A.shape[0]
    res = np.zeros((n, n))
    for i in range(n):
        for k in range(n):
            mins = np.minimum(A[i, :], B[:, k])
            res[i, k] = np.max(mins)
    return res


def is_reflexive(Q):
    n = Q.shape[0]
    for i in range(n):
        if Q[i, i] != 1.0:
            return False
    return True


def is_symmetric(Q):
    n = Q.shape[0]
    for i in range(n):
        for j in range(n):
            if Q[i, j] != Q[j, i]:
                return False
    return True


# перевірка max-min транзитивності (Q o Q <= Q)
def is_transitive(Q):
    Q2 = max_min_compose(Q, Q)
    n = Q.shape[0]
    for i in range(n):
        for j in range(n):
            if Q2[i, j] > Q[i, j]:
                return False
    return True


# транзитивне замикання Q* = Q U Q^2 U ... U Q^k
def transitive_closure(Q):
    current = Q.copy()
    power = 1
    while True:
        composed = max_min_compose(current, Q)
        next_mat = np.maximum(current, composed)
        if np.array_equal(next_mat, current):
            break
        current = next_mat
        power += 1
    return current, power


# рахуємо метрики ефективності без головної діагоналі
def calc_metrics(Q, Q_star):
    n = Q.shape[0]
    vals_before = []
    vals_after = []
    strong_count = 0
    for i in range(n):
        for j in range(n):
            if i != j:
                vals_before.append(Q[i, j])
                vals_after.append(Q_star[i, j])
                if Q_star[i, j] >= 0.6:
                    strong_count += 1
    mean_before = float(np.mean(vals_before))
    mean_after = float(np.mean(vals_after))
    min_after = float(np.min(vals_after))
    strong_pct = strong_count / len(vals_after) * 100
    return mean_before, mean_after, min_after, strong_pct


def print_matrix(title, mat, labels):
    print(f"\n{title}:")
    header = f"{'':6s}"
    for lbl in labels:
        header += f"{lbl:>7s}"
    print(header)
    for i in range(len(labels)):
        line = f"{labels[i]:6s}"
        for j in range(len(labels)):
            line += f"{mat[i, j]:7.2f}"
        print(line)


def draw_heatmap(fig, ax, mat, labels, title):
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title(title, fontsize=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            text_color = "white" if mat[i, j] > 0.6 else "black"
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", color=text_color, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def main():
    # сукупність 1: академічна група студентів (дві компанії з надійним містком x3-x4)
    labels_1 = ["x1", "x2", "x3", "x4", "x5", "x6"]
    Q1 = np.array([
        [1.0, 0.9, 0.5, 0.0, 0.0, 0.0],
        [0.9, 1.0, 0.8, 0.2, 0.4, 0.0],
        [0.5, 0.8, 1.0, 0.7, 0.2, 0.0],
        [0.0, 0.2, 0.7, 1.0, 0.8, 0.5],
        [0.0, 0.4, 0.2, 0.8, 1.0, 0.9],
        [0.0, 0.0, 0.0, 0.5, 0.9, 1.0],
    ])

    # сукупність 2: робочий колектив з двох відділів зі слабким зв'язком y3-y4
    labels_2 = ["y1", "y2", "y3", "y4", "y5", "y6"]
    Q2 = np.array([
        [1.0, 0.9, 0.7, 0.0, 0.0, 0.0],
        [0.9, 1.0, 0.8, 0.0, 0.0, 0.0],
        [0.7, 0.8, 1.0, 0.3, 0.1, 0.0],
        [0.0, 0.0, 0.3, 1.0, 0.8, 0.6],
        [0.0, 0.0, 0.1, 0.8, 1.0, 0.9],
        [0.0, 0.0, 0.0, 0.6, 0.9, 1.0],
    ])

    groups = [
        ("Академічна група студентів", Q1, labels_1),
        ("Робочий колектив (два відділи)", Q2, labels_2),
    ]

    closures = []
    powers = []
    metrics_list = []

    for name, Q, labels in groups:
        refl = is_reflexive(Q)
        sym = is_symmetric(Q)
        trans_before = is_transitive(Q)

        Q_star, power = transitive_closure(Q)
        trans_after = is_transitive(Q_star)

        mean_b, mean_a, min_a, strong_pct = calc_metrics(Q, Q_star)
        closures.append(Q_star)
        powers.append(power)
        metrics_list.append((mean_b, mean_a, min_a, strong_pct))

        print(f"=== {name} ===")
        print(f"Рефлексивність: {refl}, симетричність: {sym}")
        print(f"Транзитивність до замикання: {trans_before}, після замикання: {trans_after}")
        print(f"Стабілізація досягнута на степені Q^{power}")
        print_matrix("Вихідне відношення Q", Q, labels)
        print_matrix("Транзитивне замикання Q*", Q_star, labels)
        print(f"Середня ефективність: {mean_b:.3f} -> {mean_a:.3f} (приріст +{mean_a - mean_b:.3f})")
        print(f"Мінімальний зв'язок у Q*: {min_a:.2f} | Частка сильних пар (>= 0.6): {strong_pct:.1f}%\n")

    # теплові карти Q та Q* для обох сукупностей
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8))
    draw_heatmap(fig, axes[0, 0], Q1, labels_1, "Академічна група: вихідне Q")
    draw_heatmap(fig, axes[0, 1], closures[0], labels_1, f"Академічна група: замикання Q* (Q^{powers[0]})")
    draw_heatmap(fig, axes[1, 0], Q2, labels_2, "Робочий колектив: вихідне Q")
    draw_heatmap(fig, axes[1, 1], closures[1], labels_2, f"Робочий колектив: замикання Q* (Q^{powers[1]})")
    plt.suptitle("Ефективність комунікації до та після транзитивного замикання")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # порівняння ключових показників обох груп
    metric_names = ["Середня в Q", "Середня в Q*", "Мін. зв'язок у Q*"]
    g1_vals = [metrics_list[0][0], metrics_list[0][1], metrics_list[0][2]]
    g2_vals = [metrics_list[1][0], metrics_list[1][1], metrics_list[1][2]]

    x = np.arange(len(metric_names))
    width = 0.35

    plt.figure(figsize=(8.5, 4.6))
    plt.bar(x - width / 2, g1_vals, width, label="Академічна група", color="#2E86C1")
    plt.bar(x + width / 2, g2_vals, width, label="Робочий колектив", color="#E67E22")

    for i in range(len(metric_names)):
        plt.text(x[i] - width / 2, g1_vals[i] + 0.02, f"{g1_vals[i]:.2f}", ha="center", fontsize=9)
        plt.text(x[i] + width / 2, g2_vals[i] + 0.02, f"{g2_vals[i]:.2f}", ha="center", fontsize=9)

    plt.xticks(x, metric_names)
    plt.ylim(0, 1.05)
    plt.ylabel("Ступінь ефективності")
    plt.title("Порівняння показників комунікації у двох сукупностях людей")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
