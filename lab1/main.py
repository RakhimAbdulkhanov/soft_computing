import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# читаєм датасет нерухомості
data_path = os.path.join(os.path.dirname(__file__), "task", "Real_Estate.csv")
df = pd.read_csv(data_path)

# вибираєм ознаки x1-x6 та цільову змінну y
feature_cols = [c for c in df.columns if c.startswith("X")]
target_col = [c for c in df.columns if c.startswith("Y")][0]

X_raw = df[feature_cols].values
y_raw = df[target_col].values.reshape(-1, 1)

# розбиваєм на train і test вибірки
np.random.seed(42)
indices = np.random.permutation(len(X_raw))
train_size = int(len(X_raw) * 0.8)
train_idx, test_idx = indices[:train_size], indices[train_size:]

X_train_raw, X_test_raw = X_raw[train_idx], X_raw[test_idx]
y_train_raw, y_test_raw = y_raw[train_idx], y_raw[test_idx]

# стандартизуєм вхідні ознаки шоб градієнт не стрибав
X_mean = np.mean(X_train_raw, axis=0)
X_std = np.std(X_train_raw, axis=0) + 1e-8

X_train = (X_train_raw - X_mean) / X_std
X_test = (X_test_raw - X_mean) / X_std

# масштабуєм цільову змінну minmax шоб легше зійшлось
y_min = np.min(y_train_raw)
y_max = np.max(y_train_raw)

y_train = (y_train_raw - y_min) / (y_max - y_min)
y_test = (y_test_raw - y_min) / (y_max - y_min)


def sigmoid(z):
    # сигмоїда для прихованого шару
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def sigmoid_derivative(a):
    # похідна через вихід активації
    return a * (1.0 - a)


class NeuralNetworkRegression:
    def __init__(self, input_size, hidden_size, output_size=1, lr=0.05):
        # ініціалізуєм ваги за методом ксав'є
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))
        self.lr = lr

    def forward(self, X):
        # пряме розповсюдження
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = sigmoid(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.Z2  # лінійний вихід для регресії
        return self.A2

    def compute_loss(self, y_pred, y_true):
        # середньоквадратична похибка mse
        m = y_true.shape[0]
        return (1.0 / (2.0 * m)) * np.sum((y_pred - y_true) ** 2)

    def backward(self, X, y_true):
        # зворотне поширення помилки та розрахунок похідних
        m = y_true.shape[0]
        dZ2 = self.A2 - y_true
        dW2 = (1.0 / m) * np.dot(self.A1.T, dZ2)
        db2 = (1.0 / m) * np.sum(dZ2, axis=0, keepdims=True)

        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * sigmoid_derivative(self.A1)
        dW1 = (1.0 / m) * np.dot(X.T, dZ1)
        db1 = (1.0 / m) * np.sum(dZ1, axis=0, keepdims=True)

        # оновлення ваг градієнтним спуском
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    def train(self, X, y, epochs=2500):
        # цикл тренування з фіксацією лосу
        loss_history = []
        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = self.compute_loss(y_pred, y)
            loss_history.append(loss)
            self.backward(X, y)
        return loss_history

    def predict(self, X):
        # передбачення та повернення до реальних одиниць ціни
        norm_pred = self.forward(X)
        return norm_pred * (y_max - y_min) + y_min


# порівняння різної кількості нейронів у прихованому шарі
hidden_sizes = [4, 8, 16, 32]
epochs = 2500
results = {}

print("Dataset size:", len(df))
print("Train set:", len(X_train), "Test set:", len(X_test))
print("\nTraining models with different hidden sizes:")

best_model = None
best_r2 = -float("inf")
best_size = None

for hs in hidden_sizes:
    nn = NeuralNetworkRegression(input_size=X_train.shape[1], hidden_size=hs, lr=0.08)
    history = nn.train(X_train, y_train, epochs=epochs)
    preds = nn.predict(X_test)

    mse = np.mean((preds - y_test_raw) ** 2)
    mae = np.mean(np.abs(preds - y_test_raw))
    r2 = 1.0 - (np.sum((preds - y_test_raw) ** 2) / np.sum((y_test_raw - np.mean(y_test_raw)) ** 2))

    results[hs] = {
        "history": history,
        "preds": preds,
        "mse": mse,
        "mae": mae,
        "r2": r2,
        "model": nn
    }
    print(f"Hidden neurons: {hs:2d} | MSE: {mse:7.2f} | MAE: {mae:5.2f} | R2: {r2:5.3f}")

    if r2 > best_r2:
        best_r2 = r2
        best_model = nn
        best_size = hs

print(f"\nBest architecture: {best_size} neurons (R2 = {best_r2:.3f})")

# візуалізація кривих навчання та прогнозу
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for hs in hidden_sizes:
    plt.plot(results[hs]["history"], label=f"hidden={hs} (R2={results[hs]['r2']:.2f})")
plt.title("Крива навчання (MSE loss vs epochs)")
plt.xlabel("Епохи")
plt.ylabel("Втрати (Loss)")
plt.grid(True, alpha=0.3)
plt.legend()

plt.subplot(1, 2, 2)
best_preds = results[best_size]["preds"]
plt.scatter(y_test_raw, best_preds, color="#1f77b4", alpha=0.7, edgecolors="k", label="Прогнози")
min_val = min(np.min(y_test_raw), np.min(best_preds))
max_val = max(np.max(y_test_raw), np.max(best_preds))
plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ідеальна відповідність y=x")
plt.title(f"Фактична vs прогнозована ціна (hidden={best_size})")
plt.xlabel("Фактична ціна Y")
plt.ylabel("Прогнозована ціна Y")
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()
plt.show()
