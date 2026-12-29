import numpy as np

def linear_scores(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return features @ weights

def describe_variance(values: np.ndarray) -> tuple[float, float, float]:
    if values.size < 2:
        raise ValueError("At least two observations are required")
    return float(np.mean(values)), float(np.var(values)), float(np.var(values, ddof=1))

def quadratic_step(w: float, target: float, lr: float) -> float:
    gradient = 2 * (w - target)
    return w - lr * gradient

if __name__ == "__main__":
    features = np.array([[2.0, 3.0], [4.0, 1.0]])
    weights = np.array([0.4, -0.1])
    print(linear_scores(features, weights))
    print(describe_variance(np.array([2.0, 4.0, 6.0])))
    w = quadratic_step(0.0, 3.0, 0.1)
    print(f"updated weight={w:.2f}, loss={(w-3.0)**2:.2f}")
