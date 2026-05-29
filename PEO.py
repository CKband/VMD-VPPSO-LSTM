import math
from collections import Counter

import numpy as np


def permutation_entropy(signal, order=3, delay=1, normalize=True):
    """
    Calculate Bandt-Pompe permutation entropy for a one-dimensional signal.
    """
    signal = np.asarray(signal, dtype=float).reshape(-1)
    if order < 2:
        raise ValueError("order must be greater than or equal to 2")
    if delay < 1:
        raise ValueError("delay must be greater than or equal to 1")

    n_patterns = len(signal) - delay * (order - 1)
    if n_patterns <= 0:
        return 0.0

    patterns = []
    for i in range(n_patterns):
        window = signal[i:i + delay * order:delay]
        patterns.append(tuple(np.argsort(window, kind="mergesort")))

    counts = np.asarray(list(Counter(patterns).values()), dtype=float)
    probabilities = counts / counts.sum()
    entropy = -np.sum(probabilities * np.log(probabilities))

    if not normalize:
        return float(entropy)

    max_entropy = math.log(math.factorial(order))
    if max_entropy == 0:
        return 0.0
    return float(entropy / max_entropy)


def PEO(
    signal,
    vmd_func,
    alpha,
    tau,
    DC,
    init,
    tol,
    k_min=2,
    k_max=10,
    threshold=0.6,
    order=3,
    delay=1,
    verbose=True,
):
    """
    Permutation Entropy Optimization for selecting VMD decomposition level K.

    K is increased from k_min. If any IMF's normalized permutation entropy is
    greater than the threshold, the current decomposition is treated as
    over-decomposition and K - 1 is returned.
    """
    signal = np.asarray(signal, dtype=float).reshape(-1)
    if len(signal) == 0:
        raise ValueError("signal must not be empty")
    if k_min < 1:
        raise ValueError("k_min must be greater than or equal to 1")
    if k_max < k_min:
        raise ValueError("k_max must be greater than or equal to k_min")

    history = []
    for k in range(k_min, k_max + 1):
        modes, _, _ = vmd_func(signal, alpha, tau, k, DC, init, tol)
        entropies = [
            permutation_entropy(mode, order=order, delay=delay, normalize=True)
            for mode in modes
        ]
        history.append({"K": k, "permutation_entropy": entropies})

        if verbose:
            pe_values = ", ".join(f"{value:.4f}" for value in entropies)
            print(f"PEO K={k}, PE=[{pe_values}]")

        if any(value > threshold for value in entropies):
            selected_k = max(k_min, k - 1)
            if verbose:
                print(
                    f"PEO stopped at K={k}; selected K={selected_k} "
                    f"(threshold={threshold})"
                )
            return selected_k, history

    if verbose:
        print(f"PEO reached k_max={k_max}; selected K={k_max}")
    return k_max, history
