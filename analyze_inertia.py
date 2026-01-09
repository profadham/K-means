"""
Analyze the inertia values to understand the elbow method objectively
"""

import numpy as np
from adaptive_kmeans import AdaptiveKMeans

# Generate data
np.random.seed(42)
cluster_params = [
    {'center': [2, 3], 'size': 30, 'std': 0.5},
    {'center': [8, 2], 'size': 25, 'std': 0.4},
    {'center': [5, 8], 'size': 35, 'std': 0.6},
    {'center': [1, 10], 'size': 20, 'std': 0.3},
    {'center': [9, 8], 'size': 28, 'std': 0.5},
]
data = []
for params in cluster_params:
    cluster_data = np.random.normal(loc=params['center'], scale=params['std'], size=(params['size'], 2))
    data.append(cluster_data)
data = np.vstack(data)
np.random.shuffle(data)

# Test different k values and show inertias
kmeans = AdaptiveKMeans(random_state=42, max_k=10)
kmeans.fit(data)

print("\n" + "=" * 80)
print("INERTIA ANALYSIS - OBJECTIVE CRITERIA FOR ELBOW METHOD")
print("=" * 80)
print(f"\n{'k':<5} {'Inertia':<15} {'Drop':<15} {'% Drop':<12} {'2nd Deriv':<15}")
print("-" * 80)

inertias = kmeans.inertias
diffs = np.diff(inertias)
second_diffs = np.diff(diffs)

for i, inertia in enumerate(inertias):
    k = i + 1
    if i == 0:
        print(f"{k:<5} {inertia:>14.2f} {'-':<14} {'-':<11} {'-':<14}")
    elif i == 1:
        drop = inertias[i-1] - inertia
        percent = (drop / inertias[i-1]) * 100
        print(f"{k:<5} {inertia:>14.2f} {drop:>14.2f} {percent:>11.1f}% {'-':<14}")
    else:
        drop = inertias[i-1] - inertia
        percent = (drop / inertias[i-1]) * 100
        second_diff = second_diffs[i-2]
        marker = " <-- ELBOW" if k == kmeans.k else ""
        print(f"{k:<5} {inertia:>14.2f} {drop:>14.2f} {percent:>11.1f}% {second_diff:>14.2f}{marker}")

print("\n" + "=" * 80)
print("EXPLANATION OF OBJECTIVE CRITERIA:")
print("=" * 80)
print("""
1. PERCENTAGE DROP: How much inertia decreases when adding one more cluster
   - k=1→2: Large drop (~30-50%) = significant improvement
   - k=3→4: Small drop (~5-10%) = minimal improvement
   - Threshold: If drop < ~10%, likely past the elbow

2. SECOND DERIVATIVE: Rate of change in the drop rate
   - Positive value = drop is increasing (still improving fast)
   - Small/Negative = drop is decreasing (improvements slowing down)
   - The ELBOW = where 2nd derivative is MAXIMUM (biggest positive change)

3. YOUR OBSERVATION about k=5:
   Looking at the data:
""")

print(f"\nCurrent detected elbow: k={kmeans.k}")
print(f"\nAnalyzing why k={kmeans.k} vs k=5:")
print(f"  - k={kmeans.k}: Inertia = {inertias[kmeans.k-1]:.2f}")
print(f"  - k=5: Inertia = {inertias[4]:.2f}")
print(f"  - Reduction from k={kmeans.k} to k=5: {inertias[kmeans.k-1] - inertias[4]:.2f} ({((inertias[kmeans.k-1] - inertias[4]) / inertias[kmeans.k-1] * 100):.1f}%)")

print("\n" + "=" * 80)
