"""
Test all three k-means methods: second_derivative, plateau, and fixed
Demonstrates the tunable parameters and exception handling
"""

import numpy as np
import matplotlib.pyplot as plt
from adaptive_kmeans import AdaptiveKMeans


def generate_sample1_data(random_state=42):
    """Generate Sample 1 data (5 natural clusters)"""
    np.random.seed(random_state)
    
    cluster_params = [
        {'center': [2, 3], 'size': 30, 'std': 0.5},
        {'center': [8, 2], 'size': 25, 'std': 0.4},
        {'center': [5, 8], 'size': 35, 'std': 0.6},
        {'center': [1, 10], 'size': 20, 'std': 0.3},
        {'center': [9, 8], 'size': 28, 'std': 0.5},
    ]
    
    data = []
    for params in cluster_params:
        cluster_data = np.random.normal(
            loc=params['center'],
            scale=params['std'],
            size=(params['size'], 2)
        )
        data.append(cluster_data)
    
    data = np.vstack(data)
    np.random.shuffle(data)
    return data


def generate_sample2_data(random_state=123):
    """Generate Sample 2 data (4 tight clusters in grid)"""
    np.random.seed(random_state)
    
    cluster_params = [
        {'center': [0, 0], 'size': 40, 'std': 0.3},
        {'center': [10, 0], 'size': 45, 'std': 0.35},
        {'center': [0, 10], 'size': 38, 'std': 0.4},
        {'center': [10, 10], 'size': 42, 'std': 0.32},
    ]
    
    data = []
    for params in cluster_params:
        cluster_data = np.random.normal(
            loc=params['center'],
            scale=params['std'],
            size=(params['size'], 2)
        )
        data.append(cluster_data)
    
    data = np.vstack(data)
    np.random.shuffle(data)
    return data


def test_method(data, sample_name, method, k_value=None, plateau_threshold=0.1):
    """
    Test a specific method and print results
    """
    print(f"\n{'='*70}")
    print(f"Testing {sample_name} with method: '{method}'")
    print(f"{'='*70}")
    
    try:
        if method == 'plateau':
            kmeans = AdaptiveKMeans(
                random_state=42,
                max_k=10,
                method=method,
                plateau_threshold=plateau_threshold
            )
        elif method == 'fixed':
            kmeans = AdaptiveKMeans(
                random_state=42,
                max_k=10,
                method=method,
                k_value=k_value
            )
        else:  # second_derivative
            kmeans = AdaptiveKMeans(
                random_state=42,
                max_k=10,
                method=method
            )
        
        kmeans.fit(data)
        results = kmeans.get_results()
        
        print(f"Method Used: {kmeans.method_used}")
        print(f"Detected k: {results['k']}")
        print(f"Data points: {len(data)}")
        print(f"\nCluster Centers:")
        for i, center in enumerate(results['centers']):
            cluster_size = np.sum(results['labels'] == i)
            print(f"  Cluster {i+1}: [{center[0]:7.4f}, {center[1]:7.4f}] - {cluster_size} points")
        
        print(f"\nStandard Deviations:")
        for i, std_dev in enumerate(results['std_devs']):
            print(f"  Cluster {i+1}: [X={std_dev[0]:.4f}, Y={std_dev[1]:.4f}]")
        
        return kmeans, results
        
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        return None, None


def visualize_comparison(data, results_dict, sample_name, output_path):
    """
    Visualize results from all three methods side by side
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    methods = ['second_derivative', 'plateau', 'fixed_5']
    
    for idx, (ax, method) in enumerate(zip(axes, methods)):
        if method not in results_dict or results_dict[method] is None:
            ax.text(0.5, 0.5, f'Method Failed\n({method})', 
                   ha='center', va='center', fontsize=12)
            ax.set_title(f'{method}', fontsize=12, fontweight='bold')
            continue
        
        results = results_dict[method]
        colors = plt.cm.tab10(np.linspace(0, 1, results['k']))
        
        # Plot clusters
        for i in range(results['k']):
            mask = results['labels'] == i
            ax.scatter(data[mask, 0], data[mask, 1], c=[colors[i]], 
                      label=f'C{i+1}', alpha=0.6, s=30)
        
        # Plot centers
        ax.scatter(results['centers'][:, 0], results['centers'][:, 1], 
                  c='red', marker='X', s=200, edgecolors='black', linewidth=2, zorder=5)
        
        ax.set_xlabel('X', fontsize=10)
        ax.set_ylabel('Y', fontsize=10)
        ax.set_title(f'{method} (k={results["k"]})', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'K-Means Comparison - {sample_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to {output_path}")
    plt.close()


def main():
    """Main test function"""
    
    print("\n" + "=" * 70)
    print("ADAPTIVE K-MEANS: TESTING ALL THREE METHODS")
    print("=" * 70)
    
    # Generate data
    print("\nGenerating test data...")
    sample1_data = generate_sample1_data()
    sample2_data = generate_sample2_data()
    print(f"Sample 1: {len(sample1_data)} points")
    print(f"Sample 2: {len(sample2_data)} points")
    
    # ==================== SAMPLE 1 TESTS ====================
    print("\n\n" + "#" * 70)
    print("# SAMPLE 1: 5 Natural Clusters (Loose)")
    print("#" * 70)
    
    sample1_results = {}
    
    # Test 1: Second Derivative
    kmeans, results = test_method(sample1_data, "Sample 1", "second_derivative")
    sample1_results['second_derivative'] = results
    
    # Test 2: Plateau (10% threshold)
    kmeans, results = test_method(sample1_data, "Sample 1", "plateau", plateau_threshold=0.1)
    sample1_results['plateau'] = results
    
    # Test 3: Fixed k=5
    kmeans, results = test_method(sample1_data, "Sample 1", "fixed", k_value=5)
    sample1_results['fixed_5'] = results
    
    # Visualize Sample 1
    visualize_comparison(sample1_data, sample1_results, "Sample 1", 
                        "comparison_sample1.png")
    
    # ==================== SAMPLE 2 TESTS ====================
    print("\n\n" + "#" * 70)
    print("# SAMPLE 2: 4 Tight Clusters (Grid)")
    print("#" * 70)
    
    sample2_results = {}
    
    # Test 1: Second Derivative
    kmeans, results = test_method(sample2_data, "Sample 2", "second_derivative")
    sample2_results['second_derivative'] = results
    
    # Test 2: Plateau (10% threshold)
    kmeans, results = test_method(sample2_data, "Sample 2", "plateau", plateau_threshold=0.1)
    sample2_results['plateau'] = results
    
    # Test 3: Fixed k=4
    kmeans, results = test_method(sample2_data, "Sample 2", "fixed", k_value=4)
    sample2_results['fixed_5'] = results
    
    # Visualize Sample 2
    visualize_comparison(sample2_data, sample2_results, "Sample 2", 
                        "comparison_sample2.png")
    
    # ==================== EXCEPTION HANDLING TESTS ====================
    print("\n\n" + "#" * 70)
    print("# EXCEPTION HANDLING TESTS")
    print("#" * 70)
    
    # Test 1: Invalid method
    print("\n" + "=" * 70)
    print("Test 1: Invalid method parameter")
    print("=" * 70)
    try:
        kmeans = AdaptiveKMeans(method='invalid_method')
        kmeans.fit(sample1_data)
    except ValueError as e:
        print(f"✓ Caught ValueError: {e}")
    
    # Test 2: Fixed k exceeds data points
    print("\n" + "=" * 70)
    print("Test 2: Fixed k exceeds number of data points")
    print("=" * 70)
    try:
        kmeans = AdaptiveKMeans(method='fixed', k_value=1000)
        kmeans.fit(sample1_data)
    except ValueError as e:
        print(f"✓ Caught ValueError: {e}")
    
    # Test 3: Fixed k is negative
    print("\n" + "=" * 70)
    print("Test 3: Fixed k is negative")
    print("=" * 70)
    try:
        kmeans = AdaptiveKMeans(method='fixed', k_value=-5)
        kmeans.fit(sample1_data)
    except ValueError as e:
        print(f"✓ Caught ValueError: {e}")
    
    # Test 4: Fixed k is not integer
    print("\n" + "=" * 70)
    print("Test 4: Fixed k is not an integer")
    print("=" * 70)
    try:
        kmeans = AdaptiveKMeans(method='fixed', k_value=3.5)
        kmeans.fit(sample1_data)
    except TypeError as e:
        print(f"✓ Caught TypeError: {e}")
    
    # Test 5: Fixed k is None (warning case)
    print("\n" + "=" * 70)
    print("Test 5: Fixed k is None (should use max_k with warning)")
    print("=" * 70)
    try:
        kmeans = AdaptiveKMeans(method='fixed', k_value=None, max_k=10)
        kmeans.fit(sample1_data)
        results = kmeans.get_results()
        print(f"✓ Fallback to max_k: k={results['k']}")
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
    
    # Test 6: Fixed k exceeds max_k (warning case)
    print("\n" + "=" * 70)
    print("Test 6: Fixed k exceeds max_k (should use max_k with warning)")
    print("=" * 70)
    try:
        kmeans = AdaptiveKMeans(method='fixed', k_value=15, max_k=10)
        kmeans.fit(sample1_data)
        results = kmeans.get_results()
        print(f"✓ Fallback to max_k: k={results['k']}")
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
    
    print("\n\n" + "=" * 70)
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
