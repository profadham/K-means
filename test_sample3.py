"""
Sample 3: Different Dataset - Spiral Pattern with Noise
Tests the adaptive k-means on a challenging non-convex dataset
"""

import numpy as np
import matplotlib.pyplot as plt
from adaptive_kmeans import AdaptiveKMeans


def generate_spiral_data(n_points=200, n_turns=2, noise=0.1, random_state=999):
    """
    Generate synthetic spiral data with clusters.
    This is a challenging dataset with non-convex clusters.
    
    Returns:
    --------
    data : np.ndarray
        Generated 2D data points in spiral pattern
    """
    np.random.seed(random_state)
    
    # Create spiral
    theta = np.linspace(0, n_turns * 2 * np.pi, n_points)
    radius = np.linspace(1, 10, n_points)
    
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    
    # Add noise
    x += np.random.normal(0, noise, n_points)
    y += np.random.normal(0, noise, n_points)
    
    data = np.column_stack([x, y])
    return data


def generate_blob_data(n_clusters=4, n_points_per_cluster=50, random_state=555):
    """
    Generate Gaussian blob clusters with varying sizes and densities.
    
    Returns:
    --------
    data : np.ndarray
        Generated 2D data points
    """
    np.random.seed(random_state)
    
    # Define cluster parameters with varying characteristics
    cluster_params = [
        {'center': [-5, -5], 'size': 40, 'std': 0.6},
        {'center': [5, -5], 'size': 60, 'std': 0.4},
        {'center': [-5, 5], 'size': 35, 'std': 0.8},
        {'center': [5, 5], 'size': 55, 'std': 0.5},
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


def generate_moon_data(n_samples=300, noise=0.1, random_state=777):
    """
    Generate two interleaving half circles (moons dataset).
    Challenging for k-means due to non-convex shapes.
    
    Returns:
    --------
    data : np.ndarray
        Generated 2D data points
    """
    np.random.seed(random_state)
    
    n_samples_half = n_samples // 2
    
    # First moon
    t = np.linspace(0, np.pi, n_samples_half)
    x1 = np.cos(t)
    y1 = np.sin(t)
    
    # Second moon
    x2 = 1.0 - np.cos(t)
    y2 = 0.5 - np.sin(t)
    
    # Combine
    x = np.concatenate([x1, x2])
    y = np.concatenate([y1, y2])
    
    # Add noise
    x += np.random.normal(0, noise, n_samples)
    y += np.random.normal(0, noise, n_samples)
    
    data = np.column_stack([x, y])
    return data


def run_kmeans_test(data, dataset_name, methods_to_test=None):
    """
    Run k-means with specified methods and return results.
    
    Parameters:
    -----------
    data : np.ndarray
        Input data
    dataset_name : str
        Name of dataset for reporting
    methods_to_test : dict
        Methods and parameters to test
        
    Returns:
    --------
    results : dict
        Results for each method
    """
    if methods_to_test is None:
        methods_to_test = {
            'second_derivative': {'method': 'second_derivative'},
            'plateau_10': {'method': 'plateau', 'plateau_threshold': 0.10},
            'plateau_05': {'method': 'plateau', 'plateau_threshold': 0.05},
        }
    
    print(f"\n{'='*70}")
    print(f"Dataset: {dataset_name} ({len(data)} points)")
    print(f"{'='*70}")
    
    results = {}
    
    for test_name, params in methods_to_test.items():
        try:
            kmeans = AdaptiveKMeans(
                random_state=42,
                max_k=10,
                **params
            )
            kmeans.fit(data)
            result = kmeans.get_results()
            results[test_name] = result
            
            print(f"\nMethod: {test_name}")
            print(f"  Detected k: {result['k']}")
            print(f"  Method used: {kmeans.method_used}")
            print(f"  Cluster sizes: {[np.sum(result['labels'] == i) for i in range(result['k'])]}")
            
        except Exception as e:
            print(f"\nMethod: {test_name} - ERROR: {e}")
            results[test_name] = None
    
    return results, kmeans


def visualize_dataset(data, results_dict, dataset_name, output_path):
    """
    Visualize results from all methods for a dataset.
    
    Parameters:
    -----------
    data : np.ndarray
        Input data
    results_dict : dict
        Results from different methods
    dataset_name : str
        Dataset name for title
    output_path : str
        Path to save visualization
    """
    # Count valid results
    valid_methods = [k for k, v in results_dict.items() if v is not None]
    n_methods = len(valid_methods)
    
    fig, axes = plt.subplots(1, n_methods, figsize=(6*n_methods, 5))
    if n_methods == 1:
        axes = [axes]
    
    for ax, method_name in zip(axes, valid_methods):
        results = results_dict[method_name]
        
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
        ax.set_title(f'{method_name}\nk={results["k"]}', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'{dataset_name} - K-Means Clustering Results', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved: {output_path}")
    plt.close()


def save_results(data, results_dict, kmeans, dataset_name, output_path):
    """
    Save detailed results to text file.
    
    Parameters:
    -----------
    data : np.ndarray
        Input data
    results_dict : dict
        Results from different methods
    kmeans : AdaptiveKMeans
        Fitted model for accessing inertias
    dataset_name : str
        Name of dataset
    output_path : str
        Path to save file
    """
    with open(output_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write(f"ADAPTIVE K-MEANS RESULTS - {dataset_name.upper()}\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"Data Points: {len(data)}\n")
        f.write(f"Dimensions: {data.shape[1]}\n")
        f.write(f"Data Range: X[{data[:, 0].min():.4f}, {data[:, 0].max():.4f}], "
                f"Y[{data[:, 1].min():.4f}, {data[:, 1].max():.4f}]\n\n")
        
        # Results summary
        f.write("-" * 70 + "\n")
        f.write("METHOD COMPARISON\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Method':<20} {'k':<5} {'Cluster Sizes':<25}\n")
        f.write("-" * 70 + "\n")
        
        for method_name, result in results_dict.items():
            if result is not None:
                sizes = [np.sum(result['labels'] == i) for i in range(result['k'])]
                sizes_str = str(sizes)[:25]
                f.write(f"{method_name:<20} {result['k']:<5} {sizes_str:<25}\n")
        
        # Inertia analysis
        f.write("\n" + "-" * 70 + "\n")
        f.write("INERTIA ANALYSIS\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'k':<5} {'Inertia':<15} {'Drop':<15} {'% Drop':<12}\n")
        f.write("-" * 70 + "\n")
        
        inertias = kmeans.inertias
        for i, inertia in enumerate(inertias):
            k = i + 1
            if i == 0:
                f.write(f"{k:<5} {inertia:>14.2f} {'-':<14} {'-':<11}\n")
            else:
                drop = inertias[i-1] - inertia
                percent = (drop / inertias[i-1]) * 100 if inertias[i-1] > 0 else 0
                f.write(f"{k:<5} {inertia:>14.2f} {drop:>14.2f} {percent:>11.1f}%\n")
        
        # Detailed results for best method
        f.write("\n" + "-" * 70 + "\n")
        f.write("DETAILED RESULTS - PLATEAU (10%) METHOD\n")
        f.write("-" * 70 + "\n")
        
        if 'plateau_10' in results_dict and results_dict['plateau_10'] is not None:
            result = results_dict['plateau_10']
            
            f.write(f"\nOptimal Clusters: {result['k']}\n\n")
            
            for i in range(result['k']):
                mask = result['labels'] == i
                cluster_data = data[mask]
                
                f.write(f"Cluster {i+1}:\n")
                f.write(f"  Center: ({result['centers'][i][0]:>8.4f}, {result['centers'][i][1]:>8.4f})\n")
                f.write(f"  Std Dev: (X={result['std_devs'][i][0]:.4f}, Y={result['std_devs'][i][1]:.4f})\n")
                f.write(f"  Size: {np.sum(mask)} points ({(np.sum(mask)/len(data)*100):.1f}%)\n")
                f.write(f"  Min: [{cluster_data[:, 0].min():.4f}, {cluster_data[:, 1].min():.4f}]\n")
                f.write(f"  Max: [{cluster_data[:, 0].max():.4f}, {cluster_data[:, 1].max():.4f}]\n\n")
    
    print(f"✓ Results saved: {output_path}")


def main():
    """Main test function for three different datasets."""
    
    print("\n" + "=" * 70)
    print("ADAPTIVE K-MEANS - SAMPLE 3: THREE DIFFERENT DATASETS")
    print("=" * 70)
    
    # Dataset 1: Spiral Pattern
    print("\n" + "#" * 70)
    print("# DATASET 1: SPIRAL PATTERN WITH NOISE")
    print("#" * 70)
    
    spiral_data = generate_spiral_data(n_points=200, n_turns=2, noise=0.15)
    spiral_results, spiral_kmeans = run_kmeans_test(spiral_data, "Spiral Pattern")
    visualize_dataset(spiral_data, spiral_results, "Spiral Pattern", 
                     "sample3_spiral.png")
    save_results(spiral_data, spiral_results, spiral_kmeans, "Spiral Pattern",
                "sample3_spiral_results.txt")
    
    # Dataset 2: Gaussian Blobs
    print("\n" + "#" * 70)
    print("# DATASET 2: GAUSSIAN BLOBS (VARYING SIZES)")
    print("#" * 70)
    
    blob_data = generate_blob_data(n_clusters=4, n_points_per_cluster=50)
    blob_results, blob_kmeans = run_kmeans_test(blob_data, "Gaussian Blobs")
    visualize_dataset(blob_data, blob_results, "Gaussian Blobs",
                     "sample3_blobs.png")
    save_results(blob_data, blob_results, blob_kmeans, "Gaussian Blobs",
                "sample3_blobs_results.txt")
    
    # Dataset 3: Moon Pattern
    print("\n" + "#" * 70)
    print("# DATASET 3: TWO MOONS (NON-CONVEX)")
    print("#" * 70)
    
    moon_data = generate_moon_data(n_samples=300, noise=0.08)
    moon_results, moon_kmeans = run_kmeans_test(moon_data, "Two Moons")
    visualize_dataset(moon_data, moon_results, "Two Moons",
                     "sample3_moons.png")
    save_results(moon_data, moon_results, moon_kmeans, "Two Moons",
                "sample3_moons_results.txt")
    
    print("\n" + "=" * 70)
    print("ALL TESTS COMPLETED!")
    print("=" * 70)
    print("\nGenerated files:")
    print("  ✓ sample3_spiral.png")
    print("  ✓ sample3_spiral_results.txt")
    print("  ✓ sample3_blobs.png")
    print("  ✓ sample3_blobs_results.txt")
    print("  ✓ sample3_moons.png")
    print("  ✓ sample3_moons_results.txt")
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
