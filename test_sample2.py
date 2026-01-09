"""
Second Test Sample - Different Data Distribution
Tests the adaptive k-means on a new dataset with different cluster characteristics
"""

import numpy as np
import matplotlib.pyplot as plt
from adaptive_kmeans import AdaptiveKMeans


def generate_test_data_sample2(random_state=123):
    """
    Generate a different synthetic 2D test data with different cluster patterns.
    This sample has 4 tightly packed clusters.
    
    Returns:
    --------
    data : np.ndarray
        Generated 2D data points
    """
    np.random.seed(random_state)
    
    # Define cluster centers and sizes - different pattern than first sample
    cluster_params = [
        {'center': [0, 0], 'size': 40, 'std': 0.3},
        {'center': [10, 0], 'size': 45, 'std': 0.35},
        {'center': [0, 10], 'size': 38, 'std': 0.4},
        {'center': [10, 10], 'size': 42, 'std': 0.32},
    ]
    
    # Generate data points from each cluster
    data = []
    for params in cluster_params:
        cluster_data = np.random.normal(
            loc=params['center'],
            scale=params['std'],
            size=(params['size'], 2)
        )
        data.append(cluster_data)
    
    # Combine all clusters
    data = np.vstack(data)
    
    # Shuffle the data
    np.random.shuffle(data)
    
    return data


def run_adaptive_kmeans(data):
    """
    Run the adaptive k-means algorithm on the data.
    
    Parameters:
    -----------
    data : np.ndarray
        Input 2D data
        
    Returns:
    --------
    kmeans : AdaptiveKMeans
        Fitted adaptive k-means model
    """
    kmeans = AdaptiveKMeans(random_state=42, max_k=10, elbow_threshold=0.1)
    kmeans.fit(data)
    return kmeans


def visualize_clusters(data, kmeans, output_path='cluster_visualization_sample2.png'):
    """
    Visualize the clusters and their centers.
    
    Parameters:
    -----------
    data : np.ndarray
        Input 2D data
    kmeans : AdaptiveKMeans
        Fitted adaptive k-means model
    output_path : str
        Path to save the visualization
    """
    results = kmeans.get_results()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Clusters with centers
    colors = plt.cm.tab10(np.linspace(0, 1, results['k']))
    
    for i in range(results['k']):
        mask = results['labels'] == i
        ax1.scatter(data[mask, 0], data[mask, 1], c=[colors[i]], 
                   label=f'Cluster {i+1}', alpha=0.6, s=50)
    
    # Plot cluster centers
    ax1.scatter(results['centers'][:, 0], results['centers'][:, 1], 
               c='red', marker='X', s=300, edgecolors='black', linewidth=2,
               label='Centers', zorder=5)
    
    ax1.set_xlabel('X', fontsize=12)
    ax1.set_ylabel('Y', fontsize=12)
    ax1.set_title(f'Adaptive K-Means Clustering (k={results["k"]})', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Elbow curve
    ax2.plot(range(1, len(kmeans.inertias) + 1), kmeans.inertias, 'bo-', linewidth=2)
    ax2.axvline(x=results['k'], color='red', linestyle='--', linewidth=2, 
               label=f'Optimal k={results["k"]}')
    ax2.set_xlabel('Number of Clusters (k)', fontsize=12)
    ax2.set_ylabel('Inertia', fontsize=12)
    ax2.set_title('Elbow Method for Optimal k', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to {output_path}")
    plt.close()


def save_results(kmeans, data, output_path='kmeans_results_sample2.txt'):
    """
    Save the k-means results to a text file.
    
    Parameters:
    -----------
    kmeans : AdaptiveKMeans
        Fitted adaptive k-means model
    data : np.ndarray
        Input 2D data
    output_path : str
        Path to save the results
    """
    results = kmeans.get_results()
    
    with open(output_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("ADAPTIVE K-MEANS CLUSTERING RESULTS - SAMPLE 2\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Number of Clusters (k): {results['k']}\n")
        f.write(f"Total Data Points: {len(data)}\n")
        f.write(f"Data Dimensions: {data.shape[1]}\n\n")
        
        f.write("-" * 60 + "\n")
        f.write("CLUSTER CENTERS\n")
        f.write("-" * 60 + "\n")
        for i, center in enumerate(results['centers']):
            f.write(f"Cluster {i+1} Center: [{center[0]:.4f}, {center[1]:.4f}]\n")
        
        f.write("\n" + "-" * 60 + "\n")
        f.write("STANDARD DEVIATIONS\n")
        f.write("-" * 60 + "\n")
        for i, std_dev in enumerate(results['std_devs']):
            f.write(f"Cluster {i+1} Std Dev: [X={std_dev[0]:.4f}, Y={std_dev[1]:.4f}]\n")
        
        f.write("\n" + "-" * 60 + "\n")
        f.write("CLUSTER SIZES\n")
        f.write("-" * 60 + "\n")
        for i in range(results['k']):
            cluster_size = np.sum(results['labels'] == i)
            percentage = (cluster_size / len(data)) * 100
            f.write(f"Cluster {i+1}: {cluster_size} points ({percentage:.1f}%)\n")
        
        f.write("\n" + "-" * 60 + "\n")
        f.write("DETAILED CLUSTER STATISTICS\n")
        f.write("-" * 60 + "\n")
        for i in range(results['k']):
            mask = results['labels'] == i
            cluster_data = data[mask]
            
            f.write(f"\nCluster {i+1}:\n")
            f.write(f"  Center: ({results['centers'][i][0]:.4f}, {results['centers'][i][1]:.4f})\n")
            f.write(f"  Std Dev: (X={results['std_devs'][i][0]:.4f}, Y={results['std_devs'][i][1]:.4f})\n")
            f.write(f"  Size: {np.sum(mask)} points\n")
            f.write(f"  Min: [{cluster_data[:, 0].min():.4f}, {cluster_data[:, 1].min():.4f}]\n")
            f.write(f"  Max: [{cluster_data[:, 0].max():.4f}, {cluster_data[:, 1].max():.4f}]\n")
            f.write(f"  Mean: [{cluster_data[:, 0].mean():.4f}, {cluster_data[:, 1].mean():.4f}]\n")
        
        f.write("\n" + "-" * 60 + "\n")
        f.write("INERTIA ANALYSIS\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'k':<5} {'Inertia':<15} {'Drop':<15} {'% Drop':<12}\n")
        f.write("-" * 60 + "\n")
        
        inertias = kmeans.inertias
        for i, inertia in enumerate(inertias):
            k = i + 1
            if i == 0:
                f.write(f"{k:<5} {inertia:>14.2f} {'-':<14} {'-':<11}\n")
            else:
                drop = inertias[i-1] - inertia
                percent = (drop / inertias[i-1]) * 100
                f.write(f"{k:<5} {inertia:>14.2f} {drop:>14.2f} {percent:>11.1f}%\n")
    
    print(f"Results saved to {output_path}")


def main():
    """Main function to run the adaptive k-means algorithm on sample 2."""
    
    print("=" * 60)
    print("ADAPTIVE K-MEANS CLUSTERING - SAMPLE 2")
    print("=" * 60)
    
    # Generate test data
    print("\nGenerating test data (Sample 2)...")
    data = generate_test_data_sample2()
    print(f"Generated {len(data)} data points in 2D space")
    
    # Run adaptive k-means
    print("\nRunning adaptive k-means algorithm...")
    kmeans = run_adaptive_kmeans(data)
    results = kmeans.get_results()
    
    print(f"\nOptimal number of clusters detected: {results['k']}")
    print(f"\nCluster Centers:")
    for i, center in enumerate(results['centers']):
        print(f"  Cluster {i+1}: [{center[0]:.4f}, {center[1]:.4f}]")
    
    print(f"\nStandard Deviations:")
    for i, std_dev in enumerate(results['std_devs']):
        print(f"  Cluster {i+1}: [X={std_dev[0]:.4f}, Y={std_dev[1]:.4f}]")
    
    # Visualize results
    print("\nGenerating visualization...")
    visualize_clusters(data, kmeans)
    
    # Save results
    print("Saving results...")
    save_results(kmeans, data)
    
    print("\n" + "=" * 60)
    print("Process completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
