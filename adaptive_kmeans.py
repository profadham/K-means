"""
Adaptive K-Means Algorithm
Automatically determines the optimal number of clusters using the elbow method
"""

import numpy as np
from scipy.spatial.distance import cdist


class AdaptiveKMeans:
    """
    Adaptive K-Means clustering algorithm with tunable methods for determining
    the optimal number of clusters.
    """
    
    def __init__(self, random_state=42, max_k=10, method='second_derivative', k_value=None, plateau_threshold=0.01):
        """
        Initialize the Adaptive K-Means algorithm.
        
        Parameters:
        -----------
        random_state : int
            Random seed for reproducibility
        max_k : int
            Maximum number of clusters to test
        method : str, optional (default='second_derivative')
            Method to determine optimal k:
            - 'second_derivative': Find elbow using second derivative peaks
            - 'plateau': Stop when improvements plateau (drop < plateau_threshold)
            - 'fixed': Use the k_value parameter (enforced clusters)
        k_value : int, optional
            Enforced number of clusters when method='fixed'.
            If not provided with fixed method, defaults to max_k
        plateau_threshold : float
            Threshold for plateau detection (percentage drop in inertia).
            Used when method='plateau'. Default is 0.1 (10%)
        """
        # Validate method parameter
        valid_methods = ['second_derivative', 'plateau', 'fixed']
        if method not in valid_methods:
            raise ValueError(f"Invalid method '{method}'. Must be one of {valid_methods}")
        
        self.random_state = random_state
        self.max_k = max_k
        self.method = method
        self.k_value = k_value
        self.plateau_threshold = plateau_threshold
        self.k = None
        self.centers = None
        self.labels = None
        self.inertias = None
        self.std_devs = None
        self.method_used = None  # Track which method was actually used
        
    def fit(self, data):
        """
        Fit the adaptive k-means model to the data.
        
        Parameters:
        -----------
        data : np.ndarray
            Input data of shape (n_samples, n_features)
            
        Returns:
        --------
        self : AdaptiveKMeans
        """
        data = np.asarray(data)
        inertias = []
        
        # Test different numbers of clusters
        for k in range(1, self.max_k + 1):
            centers, labels, inertia = self._kmeans_single(data, k)
            inertias.append(inertia)
        
        self.inertias = inertias
        
        # Determine optimal k based on selected method
        if self.method == 'second_derivative':
            self.k = self._find_elbow_second_derivative(inertias)
            self.method_used = 'Second Derivative Peak'
        elif self.method == 'plateau':
            self.k = self._find_elbow_plateau(inertias)
            self.method_used = 'Plateau Detection'
        elif self.method == 'fixed':
            self.k = self._validate_and_use_fixed_k(data, inertias)
            self.method_used = 'Fixed Value'
        
        # Fit final model with determined k
        self.centers, self.labels, _ = self._kmeans_single(data, self.k)
        
        # Calculate standard deviations for each cluster
        self.std_devs = self._calculate_std_devs(data)
        
        return self
    
    def _kmeans_single(self, data, k, max_iter=100, tol=1e-4):
        """
        Perform k-means clustering for a specific k.
        
        Parameters:
        -----------
        data : np.ndarray
            Input data
        k : int
            Number of clusters
        max_iter : int
            Maximum iterations
        tol : float
            Convergence tolerance
            
        Returns:
        --------
        centers : np.ndarray
            Cluster centers
        labels : np.ndarray
            Cluster labels
        inertia : float
            Sum of squared distances
        """
        np.random.seed(self.random_state)
        
        # Initialize centers randomly from data points
        idx = np.random.choice(data.shape[0], k, replace=False)
        centers = data[idx].copy()
        
        for iteration in range(max_iter):
            # Assign points to nearest center
            distances = cdist(data, centers)
            labels = np.argmin(distances, axis=1)
            
            # Store old centers
            old_centers = centers.copy()
            
            # Update centers
            for i in range(k):
                mask = labels == i
                if mask.sum() > 0:
                    centers[i] = data[mask].mean(axis=0)
                    
            # Check convergence
            if np.allclose(centers, old_centers, atol=tol):
                break
        
        # Calculate inertia (sum of squared distances to nearest center)
        distances = cdist(data, centers)
        inertia = np.sum(np.min(distances, axis=1) ** 2)
        
        return centers, labels, inertia
    
    def _find_elbow_second_derivative(self, inertias):
        """
        Find the elbow point using second derivative peak method.
        
        Parameters:
        -----------
        inertias : list
            Inertia values for different k values
            
        Returns:
        --------
        k : int
            Optimal number of clusters
        """
        inertias = np.array(inertias)
        
        # Calculate differences between consecutive inertias
        differences = np.diff(inertias)
        
        # Calculate second derivative (rate of change)
        second_diff = np.diff(differences)
        
        # Find the elbow as the point with maximum second derivative
        if len(second_diff) > 0:
            elbow_idx = np.argmax(second_diff) + 1
        else:
            elbow_idx = 0
        
        # Ensure at least 2 clusters and not more than max_k
        k = max(2, min(elbow_idx + 1, self.max_k))
        
        return k
    
    def _find_elbow_plateau(self, inertias):
        """
        Find the elbow point using plateau detection method.
        Stops when improvement percentage drops below threshold.
        
        Parameters:
        -----------
        inertias : list
            Inertia values for different k values
            
        Returns:
        --------
        k : int
            Optimal number of clusters (where plateau starts)
        """
        inertias = np.array(inertias)
        
        # Calculate percentage drops
        for i in range(1, len(inertias)):
            if inertias[i-1] > 0:
                percent_drop = (inertias[i-1] - inertias[i]) / inertias[i-1]
                
                # If drop is below threshold, return current k
                if percent_drop < self.plateau_threshold:
                    return i  # k = i (1-indexed)
        
        # If no plateau found, return max_k
        return len(inertias)
    
    def _validate_and_use_fixed_k(self, data, inertias):
        """
        Validate and use the fixed k value.
        Handles exceptions and provides fallback options.
        
        Parameters:
        -----------
        data : np.ndarray
            Input data
        inertias : list
            Inertia values for different k values
            
        Returns:
        --------
        k : int
            Number of clusters to use
        """
        # Exception handling for fixed k value
        if self.k_value is None:
            print("Warning: method='fixed' but k_value is None. Using max_k.")
            return self.max_k
        
        if not isinstance(self.k_value, int):
            raise TypeError(f"k_value must be an integer, got {type(self.k_value)}")
        
        if self.k_value < 1:
            raise ValueError(f"k_value must be >= 1, got {self.k_value}")
        
        if self.k_value > len(data):
            raise ValueError(
                f"k_value ({self.k_value}) cannot exceed number of data points ({len(data)})"
            )
        
        if self.k_value > self.max_k:
            print(f"Warning: k_value ({self.k_value}) exceeds max_k ({self.max_k}). "
                  f"Need to increase max_k. Using max_k={self.max_k} instead.")
            return self.max_k
        
        return self.k_value
    
    def _calculate_std_devs(self, data):
        """
        Calculate standard deviation for each cluster.
        
        Parameters:
        -----------
        data : np.ndarray
            Input data
            
        Returns:
        --------
        std_devs : np.ndarray
            Standard deviation for each cluster (shape: k, n_features)
        """
        std_devs = []
        
        for i in range(self.k):
            mask = self.labels == i
            if mask.sum() > 0:
                cluster_data = data[mask]
                std_dev = cluster_data.std(axis=0)
            else:
                std_dev = np.zeros(data.shape[1])
            std_devs.append(std_dev)
        
        return np.array(std_devs)
    
    def predict(self, data):
        """
        Predict cluster labels for new data.
        
        Parameters:
        -----------
        data : np.ndarray
            Input data
            
        Returns:
        --------
        labels : np.ndarray
            Cluster labels
        """
        if self.centers is None:
            raise ValueError("Model has not been fitted yet")
        
        data = np.asarray(data)
        distances = cdist(data, self.centers)
        return np.argmin(distances, axis=1)
    
    def get_results(self):
        """
        Get the clustering results.
        
        Returns:
        --------
        results : dict
            Dictionary containing:
            - 'k': number of clusters
            - 'centers': cluster centers
            - 'std_devs': standard deviations for each cluster
            - 'labels': cluster labels for fitted data
        """
        if self.centers is None:
            raise ValueError("Model has not been fitted yet")
        
        return {
            'k': self.k,
            'centers': self.centers,
            'std_devs': self.std_devs,
            'labels': self.labels
        }
