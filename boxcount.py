"""
Box-counting method for fractal dimension calculation in 1D, 2D, and 3D.

This module implements the box-counting method to calculate fractal dimensions
of 1D, 2D, and 3D datasets.

Authors: Original MATLAB code by F. Moisy (2008)
         Python translation by GitHub Copilot (2025)
"""

import numpy as np
from typing import Tuple, Optional, Union, List
import warnings

# Optional matplotlib import
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def boxcount(c: np.ndarray, plot_type: str = 'plot') -> Tuple[np.ndarray, np.ndarray]:
    """
    Box-counting of a D-dimensional array (with D=1,2,3).
    
    Parameters:
    -----------
    c : np.ndarray
        D-dimensional array (with D=1,2,3). For RGB images (m-by-n-by-3),
        summation over the 3 RGB planes is done first.
    plot_type : str, optional
        'plot' - shows log-log plot of N vs R (default)
        'slope' - shows semi-log plot of local slope DF = -dlnN/dlnR vs R
        'none' - no plotting
    
    Returns:
    --------
    n : np.ndarray
        Number of boxes needed to cover the set for each box size
    r : np.ndarray
        Box sizes (powers of 2: 1, 2, 4, 8, ...)
    
    Notes:
    ------
    The box-counting method counts the number N of D-dimensional boxes of size R
    needed to cover the nonzero elements of C. Box sizes are powers of two.
    For fractal sets, N scales as R^(-DF) where DF is the fractal dimension.
    """
    
    # Handle RGB images (sum over color channels)
    if c.ndim == 3 and c.shape[2] == 3:
        c = np.sum(c, axis=2)
    
    # Convert to boolean and squeeze
    c = np.squeeze(c.astype(bool))
    
    # Determine dimension
    if c.ndim > 3:
        raise ValueError("Maximum dimension is 3.")
    
    # Handle 1D case - ensure it's a row vector
    if c.ndim == 1:
        dim = 1
        c = c.reshape(1, -1)
    else:
        dim = c.ndim
    
    # Find the largest dimension and compute generations
    width = max(c.shape)
    p = int(np.ceil(np.log2(width)))
    
    # Pad array to power of 2 size if necessary
    target_width = 2**p
    if target_width != width or not all(s == width for s in c.shape):
        if dim == 1:
            new_c = np.zeros((1, target_width), dtype=bool)
            new_c[0, :c.shape[1]] = c[0, :]
        elif dim == 2:
            new_c = np.zeros((target_width, target_width), dtype=bool)
            new_c[:c.shape[0], :c.shape[1]] = c
        elif dim == 3:
            new_c = np.zeros((target_width, target_width, target_width), dtype=bool)
            new_c[:c.shape[0], :c.shape[1], :c.shape[2]] = c
        c = new_c
        width = target_width
    
    # Pre-allocate array for box counts
    n = np.zeros(p + 1)
    
    if dim == 1:
        # 1D box counting
        n[p] = np.sum(c)
        for g in range(p-1, -1, -1):
            siz = 2**(p - g)
            siz2 = siz // 2
            for i in range(0, width - siz + 1, siz):
                c[0, i] = c[0, i] or c[0, i + siz2]
            n[g] = np.sum(c[0, 0:width:siz])
            
    elif dim == 2:
        # 2D box counting
        n[p] = np.sum(c)
        for g in range(p-1, -1, -1):
            siz = 2**(p - g)
            siz2 = siz // 2
            for i in range(0, width - siz + 1, siz):
                for j in range(0, width - siz + 1, siz):
                    c[i, j] = (c[i, j] or c[i + siz2, j] or 
                              c[i, j + siz2] or c[i + siz2, j + siz2])
            n[g] = np.sum(c[0:width:siz, 0:width:siz])
            
    elif dim == 3:
        # 3D box counting
        n[p] = np.sum(c)
        for g in range(p-1, -1, -1):
            siz = 2**(p - g)
            siz2 = siz // 2
            for i in range(0, width - siz + 1, siz):
                for j in range(0, width - siz + 1, siz):
                    for k in range(0, width - siz + 1, siz):
                        c[i, j, k] = (c[i, j, k] or c[i + siz2, j, k] or 
                                     c[i, j + siz2, k] or c[i + siz2, j + siz2, k] or
                                     c[i, j, k + siz2] or c[i + siz2, j, k + siz2] or
                                     c[i, j + siz2, k + siz2] or c[i + siz2, j + siz2, k + siz2])
            n[g] = np.sum(c[0:width:siz, 0:width:siz, 0:width:siz])
    
    # Reverse the order and create box sizes
    n = n[::-1]
    r = 2**np.arange(p + 1)
    
    # Plotting
    if plot_type == 'slope':
        if not HAS_MATPLOTLIB:
            print("Warning: matplotlib not available. Cannot display slope plot.")
            return n, r
            
        # Calculate local slope (fractal dimension)
        log_n = np.log(n[n > 0])  # Only non-zero values
        log_r = np.log(r[n > 0])
        
        if len(log_n) > 1:
            s = -np.gradient(log_n) / np.gradient(log_r)
            plt.figure(figsize=(8, 6))
            plt.semilogx(r[n > 0], s, 's-')
            plt.ylim([0, dim])
            plt.xlabel('r, box size')
            plt.ylabel('- d ln n / d ln r, local dimension')
            plt.title(f'{dim}D box-count')
            plt.grid(True, alpha=0.3)
            plt.show()
            
    elif plot_type == 'plot':
        if not HAS_MATPLOTLIB:
            print("Warning: matplotlib not available. Cannot display plot.")
            return n, r
            
        plt.figure(figsize=(8, 6))
        plt.loglog(r[n > 0], n[n > 0], 's-')
        plt.xlabel('r, box size')
        plt.ylabel('n(r), number of boxes')
        plt.title(f'{dim}D box-count')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    return n, r


def randcantor(p: float, n: int = 256, d: int = 2, show: bool = False) -> np.ndarray:
    """
    Generate 1D, 2D or 3D generalized random Cantor set.
    
    Parameters:
    -----------
    p : float
        Probability (0 < p < 1). Each subset is multiplied by 0 with probability p.
    n : int, optional
        Size parameter. Must be a power of 2. Default is 256.
        Results in array of size n^d.
    d : int, optional
        Dimension (1, 2, or 3). Default is 2.
    show : bool, optional
        If True, displays the set (only for 1D and 2D). Default is False.
    
    Returns:
    --------
    c : np.ndarray
        Logical d-dimensional array containing the fractal set.
        
    Notes:
    ------
    The fractal dimension is DF = d + log(p)/log(2) < d.
    The set is obtained by iteratively dividing an initial set filled with 1
    into 2^d subsets, multiplying each by 0 with probability p.
    """
    
    if not (0 < p < 1):
        raise ValueError("Probability p must be between 0 and 1")
    
    if d not in [1, 2, 3]:
        raise ValueError("Dimension should be 1, 2, or 3")
    
    # Check if n is power of 2
    if n & (n - 1) != 0:
        warnings.warn("Size n should be a power of 2 for optimal performance")
    
    # Generate initial array
    if d == 1:
        c = _boxdiv1(np.ones(n, dtype=bool), p)
    elif d == 2:
        c = _boxdiv2(np.ones((n, n), dtype=bool), p)
    elif d == 3:
        c = _boxdiv3(np.ones((n, n, n), dtype=bool), p)
    
    # Display if requested
    if show and d <= 2:
        if not HAS_MATPLOTLIB:
            print("Warning: matplotlib not available. Cannot display visualization.")
        else:
            plt.figure(figsize=(8, 6))
            if d == 1:
                plt.imshow(~c.reshape(1, -1), cmap='gray', aspect='auto')
                plt.gca().set_aspect(40)
            elif d == 2:
                plt.imshow(~c, cmap='gray')
                plt.axis('equal')
            plt.title(f'{d}D Random Cantor Set (p={p})')
            plt.show()
    elif show and d == 3:
        warnings.warn('No display of 3D sets available')
    
    return c


def _boxdiv1(c: np.ndarray, p: float) -> np.ndarray:
    """1D recursive box division for Cantor set generation."""
    siz = len(c)
    if siz == 1:
        return np.array([True])
    else:
        siz2 = siz // 2
        # Left sub-line
        c[:siz2] = c[:siz2] & (np.random.rand() < p)
        if c[0]:
            c[:siz2] = _boxdiv1(c[:siz2], p)
        
        # Right sub-line
        c[siz2:] = c[siz2:] & (np.random.rand() < p)
        if c[siz2]:
            c[siz2:] = _boxdiv1(c[siz2:], p)
    
    return c


def _boxdiv2(c: np.ndarray, p: float) -> np.ndarray:
    """2D recursive box division for Cantor set generation."""
    siz = c.shape[0]
    if siz == 1:
        return np.array([[True]])
    else:
        siz2 = siz // 2
        
        # Top-left quadrant
        c[:siz2, :siz2] = c[:siz2, :siz2] & (np.random.rand() < p)
        if c[0, 0]:
            c[:siz2, :siz2] = _boxdiv2(c[:siz2, :siz2], p)
        
        # Top-right quadrant
        c[siz2:, :siz2] = c[siz2:, :siz2] & (np.random.rand() < p)
        if c[siz2, 0]:
            c[siz2:, :siz2] = _boxdiv2(c[siz2:, :siz2], p)
        
        # Bottom-left quadrant
        c[:siz2, siz2:] = c[:siz2, siz2:] & (np.random.rand() < p)
        if c[0, siz2]:
            c[:siz2, siz2:] = _boxdiv2(c[:siz2, siz2:], p)
        
        # Bottom-right quadrant
        c[siz2:, siz2:] = c[siz2:, siz2:] & (np.random.rand() < p)
        if c[siz2, siz2]:
            c[siz2:, siz2:] = _boxdiv2(c[siz2:, siz2:], p)
    
    return c


def _boxdiv3(c: np.ndarray, p: float) -> np.ndarray:
    """3D recursive box division for Cantor set generation."""
    siz = c.shape[0]
    if siz == 1:
        return np.array([[[True]]])
    else:
        siz2 = siz // 2
        
        # 8 sub-cubes
        positions = [
            (slice(None, siz2), slice(None, siz2), slice(None, siz2)),  # front top-left
            (slice(siz2, None), slice(None, siz2), slice(None, siz2)),  # front top-right
            (slice(None, siz2), slice(siz2, None), slice(None, siz2)),  # front bottom-left
            (slice(siz2, None), slice(siz2, None), slice(None, siz2)),  # front bottom-right
            (slice(None, siz2), slice(None, siz2), slice(siz2, None)),  # back top-left
            (slice(siz2, None), slice(None, siz2), slice(siz2, None)),  # back top-right
            (slice(None, siz2), slice(siz2, None), slice(siz2, None)),  # back bottom-left
            (slice(siz2, None), slice(siz2, None), slice(siz2, None)),  # back bottom-right
        ]
        
        check_positions = [
            (0, 0, 0), (siz2, 0, 0), (0, siz2, 0), (siz2, siz2, 0),
            (0, 0, siz2), (siz2, 0, siz2), (0, siz2, siz2), (siz2, siz2, siz2)
        ]
        
        for pos, check_pos in zip(positions, check_positions):
            c[pos] = c[pos] & (np.random.rand() < p)
            if c[check_pos]:
                c[pos] = _boxdiv3(c[pos], p)
    
    return c


def calculate_fractal_dimension(n: np.ndarray, r: np.ndarray, 
                              range_indices: Optional[Tuple[int, int]] = None) -> Tuple[float, float]:
    """
    Calculate fractal dimension from box-counting results.
    
    Parameters:
    -----------
    n : np.ndarray
        Number of boxes for each box size
    r : np.ndarray
        Box sizes
    range_indices : tuple, optional
        (start, end) indices to specify range for calculation
    
    Returns:
    --------
    df : float
        Fractal dimension
    std_df : float
        Standard deviation of fractal dimension
    """
    # Filter out zero values
    valid = n > 0
    log_n = np.log(n[valid])
    log_r = np.log(r[valid])
    
    if range_indices:
        start, end = range_indices
        log_n = log_n[start:end]
        log_r = log_r[start:end]
    
    # Calculate local slopes
    if len(log_n) > 1:
        df_local = -np.diff(log_n) / np.diff(log_r)
        df = np.mean(df_local)
        std_df = np.std(df_local)
    else:
        df = np.nan
        std_df = np.nan
    
    return df, std_df
