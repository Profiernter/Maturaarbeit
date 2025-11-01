"""
Analyze your own images for fractal properties using box-counting method.

This script allows you to easily analyze any image file for fractal dimensions.
Simply place your image files in the same directory and run this script.

Usage:
    python analyze_image.py                    # Analyze all images in directory
    python analyze_image.py filename.jpg      # Analyze specific image
    python analyze_image.py --interactive     # Interactive mode with threshold adjustment
"""

import sys
import os
import glob
import argparse
import numpy as np

# Optional imports with graceful fallbacks
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not found. Plotting functionality will be limited.")

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("Warning: PIL/Pillow not found. Cannot load image files.")
    print("Please install Pillow: pip install pillow")

from boxcount import boxcount, calculate_fractal_dimension


def load_image(filename, threshold=None, auto_threshold=True):
    """
    Load and process an image for fractal analysis.
    
    Parameters:
    -----------
    filename : str
        Path to image file
    threshold : float, optional
        Manual threshold value (0-255)
    auto_threshold : bool
        Whether to automatically determine threshold
    
    Returns:
    --------
    binary_img : np.ndarray
        Binary image ready for analysis
    img_info : dict
        Information about the loaded image
    """
    
    if not HAS_PIL:
        raise ImportError("PIL/Pillow is required to load images. Install with: pip install pillow")
    
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Image file not found: {filename}")
    
    try:
        # Load image
        img = Image.open(filename)
        original_mode = img.mode
        original_size = img.size
        
        # Handle different image modes
        if img.mode == 'RGBA':
            # Convert RGBA to RGB with white background
            background = Image.new('RGB', img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[-1])
            img = background
        
        # Convert to grayscale
        if img.mode != 'L':
            img = img.convert('L')
        
        # Convert to numpy array
        img_array = np.array(img)
        
        # Determine threshold
        if threshold is None and auto_threshold:
            threshold = determine_threshold(img_array)
        elif threshold is None:
            threshold = 128  # Default threshold
        
        # Binarize
        binary_img = img_array < threshold
        
        # Prepare info
        img_info = {
            'filename': filename,
            'original_mode': original_mode,
            'original_size': original_size,
            'final_size': img_array.shape,
            'threshold': threshold,
            'foreground_pixels': np.sum(binary_img),
            'foreground_percent': 100 * np.sum(binary_img) / binary_img.size,
            'grayscale_range': (img_array.min(), img_array.max()),
            'grayscale_mean': np.mean(img_array)
        }
        
        return binary_img, img_info
        
    except Exception as e:
        raise RuntimeError(f"Error processing image {filename}: {e}")


def determine_threshold(img_array, method='otsu_approx'):
    """
    Automatically determine optimal threshold for binarization.
    
    Parameters:
    -----------
    img_array : np.ndarray
        Grayscale image array
    method : str
        Thresholding method ('otsu_approx', 'mean', 'median', 'percentile')
    
    Returns:
    --------
    threshold : float
        Optimal threshold value
    """
    
    if method == 'otsu_approx':
        # Approximate Otsu's method
        hist, bins = np.histogram(img_array, bins=256, range=(0, 256))
        hist = hist.astype(float)
        
        # Normalize histogram
        hist = hist / np.sum(hist)
        
        # Calculate cumulative means and probabilities
        cumsum = np.cumsum(hist)
        cumsum_mean = np.cumsum(hist * np.arange(256))
        
        # Avoid division by zero
        cumsum[cumsum == 0] = 1e-10
        
        # Calculate between-class variance
        mean_total = cumsum_mean[-1]
        variance = np.zeros_like(cumsum)
        
        for t in range(256):
            if cumsum[t] > 0 and cumsum[t] < 1:
                mean_bg = cumsum_mean[t] / cumsum[t]
                mean_fg = (mean_total - cumsum_mean[t]) / (1 - cumsum[t])
                variance[t] = cumsum[t] * (1 - cumsum[t]) * (mean_bg - mean_fg) ** 2
        
        threshold = np.argmax(variance)
        
    elif method == 'mean':
        threshold = np.mean(img_array)
    elif method == 'median':
        threshold = np.median(img_array)
    elif method == 'percentile':
        # Use 30th percentile to capture darker structures
        threshold = np.percentile(img_array, 30)
    else:
        raise ValueError(f"Unknown thresholding method: {method}")
    
    return threshold


def analyze_image(filename, threshold=None, show_plots=True, save_results=False):
    """
    Perform complete fractal analysis on an image.
    
    Parameters:
    -----------
    filename : str
        Path to image file
    threshold : float, optional
        Manual threshold (None for automatic)
    show_plots : bool
        Whether to display plots
    save_results : bool
        Whether to save results to file
    
    Returns:
    --------
    results : dict
        Analysis results
    """
    
    print(f"\n=== Analyzing: {filename} ===")
    
    try:
        # Load and process image
        binary_img, img_info = load_image(filename, threshold)
        
        # Print image info
        print(f"Image loaded successfully:")
        print(f"  Original size: {img_info['original_size']}")
        print(f"  Final size: {img_info['final_size']}")
        print(f"  Threshold used: {img_info['threshold']:.1f}")
        print(f"  Foreground pixels: {img_info['foreground_pixels']} ({img_info['foreground_percent']:.1f}%)")
        
        # Check if image has enough structure
        if img_info['foreground_percent'] < 0.1:
            print("Warning: Very few foreground pixels. Consider adjusting threshold.")
        elif img_info['foreground_percent'] > 80:
            print("Warning: Too many foreground pixels. Consider adjusting threshold.")
        
        # Perform box counting
        print("Performing box counting analysis...")
        n, r = boxcount(binary_img, plot_type='none')
        
        # Calculate fractal dimension
        valid_indices = np.where(n > 0)[0]
        if len(valid_indices) < 3:
            print("Error: Not enough valid data points for analysis")
            return None
        
        # Choose analysis range (skip smallest and largest scales)
        start_idx = max(1, valid_indices[0])
        end_idx = min(len(valid_indices) - 1, valid_indices[0] + min(8, len(valid_indices) - 2))
        
        df, std_df = calculate_fractal_dimension(n, r, (start_idx, end_idx))
        
        # Prepare results
        results = {
            'filename': filename,
            'image_info': img_info,
            'box_sizes': r,
            'box_counts': n,
            'fractal_dimension': df,
            'dimension_std': std_df,
            'analysis_range': (start_idx, end_idx),
            'valid_data_points': len(valid_indices)
        }
        
        # Print results
        print(f"\nResults:")
        print(f"  Fractal dimension: {df:.3f} ± {std_df:.3f}")
        print(f"  Analysis range: box sizes {r[start_idx]:.1f} to {r[end_idx-1]:.1f}")
        print(f"  Valid data points: {len(valid_indices)}")
        
        # Interpret results
        interpret_fractal_dimension(df)
        
        # Show plots
        if show_plots and HAS_MATPLOTLIB:
            create_analysis_plots(binary_img, results)
        
        # Save results
        if save_results:
            save_analysis_results(results)
        
        return results
        
    except Exception as e:
        print(f"Error analyzing {filename}: {e}")
        import traceback
        traceback.print_exc()
        return None


def interpret_fractal_dimension(df):
    """Provide interpretation of fractal dimension value."""
    
    print(f"\nInterpretation:")
    if df < 1.1:
        print("  Very sparse structure, mostly isolated points or very simple patterns")
    elif df < 1.3:
        print("  Simple linear or line-like structures")
    elif df < 1.7:
        print("  Complex curves or fractal-like linear structures")
    elif df < 1.9:
        print("  Highly complex 2D structures with fractal properties")
    elif df < 2.1:
        print("  Dense 2D structures, approaching space-filling")
    else:
        print("  Very dense or space-filling structures")
    
    if 1.0 < df < 2.0:
        print("  Note: This suggests genuine fractal behavior in a 2D image")


def create_analysis_plots(binary_img, results):
    """Create comprehensive analysis plots."""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Binary image
    axes[0, 0].imshow(~binary_img, cmap='gray')
    axes[0, 0].set_title(f"Binary Image\n(Threshold: {results['image_info']['threshold']:.1f})")
    axes[0, 0].axis('equal')
    
    # 2. Box counting plot
    n, r = results['box_counts'], results['box_sizes']
    valid = n > 0
    axes[0, 1].loglog(r[valid], n[valid], 'bo-', label='Data')
    
    # Add reference lines
    r_valid = r[valid]
    if len(r_valid) > 1:
        axes[0, 1].loglog(r_valid, (r_valid/r_valid[-1])**(-1) * n[valid][-1], 'g--', 
                         alpha=0.7, label='D=1')
        axes[0, 1].loglog(r_valid, (r_valid/r_valid[-1])**(-2) * n[valid][-1], 'r--', 
                         alpha=0.7, label='D=2')
    
    axes[0, 1].set_xlabel('Box size (r)')
    axes[0, 1].set_ylabel('Number of boxes (N)')
    axes[0, 1].set_title('Box Counting')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Local fractal dimension
    if len(np.log(n[valid])) > 1:
        log_n = np.log(n[valid])
        log_r = np.log(r[valid])
        local_dim = -np.gradient(log_n) / np.gradient(log_r)
        
        axes[1, 0].semilogx(r[valid], local_dim, 's-')
        axes[1, 0].axhline(y=results['fractal_dimension'], color='r', linestyle='--', 
                          label=f'Mean DF = {results["fractal_dimension"]:.3f}')
        axes[1, 0].set_xlabel('Box size (r)')
        axes[1, 0].set_ylabel('Local fractal dimension')
        axes[1, 0].set_title('Local Scaling Behavior')
        axes[1, 0].set_ylim([0, 3])
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Analysis summary
    axes[1, 1].axis('off')
    summary_text = f"""Analysis Summary:

    Filename: {os.path.basename(results['filename'])}
    Image size: {results['image_info']['final_size']}
    Threshold: {results['image_info']['threshold']:.1f}
    Foreground: {results['image_info']['foreground_percent']:.1f}%
    
    Fractal Dimension: {results['fractal_dimension']:.3f} ± {results['dimension_std']:.3f}
    
    Valid data points: {results['valid_data_points']}
    Analysis range: {results['box_sizes'][results['analysis_range'][0]]:.1f} - {results['box_sizes'][results['analysis_range'][1]-1]:.1f}
    """
    
    axes[1, 1].text(0.1, 0.9, summary_text, transform=axes[1, 1].transAxes, 
                    fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.show()


def save_analysis_results(results, output_dir='analysis_results'):
    """Save analysis results to files."""
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    base_name = os.path.splitext(os.path.basename(results['filename']))[0]
    
    # Save text summary
    summary_file = os.path.join(output_dir, f"{base_name}_analysis.txt")
    with open(summary_file, 'w') as f:
        f.write(f"Fractal Analysis Results\n")
        f.write(f"========================\n\n")
        f.write(f"Image: {results['filename']}\n")
        f.write(f"Analysis date: {np.datetime64('now')}\n\n")
        
        f.write(f"Image Information:\n")
        f.write(f"  Original size: {results['image_info']['original_size']}\n")
        f.write(f"  Final size: {results['image_info']['final_size']}\n")
        f.write(f"  Threshold: {results['image_info']['threshold']:.1f}\n")
        f.write(f"  Foreground pixels: {results['image_info']['foreground_percent']:.1f}%\n\n")
        
        f.write(f"Analysis Results:\n")
        f.write(f"  Fractal dimension: {results['fractal_dimension']:.6f}\n")
        f.write(f"  Standard deviation: {results['dimension_std']:.6f}\n")
        f.write(f"  Valid data points: {results['valid_data_points']}\n")
        f.write(f"  Analysis range: {results['analysis_range']}\n\n")
        
        f.write(f"Box counting data:\n")
        f.write(f"Box size\tBox count\n")
        for r_val, n_val in zip(results['box_sizes'], results['box_counts']):
            f.write(f"{r_val}\t{n_val}\n")
    
    # Save data as CSV
    csv_file = os.path.join(output_dir, f"{base_name}_data.csv")
    np.savetxt(csv_file, np.column_stack([results['box_sizes'], results['box_counts']]), 
               delimiter=',', header='box_size,box_count', comments='')
    
    print(f"Results saved to: {output_dir}/")


def interactive_threshold_adjustment(filename):
    """Interactive mode for threshold adjustment."""
    
    if not HAS_PIL or not HAS_MATPLOTLIB:
        print("Interactive mode requires both PIL and matplotlib")
        return
    
    # Load original image
    img = Image.open(filename).convert('L')
    img_array = np.array(img)
    
    # Initial threshold
    threshold = determine_threshold(img_array)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    def update_threshold(new_threshold):
        binary_img = img_array < new_threshold
        
        # Update displays
        axes[1].clear()
        axes[1].imshow(~binary_img, cmap='gray')
        axes[1].set_title(f'Binary (threshold={new_threshold:.1f})')
        
        # Quick box count
        try:
            n, r = boxcount(binary_img, plot_type='none')
            valid = n > 0
            if len(n[valid]) > 2:
                df, _ = calculate_fractal_dimension(n, r, (1, min(6, len(n[valid])-1)))
                axes[2].clear()
                axes[2].loglog(r[valid], n[valid], 'o-')
                axes[2].set_title(f'Box count (DF≈{df:.2f})')
                axes[2].set_xlabel('Box size')
                axes[2].set_ylabel('Box count')
        except:
            axes[2].clear()
            axes[2].set_title('Box count (error)')
        
        fig.canvas.draw()
    
    # Show original
    axes[0].imshow(img_array, cmap='gray')
    axes[0].set_title('Original')
    
    # Initial binary
    update_threshold(threshold)
    
    plt.tight_layout()
    plt.show()
    
    # Simple text-based interaction
    while True:
        try:
            new_threshold = input(f"Current threshold: {threshold:.1f}. Enter new value (or 'q' to quit): ")
            if new_threshold.lower() == 'q':
                break
            threshold = float(new_threshold)
            update_threshold(threshold)
        except ValueError:
            print("Invalid input. Please enter a number or 'q'.")
        except KeyboardInterrupt:
            break
    
    return threshold


def main():
    """Main function with command line interface."""
    
    parser = argparse.ArgumentParser(description='Analyze images for fractal properties')
    parser.add_argument('filename', nargs='?', help='Image file to analyze')
    parser.add_argument('--threshold', '-t', type=float, help='Manual threshold value')
    parser.add_argument('--interactive', '-i', action='store_true', help='Interactive threshold adjustment')
    parser.add_argument('--save', '-s', action='store_true', help='Save results to files')
    parser.add_argument('--no-plots', action='store_true', help='Disable plot display')
    parser.add_argument('--all', '-a', action='store_true', help='Analyze all images in directory')
    
    args = parser.parse_args()
    
    if args.filename:
        # Analyze specific file
        if args.interactive:
            threshold = interactive_threshold_adjustment(args.filename)
        else:
            threshold = args.threshold
        
        analyze_image(args.filename, threshold=threshold, 
                     show_plots=not args.no_plots, save_results=args.save)
    
    elif args.all:
        # Analyze all images in directory
        image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.gif', '*.bmp', '*.tiff', '*.tif']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(ext))
            image_files.extend(glob.glob(ext.upper()))
        
        if not image_files:
            print("No image files found in current directory")
            return
        
        print(f"Found {len(image_files)} image files. Analyzing all...")
        
        for filename in image_files:
            try:
                analyze_image(filename, threshold=args.threshold,
                            show_plots=not args.no_plots, save_results=args.save)
            except KeyboardInterrupt:
                print("Analysis interrupted by user")
                break
            except Exception as e:
                print(f"Error analyzing {filename}: {e}")
                continue
    
    else:
        # Auto-detect and analyze images
        image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.gif', '*.bmp', '*.tiff', '*.tif']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(ext))
            image_files.extend(glob.glob(ext.upper()))
        
        if not image_files:
            print("No image files found in current directory")
            print("Usage: python analyze_image.py <filename>")
            return
        
        print(f"Found {len(image_files)} image files:")
        for i, img in enumerate(image_files):
            print(f"  {i+1}. {img}")
        
        if len(image_files) == 1:
            # Analyze the single image
            analyze_image(image_files[0], threshold=args.threshold,
                         show_plots=not args.no_plots, save_results=args.save)
        else:
            # Let user choose or analyze all
            choice = input(f"\nEnter number (1-{len(image_files)}), 'all', or 'q' to quit: ")
            if choice.lower() == 'q':
                return
            elif choice.lower() == 'all':
                for filename in image_files:
                    try:
                        analyze_image(filename, threshold=args.threshold,
                                    show_plots=not args.no_plots, save_results=args.save)
                    except KeyboardInterrupt:
                        break
            else:
                try:
                    idx = int(choice) - 1
                    if 0 <= idx < len(image_files):
                        analyze_image(image_files[idx], threshold=args.threshold,
                                    show_plots=not args.no_plots, save_results=args.save)
                    else:
                        print("Invalid selection")
                except ValueError:
                    print("Invalid input")


if __name__ == "__main__":
    main()
