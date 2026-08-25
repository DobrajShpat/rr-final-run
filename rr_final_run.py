#!/usr/bin/env python3
"""
Extract R-R Intervals from Parquet Data using Biosppy

Uses the biosppy library to extract R-R intervals from ECG timestamp and voltage data.
Biosppy provides robust ECG signal processing and R-peak detection algorithms.

Installation requirement:
    pip install -r requirements.txt

This script processes the episode_analysis_output.parquet dataset and generates
visualizations comparing biosppy-detected R-R intervals with original intervals.
Compatible with latest versions of all dependencies.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
import ast
import math
import argparse
import pyarrow.parquet as pq
from tqdm import tqdm

try:
    from biosppy.signals import ecg
except ImportError:
    print("ERROR: biosppy is not installed. Please install it using:")
    print("  pip install -r requirements.txt")
    sys.exit(1)


def parse_array(value):
    """Parse array from various formats."""
    if value is None:
        return np.array([])
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (list, tuple)):
        return np.array(value, dtype=np.float64)
    if isinstance(value, str):
        try:
            return np.array(ast.literal_eval(value), dtype=np.float64)
        except:
            return np.array([])
    return np.array([])


def combine_strips_per_episode(strips_df: pd.DataFrame) -> Dict:
    """
    Combine all strips for an episode into single arrays.
    
    Args:
        strips_df: DataFrame containing all strips for one episode,
                   must have columns: stripnumber, ecgstrip_timestamps, ecgstrip_voltages
        
    Returns:
        Dictionary containing:
        - success: bool
        - combined_timestamps: combined timestamps array
        - combined_voltages: combined voltages array
        - strip_info: list of dicts with strip metadata (stripnumber, start_idx, end_idx, time_range)
        - error: error message if failed
    """
    if len(strips_df) == 0:
        return {
            'success': False,
            'error': 'No strips provided',
            'combined_timestamps': np.array([]),
            'combined_voltages': np.array([]),
            'strip_info': []
        }
    
    # Sort by stripnumber to ensure correct order
    strips_sorted = strips_df.sort_values('stripnumber').copy()
    
    combined_timestamps = []
    combined_voltages = []
    strip_info = []
    start_idx = 0
    
    for idx, row in strips_sorted.iterrows():
        strip_num = row['stripnumber']
        ts = parse_array(row['ecgstrip_timestamps'])
        volt = parse_array(row['ecgstrip_voltages'])
        
        if len(ts) == 0 or len(volt) == 0:
            continue  # Skip empty strips
        
        if len(ts) != len(volt):
            return {
                'success': False,
                'error': f'Strip {strip_num}: timestamp and voltage arrays have different lengths',
                'combined_timestamps': np.array([]),
                'combined_voltages': np.array([]),
                'strip_info': []
            }
        
        # Append to combined arrays
        combined_timestamps.extend(ts.tolist())
        combined_voltages.extend(volt.tolist())
        
        end_idx = start_idx + len(ts)
        time_range = (ts[0], ts[-1]) if len(ts) > 0 else (None, None)
        
        strip_info.append({
            'stripnumber': strip_num,
            'start_idx': start_idx,
            'end_idx': end_idx - 1,  # Inclusive end index
            'time_range': time_range,
            'row_idx': idx
        })
        
        start_idx = end_idx
    
    if len(combined_timestamps) == 0:
        return {
            'success': False,
            'error': 'No valid data in strips',
            'combined_timestamps': np.array([]),
            'combined_voltages': np.array([]),
            'strip_info': []
        }
    
    return {
        'success': True,
        'combined_timestamps': np.array(combined_timestamps, dtype=np.float64),
        'combined_voltages': np.array(combined_voltages, dtype=np.float64),
        'strip_info': strip_info
    }


def split_rr_intervals_to_strips(
    r_peak_times_ms: List[float],
    strip_info: List[Dict]
) -> Dict[int, List[float]]:
    """
    Split combined RR intervals back into strips based on time ranges.
    Assign each RR interval to the strip that contains the *second* peak
    of the interval, ensuring every 10s strip gets the interval that ends
    within its time window.
    
    Args:
        r_peak_times_ms: List of R-peak timestamps in milliseconds (from combined signal)
        strip_info: List of strip metadata dicts from combine_strips_per_episode()
                    Each dict should have: stripnumber, time_range (start, end)
        
    Returns:
        Dictionary mapping strip number to list of RR intervals in milliseconds
    """
    strip_rr_intervals = {}

    if not r_peak_times_ms or not strip_info:
        return strip_rr_intervals

    # Sort strips by stripnumber and build easy lookup by time range
    sorted_strips = sorted(strip_info, key=lambda x: x['stripnumber'])
    # Ensure every strip key exists with empty list
    for s in sorted_strips:
        strip_rr_intervals[s['stripnumber']] = []

    # Assign each RR interval to the strip that contains the SECOND peak time
    for i in range(len(r_peak_times_ms) - 1):
        t1 = r_peak_times_ms[i]
        t2 = r_peak_times_ms[i + 1]
        rr = t2 - t1
        # Physiological check
        if rr < 300 or rr > 2000:
            continue

        # Find the strip whose time range contains t2 (interval end)
        for strip in sorted_strips:
            strip_num = strip['stripnumber']
            time_start, time_end = strip['time_range']
            if time_start is None or time_end is None:
                continue
            if time_start <= t2 <= time_end:
                strip_rr_intervals[strip_num].append(rr)
                break

    return strip_rr_intervals


def calculate_sampling_rate(timestamps: np.ndarray) -> float:
    """
    Calculate sampling rate from timestamps.
    
    Args:
        timestamps: Array of timestamps in milliseconds
        
    Returns:
        Sampling rate in Hz
    """
    if len(timestamps) < 2:
        return 100.0  # Default fallback
    
    duration_ms = timestamps[-1] - timestamps[0]
    if duration_ms <= 0:
        return 100.0  # Default fallback
    
    duration_s = duration_ms / 1000.0
    sampling_rate = len(timestamps) / duration_s
    
    # Validate reasonable range (10-1000 Hz)
    if sampling_rate < 10 or sampling_rate > 1000:
        return 100.0  # Default fallback
    
    return sampling_rate


def extract_rr_intervals_biosppy(
    timestamps: np.ndarray,
    voltages: np.ndarray,
    sampling_rate: Optional[float] = None
) -> Dict:
    """
    Extract R-R intervals using biosppy library.
    
    Args:
        timestamps: ECG timestamps in milliseconds
        voltages: ECG voltage values in microvolts
        sampling_rate: Sampling rate in Hz (calculated if not provided)
        
    Returns:
        Dictionary containing:
        - success: bool
        - r_peak_indices: array of R-peak indices
        - r_peak_times_ms: list of R-peak timestamps in ms
        - rr_intervals_ms: list of R-R intervals in ms
        - filtered_signal: filtered ECG signal
        - detection_confidence: confidence score (0-1)
        - quality_metrics: dict with HR and RR statistics
    """
    if len(voltages) < 20:
        return {
            'success': False,
            'error': 'Signal too short',
            'r_peak_indices': np.array([]),
            'r_peak_times_ms': [],
            'rr_intervals_ms': [],
            'filtered_signal': np.array([]),
            'detection_confidence': 0.0,
            'quality_metrics': {}
        }
    
    # Calculate sampling rate if not provided
    if sampling_rate is None:
        sampling_rate = calculate_sampling_rate(timestamps)
    
    try:
        # Process ECG signal with biosppy
        out = ecg.ecg(
            signal=voltages,
            sampling_rate=sampling_rate,
            show=False
        )
        
        # Extract R-peak indices
        r_peak_indices = out['rpeaks']
        filtered_signal = out['filtered']
        
        if len(r_peak_indices) < 2:
            return {
                'success': False,
                'error': 'Insufficient R-peaks detected',
                'r_peak_indices': r_peak_indices,
                'r_peak_times_ms': [],
                'rr_intervals_ms': [],
                'filtered_signal': filtered_signal,
                'detection_confidence': 0.0,
                'quality_metrics': {}
            }
        
        # Convert R-peak indices to timestamps
        # Handle case where indices might exceed timestamp array length
        valid_indices = r_peak_indices[r_peak_indices < len(timestamps)]
        if len(valid_indices) < 2:
            return {
                'success': False,
                'error': 'Invalid R-peak indices',
                'r_peak_indices': r_peak_indices,
                'r_peak_times_ms': [],
                'rr_intervals_ms': [],
                'filtered_signal': filtered_signal,
                'detection_confidence': 0.0,
                'quality_metrics': {}
            }
        
        r_peak_times_ms = timestamps[valid_indices].tolist()
        
        # Calculate R-R intervals
        rr_intervals_ms = []
        for i in range(len(r_peak_times_ms) - 1):
            rr = r_peak_times_ms[i + 1] - r_peak_times_ms[i]
            # Validate physiological range (300-2000 ms)
            if 300 <= rr <= 2000:
                rr_intervals_ms.append(rr)
        
        if len(rr_intervals_ms) < 1:
            return {
                'success': False,
                'error': 'No valid R-R intervals',
                'r_peak_indices': valid_indices,
                'r_peak_times_ms': r_peak_times_ms,
                'rr_intervals_ms': [],
                'filtered_signal': filtered_signal,
                'detection_confidence': 0.0,
                'quality_metrics': {}
            }
        
        # Calculate quality metrics
        rr_array = np.array(rr_intervals_ms)
        mean_hr_bpm = 60000 / np.mean(rr_array) if len(rr_array) > 0 else None
        
        # Detection confidence based on:
        # 1. Number of detected peaks relative to expected
        # 2. Consistency of RR intervals
        expected_beats = (timestamps[-1] - timestamps[0]) / 1000.0 * (mean_hr_bpm / 60.0) if mean_hr_bpm else len(r_peak_times_ms)
        peak_coverage = min(1.0, len(valid_indices) / max(1, expected_beats * 0.5))
        
        rr_cv = np.std(rr_array) / np.mean(rr_array) if len(rr_array) > 0 and np.mean(rr_array) > 0 else 1.0
        consistency_score = max(0.0, 1.0 - min(1.0, rr_cv))
        
        detection_confidence = (peak_coverage * 0.6 + consistency_score * 0.4)
        
        quality_metrics = {
            'mean_hr_bpm': mean_hr_bpm,
            'mean_rr_ms': float(np.mean(rr_array)),
            'std_rr_ms': float(np.std(rr_array)),
            'min_rr_ms': float(np.min(rr_array)),
            'max_rr_ms': float(np.max(rr_array)),
            'num_intervals': len(rr_intervals_ms)
        }
        
        return {
            'success': True,
            'r_peak_indices': valid_indices,
            'r_peak_times_ms': r_peak_times_ms,
            'rr_intervals_ms': rr_intervals_ms,
            'filtered_signal': filtered_signal,
            'detection_confidence': detection_confidence,
            'quality_metrics': quality_metrics,
            'sampling_rate': sampling_rate
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'r_peak_indices': np.array([]),
            'r_peak_times_ms': [],
            'rr_intervals_ms': [],
            'filtered_signal': np.array([]),
            'detection_confidence': 0.0,
            'quality_metrics': {}
        }


def plot_detection_result(
    timestamps: np.ndarray,
    voltages: np.ndarray,
    result: Dict,
    episode_id: str,
    save_path: str = None
) -> plt.Figure:
    """
    Plot ECG signal with detected R-peaks and green vertical lines only.
    """
    # Create single subplot for ECG signal only
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    fig.suptitle(f"Biosppy R-R Interval Extraction: Episode {episode_id}", fontsize=14, fontweight='bold')
    
    # Convert timestamps to seconds for plotting
    if len(timestamps) > 0:
        time_s = (timestamps - timestamps[0]) / 1000.0
    else:
        time_s = np.arange(len(voltages)) / 100.0  # Assume 100 Hz
    
    # Plot ECG signal
    ax.plot(time_s, voltages, 'b-', linewidth=0.8, alpha=0.9, label='ECG Signal')
    
    # Get R-peak times
    r_peak_times_ms = result.get('r_peak_times_ms', [])
    
    if len(r_peak_times_ms) > 0:
        # Add green vertical lines at R-peak positions
        for i, r_time_ms in enumerate(r_peak_times_ms):
            r_time_s = (r_time_ms - timestamps[0]) / 1000.0
            ax.axvline(x=r_time_s, color='green', linewidth=1.5, alpha=0.7, 
                      label='R-peak' if i == 0 else '')
    
    ax.set_ylabel('Voltage (µV)', fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_title(f'ECG Signal with {len(r_peak_times_ms)} R-Peaks Detected', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    
    return fig


def plot_detection_result_strips(
    timestamps: np.ndarray,
    voltages: np.ndarray,
    result: Dict,
    episode_id: str,
    save_path: str = None,
    n_strips: int = 4,
    orientation: str = 'horizontal'
) -> plt.Figure:
    """
    Plot ECG signal split into multiple strips - shows ONLY filtered ECG with green R-peak lines.
    """
    # Use filtered signal from biosppy result
    filtered_signal = result.get('filtered_signal', voltages)
    if len(filtered_signal) == 0:
        filtered_signal = voltages
    
    # Calculate time in seconds
    if len(timestamps) > 0:
        time_s = (timestamps - timestamps[0]) / 1000.0
    else:
        time_s = np.arange(len(filtered_signal)) / 100.0
        
    total_duration = time_s[-1] - time_s[0]
    duration_per_strip = total_duration / n_strips
    
    # Setup subplots
    if orientation == 'horizontal':
        rows, cols = n_strips, 1
        figsize = (14, 2.5 * n_strips)
    else: # vertical
        rows, cols = 1, n_strips
        figsize = (5 * n_strips, 6)
        
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    fig.suptitle(f"Episode {episode_id} - Filtered ECG with R-Peaks", fontsize=12, fontweight='bold')
    
    if n_strips == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
        
    r_peak_times_ms = result.get('r_peak_times_ms', [])
    r_peak_times_s = [(t - timestamps[0]) / 1000.0 for t in r_peak_times_ms] if len(timestamps) > 0 else []
    
    for i in range(n_strips):
        ax = axes[i]
        start_time = i * duration_per_strip
        end_time = (i + 1) * duration_per_strip
        
        # Filter data for this strip
        mask = (time_s >= start_time) & (time_s <= end_time)
        t_strip = time_s[mask]
        v_strip = filtered_signal[mask]
        
        if len(t_strip) == 0:
            continue
            
        # Plot filtered ECG signal only
        ax.plot(t_strip, v_strip, 'b-', linewidth=0.8, alpha=0.9)
        
        # Plot R-peaks as green vertical lines only
        peaks_in_strip = [t for t in r_peak_times_s if start_time <= t <= end_time]
        for p in peaks_in_strip:
            ax.axvline(x=p, color='green', linewidth=1.2, alpha=0.8)
            
        # Clean styling - minimal
        ax.set_xlim(start_time, end_time)
        ax.set_ylabel('Voltage (µV)', fontsize=9)
        if orientation == 'horizontal' and i == n_strips - 1:
            ax.set_xlabel('Time (s)', fontsize=9)
        ax.set_title(f"{start_time:.1f}s - {end_time:.1f}s", fontsize=9, loc='left')
        
        # Light grid only
        ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
        
    return fig


def compare_rr_intervals(original_rr: List, biosppy_rr: List) -> Dict:
    """
    Compare original vs biosppy-detected R-R intervals.
    """
    if not original_rr or not biosppy_rr:
        return {
            'comparison_possible': False,
            'reason': 'Missing data'
        }
    
    orig = np.array(original_rr)
    bio = np.array(biosppy_rr)
    
    # Align lengths
    min_len = min(len(orig), len(bio))
    if min_len < 2:
        return {
            'comparison_possible': False,
            'reason': 'Insufficient data for comparison'
        }
    
    orig = orig[:min_len]
    bio = bio[:min_len]
    
    # Calculate differences
    diff = bio - orig
    
    return {
        'comparison_possible': True,
        'original_count': len(original_rr),
        'biosppy_count': len(biosppy_rr),
        'mean_difference_ms': float(np.mean(diff)),
        'std_difference_ms': float(np.std(diff)),
        'max_difference_ms': float(np.max(np.abs(diff))),
        'correlation': float(np.corrcoef(orig, bio)[0, 1]) if len(orig) > 1 else None,
        'rmse_ms': float(np.sqrt(np.mean(diff**2)))
    }


def calculate_time_since_last_r_peak(
    timestamps: np.ndarray,
    r_peak_times_ms: List[float]
) -> np.ndarray:
    """
    Calculate the time in milliseconds since the last R-peak for each timestamp.
    The counter resets to zero at each R-peak.
    """
    time_since_r_peak = np.zeros_like(timestamps, dtype=np.float64)
    
    if not r_peak_times_ms:
        return time_since_r_peak
        
    r_peak_idx = 0
    for i, ts in enumerate(timestamps):
        # Find the latest R-peak that occurred at or before the current timestamp
        while r_peak_idx < len(r_peak_times_ms) - 1 and r_peak_times_ms[r_peak_idx + 1] <= ts:
            r_peak_idx += 1
            
        last_r_peak_time = r_peak_times_ms[r_peak_idx]
        
        if ts >= last_r_peak_time:
            time_since_r_peak[i] = ts - last_r_peak_time
        else:
            # For timestamps before the first R-peak, we can leave it as 0 or handle as needed
            time_since_r_peak[i] = 0
            
    return time_since_r_peak


def main():
    """Main execution function."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Extract R-R intervals from ECG data using Biosppy',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    script_dir = Path(__file__).resolve().parent
    parser.add_argument(
        '--input',
        type=str,
        default=str(script_dir / 'episode_analysis_output.parquet'),
        help='Path to the input parquet file.'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=str(script_dir / 'ecg_visualizations'),
        help='Directory to save visualization plots.'
    )
    parser.add_argument(
        '--output-parquet',
        type=str,
        default=str(script_dir / 'output-data' / 'bsx_stj_episodes_biosppy_output.parquet'),
        help='Path to write the biosppy-enriched output parquet.'
    )
    args = parser.parse_args()

    # Get all unique episode IDs without loading the whole file
    pf = pq.ParquetFile(args.input)
    episode_ids = pf.read(columns=['episodeid']).to_pandas()['episodeid'].unique()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_episode_data = []

    for episode_id in tqdm(episode_ids, desc="Processing episodes"):
        print(f"Processing episode: {episode_id}")
        episode_df = pd.read_parquet(args.input, filters=[('episodeid', '==', episode_id)])
        
        combined_data = combine_strips_per_episode(episode_df)
        if not combined_data['success']:
            continue

        timestamps = combined_data['combined_timestamps']
        voltages = combined_data['combined_voltages']
        
        result = extract_rr_intervals_biosppy(timestamps, voltages)
        if not result['success']:
            continue

        # Add results to the dataframe
        episode_df['r_peak_indices'] = [result['r_peak_indices']] * len(episode_df)
        episode_df['rr_intervals_ms'] = [result['rr_intervals_ms']] * len(episode_df)
        all_episode_data.append(episode_df)

        # Create a directory for the episode
        episode_output_dir = output_dir / str(episode_id)
        episode_output_dir.mkdir(parents=True, exist_ok=True)

        sampling_rate = calculate_sampling_rate(timestamps)
        strip_length = int(10 * sampling_rate)

        for i, start_idx in enumerate(range(0, len(voltages), strip_length)):
            end_idx = start_idx + strip_length
            if end_idx > len(voltages):
                continue

            strip_voltages = voltages[start_idx:end_idx]
            strip_timestamps = timestamps[start_idx:end_idx]
            
            strip_result = extract_rr_intervals_biosppy(strip_timestamps, strip_voltages)

            save_path = episode_output_dir / f"strip{i+1}.png"
            plot_detection_result(strip_timestamps, strip_voltages, strip_result, f"{episode_id} - Strip {i+1}", save_path=str(save_path))
    
    # Save the dataframe with the new columns
    final_df = pd.concat(all_episode_data, ignore_index=True)
    output_file = Path(args.output_parquet)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_parquet(output_file, compression='snappy', index=False)
    print(f"Wrote enriched parquet to {output_file}")


if __name__ == "__main__":
    main()


