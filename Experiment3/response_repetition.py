"""
Response Repetition Analysis

This script analyzes the tendency for participants to repeat their previous responses
(up or down key press) regardless of stimulus assignment. Statistical tests and 
visualization are performed to evaluate response repetition patterns.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp


def get_next_rows(df, values):
    """
    Get rows that follow trials with a specified response (up or down) during difficult discriminations (45%, 50%, 55%).
    
    Args:
        df: DataFrame to search
        values: List of response values to match
    
    Returns:
        DataFrame containing the next rows after difficult trials with matching responses
    """
    indices = df[df['key_resp.keys'].isin(values) & df['top_ratio'].isin([0.45,0.5,0.55])].index + 1
    # Exclude indices that exceed the DataFrame range
    indices = indices[indices < len(df)]
    return df.loc[indices]


def response_count(df, response):
    """
    Calculate the proportion of repeating the previous response.
    
    Args:
        df: DataFrame containing response data
        response: Target response key (e.g., 'up' or 'down')
    
    Returns:
        float: Proportion of repeating the previous response (%)
    """
    repeat_count = 0
    amount = 0
    
    for i in range(df.shape[0]):
        if df.iat[i, 1] == response:
            repeat_count += 1
        amount += 1
    
    try:
        return repeat_count / amount * 100
    except ZeroDivisionError:
        return 0


def analyze_repetition_rate(file_path):
    """
    Analyze response repetition rates following difficult discrimination trials.
    
    Difficult discriminations: 45%, 50%, 55% top triangle ratio
    
    Args:
        file_path: Path to participant's CSV file
    
    Returns:
        tuple: (up_repetition_rate, down_repetition_rate)
    """
    df = pd.read_csv(file_path, header=0)
    df = df[['top_ratio', 'key_resp.keys']]
    df = df.iloc[6:]  # Remove first 6 practice trials
    
    # Get trials following 'up' responses
    df_up = get_next_rows(df, ['up'])
    df_up = df_up.dropna()

    # Get trials following 'down' responses
    df_down = get_next_rows(df, ['down'])
    df_down = df_down.dropna()
    
    # Calculate repetition rates
    up_repeat = response_count(df_up, 'up')
    down_repeat = response_count(df_down, 'down')
    
    return up_repeat, down_repeat


def perform_statistical_tests(up_repeats, down_repeats):
    """
    Perform one-sample t-tests against chance level (0.5).
    
    Args:
        up_repeats: Array of up response repetition rates
        down_repeats: Array of down response repetition rates
    """
    print("\n=== Statistical Analysis ===")
    
    print("\nUp Response Repetition:")
    t_value, p_value = ttest_1samp(up_repeats, 50)
    print(f"  Mean: {np.mean(up_repeats):.3f} ± {np.std(up_repeats):.3f}")
    print(f"  df: {len(up_repeats) - 1}")
    print(f"  t-value: {t_value:.3f}")
    print(f"  p-value: {p_value:.4f}")

    print("\nDown Response Repetition:")
    t_value, p_value = ttest_1samp(down_repeats, 50)
    print(f"  Mean: {np.mean(down_repeats):.3f} ± {np.std(down_repeats):.3f}")
    print(f"  df: {len(down_repeats) - 1}")
    print(f"  t-value: {t_value:.3f}")
    print(f"  p-value: {p_value:.4f}")


def plot_repetition_patterns(up_repeats, down_repeats):
    """
    Create visualization of response repetition analysis.
    
    Args:
        up_repeats: Array of up response repetition rates
        down_repeats: Array of down response repetition rates
    """
    # Set font to Helvetica
    plt.rcParams['font.family'] = 'Helvetica'
    
    plt.figure(figsize=(3, 6))
    
    # Plot up response repetition with error bars
    plt.errorbar(
        1, np.mean(up_repeats),
        yerr=np.std(up_repeats)/ np.sqrt(len(up_repeats)),
        fmt='o',
        markersize=10,
        markerfacecolor='#08519c',      
        markeredgecolor='#08519c',
        ecolor='#08519c',
        elinewidth=3,
        capsize=6
    )
    
    # Plot down response repetition with error bars
    plt.errorbar(
        2, np.mean(down_repeats),
        yerr=np.std(down_repeats)/ np.sqrt(len(down_repeats)),
        fmt='o',
        markersize=10,
        markerfacecolor='#4292c6',      
        markeredgecolor='#4292c6',
        ecolor='#4292c6',
        elinewidth=3,
        capsize=6
    )
    
    
    
    # Axis configuration
    plt.xticks([1, 2], ['Up', 'Down'], fontsize=18)
    plt.yticks([45, 50, 55], fontsize=18)
    plt.tick_params(axis='both', labelsize=18)
    plt.ylabel('Proportion of Repeated Responses (%)', fontsize=20)
    plt.xlabel('Previous Response', fontsize=20)
    plt.ylim(45, 55)
    plt.xlim(0, 3)
    
    # Reference line at chance level (0.5)
    plt.hlines(50, 0, 3, colors='gray', linestyles=':', linewidth=1)
    
    plt.tight_layout()
    plt.show()


def main():
    """Main execution function."""
    # Get script directory and participant files
    script_dir = os.path.dirname(os.path.abspath(__file__))
    participants = glob.glob(os.path.join(script_dir, "processed_data/*.csv"))
    
    print(f"Analyzing response repetition for {len(participants)} participants...")
    
    # Arrays to store repetition rates
    up_repeats = []
    down_repeats = []
    
    # Process each participant
    for file_path in participants:
        up_repeat, down_repeat = analyze_repetition_rate(file_path)
        up_repeats.append(up_repeat)
        down_repeats.append(down_repeat)

    up_repeats = np.array(up_repeats)
    down_repeats = np.array(down_repeats)
    
    # Statistical analysis
    perform_statistical_tests(up_repeats, down_repeats)
    
    # Visualization
    print("\nGenerating visualization...")
    plot_repetition_patterns(up_repeats, down_repeats)

if __name__ == "__main__":
    main()
