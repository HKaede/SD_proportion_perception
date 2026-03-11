"""
Analysis of Top Selection Tendency

This script analyzes the overall tendency for selecting top across all trials
for each participant, regardless of the top_ratio. A one-sample t-test is performed
to test whether the mean proportion differs from chance level (50).
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp


def response_count(df, response):
    """
    Calculate the proportion of trials where a specific response was made.
    
    Args:
        df: DataFrame containing response data
        response: Target response key (e.g., 'up' or 'down')
    
    Returns:
        float: Proportion of target response (%)
    """
    choice_count = 0
    count = 0
    
    for i in range(df.shape[0]):
        if df.iat[i, 1] == response:
            choice_count += 1
        count += 1
    
    try:
        return choice_count / count * 100
    except ZeroDivisionError:
        return 0


def load_and_process_data(file_path):
    """
    Load participant data and determine response key assignment.
    
    Args:
        file_path: Path to the CSV file
    
    Returns:
        tuple: (DataFrame, top_response_key, bottom_response_key)
    """
    df = pd.read_csv(file_path, header=0)
    df = df[['top_ratio', 'key_resp.keys']]
    
    top_res = 'up'
    bottom_res = 'down'

    # Remove practice trials (rows 0-5) and invalid row (216)
    df = df[['top_ratio', 'key_resp.keys']]
    df = df.drop(index=list(range(0, 6)) + [216], errors='ignore')

    return df, top_res, bottom_res

def calculate_top_preference(file_path):
    """
    Calculate the proportion of top selections for a participant.

    Args:
        file_path: Path to participant's CSV file
    
    Returns:
        float: Proportion of top selections
    """
    df, top_res, bottom_res = load_and_process_data(file_path)
    top_proportion = response_count(df, top_res)
    return top_proportion

def perform_statistical_test(top_proportions):
    """
    Perform one-sample t-test against chance level (50).
    
    Args:
        top_proportions: Array of top selection proportions
    """
    print("\n=== Statistical Analysis ===")
    print(f"Number of participants: {len(top_proportions)}")
    print(f"Mean proportion: {np.mean(top_proportions):.3f}")
    print(f"SD: {np.std(top_proportions):.3f}")
    print(f"SEM: {np.std(top_proportions) / np.sqrt(len(top_proportions)):.3f}")

    t_value, p_value = ttest_1samp(top_proportions, 50)
    print(f"\nOne-sample t-test (test value = 50):")
    print(f"  df: {len(top_proportions) - 1}")
    print(f"  t-value: {t_value:.3f}")
    print(f"  p-value: {p_value:.4f}")


def plot_top_preference(top_proportions):
    """
    Create visualization of top preference analysis.

    Args:
        top_proportions: Array of top selection proportions
    """
    # Set font to Helvetica
    plt.rcParams['font.family'] = 'Helvetica'
    
    plt.figure(figsize=(3, 6))
    
    # Plot mean with error bars (SEM)
    plt.errorbar(
        0.5, np.mean(top_proportions),
        yerr=np.std(top_proportions) / np.sqrt(len(top_proportions)),
        fmt='o',
        markersize=10,
        markerfacecolor='#2171b5',
        markeredgecolor='#2171b5',
        ecolor='#2171b5',
        elinewidth=3,
        capsize=6
    )
    
    # Axis configuration
    plt.xticks([])
    plt.yticks([45, 50, 55], fontsize=18)
    plt.tick_params(axis='both', labelsize=18)
    plt.ylabel('Proportion of Upper Triangle Selected (%)', fontsize=20)
    plt.xlim(0, 1)
    plt.ylim(45, 55)

    # Reference line at chance level (50)
    plt.hlines(50, 0, 3, colors='gray', linestyles=':', linewidth=1)
    
    plt.tight_layout()
    plt.show()
    
def get_top_proportions():
    """
    Calculates and returns a list of top selection proportions for all participants.
    """
    # Get script directory and participant files
    script_dir = os.path.dirname(os.path.abspath(__file__))
    participants = glob.glob(os.path.join(script_dir, "processed_data/*.csv"))
    
    # Calculate top triangle selection proportions
    top_proportions = []
    for file_path in participants:
        top_prop = calculate_top_preference(file_path)
        top_proportions.append(top_prop)

    return np.array(top_proportions) / 100  # Returns a numpy array


def main():
    """Main execution function."""
    # Get script directory and participant files
    script_dir = os.path.dirname(os.path.abspath(__file__))
    participants = glob.glob(os.path.join(script_dir, "processed_data/*.csv"))

    print(f"Analyzing top triangle preference for {len(participants)} participants...")

    # Calculate top triangle selection proportion for each participant
    top_proportions = []
    for file_path in participants:
        top_prop = calculate_top_preference(file_path)
        top_proportions.append(top_prop)

    top_proportions = np.array(top_proportions)

    # Statistical analysis
    perform_statistical_test(top_proportions)

    # Visualization
    print("\nGenerating visualization...")
    plot_top_preference(top_proportions)
    
if __name__ == "__main__":
    main()