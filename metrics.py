from utils import *
from tqdm.notebook import tqdm
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score


def compute_self_consistency(prompt, model_name=None, base_url="http://0.0.0.0:5042/v1", 
                            n_queries=10, use_chat=False):
    """
    Compute self-consistency score by querying the model multiple times.
    
    Args:
        prompt: Prompt to the model with the math problem
        model_name: Model name (required for vLLM)
        base_url: Base URL for the vLLM server
        n_queries: Number of times to query the model
        use_chat: Whether to use chat/completions endpoint
        
    Returns:
        Self-consistency score (count of most frequent answer / n_queries)
    """
    pred_answers = []

    for i in tqdm(range(n_queries), desc="Computing self-consistency"):
        try:
            response = prompt_api(prompt, model_name=model_name, base_url=base_url, use_chat=use_chat)
            
            # Extract text from response
            if "choices" in response and len(response["choices"]) > 0:
                choice = response["choices"][0]
                if "text" in choice:
                    text = choice["text"]
                elif "message" in choice:
                    text = choice["message"]["content"]
                else:
                    # Fallback to logprobs tokens
                    if "logprobs" in choice and choice["logprobs"]:
                        logprobs = choice["logprobs"]
                        if "tokens" in logprobs:
                            tokens = logprobs["tokens"]
                            text = "".join(tokens)
                        else:
                            text = ""
                    else:
                        text = ""
            else:
                text = ""
            
            pred_answer = extract_boxed_number(text)
            if pred_answer is None:
                pred_answers.append("None")
            else:
                pred_answers.append(str(pred_answer))
        except Exception as e:
            print(f"Error in query {i}: {e}")
            pred_answers.append("Error")

    counts = Counter(pred_answers)
    if len(counts) == 0:
        return 0.0
    most_common_count = counts.most_common(1)[0][1]
    return most_common_count / n_queries

def compute_ece(confidences, correctness, n_bins=10):
    confidences = np.array(confidences)
    correctness = np.array(correctness)
    bins = np.linspace(0, 1, n_bins + 1)

    ece = 0.0
    bin_accs, bin_confs = [], []

    for i in range(n_bins):
        low, high = bins[i], bins[i+1]
        mask = (confidences >= low) & (confidences < high) if i < n_bins-1 else (confidences >= low) & (confidences <= high)
        count = mask.sum()
        if count == 0:
            bin_accs.append(0)
            bin_confs.append(0)
            continue
        acc = correctness[mask].mean()
        conf = confidences[mask].mean()
        ece += (float(count) / float(len(confidences))) * abs(float(acc) - float(conf))
        bin_accs.append(acc)
        bin_confs.append(conf)
    
    # print(bin_accs)
    # print(bin_confs)
    # print(np.array(bin_accs) * 100)
    # print("Bin counts:", [(bins[i], bins[i+1], ((confidences >= bins[i]) & (confidences < bins[i+1])).sum()) for i in range(n_bins)])
    
    return ece, np.array(bin_accs), np.array(bin_confs), bins

def compute_roc_auc(confidences, correctness):
    """
    Compute ROC-AUC score.
    
    Args:
        confidences: List or array of confidence scores
        correctness: List or array of correctness labels (0 or 1)
        
    Returns:
        ROC-AUC score (float)
    """
    confidences = np.array(confidences)
    correctness = np.array(correctness)
    
    # Handle edge cases
    if len(np.unique(correctness)) < 2:
        # Need at least one positive and one negative sample
        return np.nan
    
    try:
        roc_auc = roc_auc_score(correctness, confidences)
        return float(roc_auc)
    except ValueError as e:
        print(f"Warning: Could not compute ROC-AUC: {e}")
        return np.nan

def compute_prr(confidences, correctness, threshold=None):
    """
    Compute Prediction Rejection Rate (PRR).
    
    PRR measures the percentage of predictions that are rejected based on a confidence threshold.
    At a given threshold, predictions with confidence < threshold are rejected.
    
    Args:
        confidences: List or array of confidence scores
        correctness: List or array of correctness labels (0 or 1)
        threshold: Confidence threshold for rejection. If None, returns PRR curve data.
        
    Returns:
        If threshold is provided: tuple of (rejection_rate, accuracy_of_remaining)
        If threshold is None: tuple of (thresholds, rejection_rates, accuracies_of_remaining)
    """
    confidences = np.array(confidences)
    correctness = np.array(correctness)
    
    if threshold is not None:
        # Single threshold computation
        mask = confidences >= threshold
        n_rejected = np.sum(~mask)
        n_total = len(confidences)
        rejection_rate = float(n_rejected) / float(n_total) if n_total > 0 else 0.0
        
        if np.sum(mask) > 0:
            accuracy_of_remaining = float(np.mean(correctness[mask]))
        else:
            accuracy_of_remaining = np.nan  # No predictions remaining
            
        return rejection_rate, accuracy_of_remaining
    else:
        # Return PRR curve data
        thresholds = np.sort(confidences)
        rejection_rates = []
        accuracies_of_remaining = []
        
        for t in thresholds:
            mask = confidences >= t
            n_rejected = np.sum(~mask)
            n_total = len(confidences)
            rejection_rate = float(n_rejected) / float(n_total) if n_total > 0 else 0.0
            
            if np.sum(mask) > 0:
                accuracy_of_remaining = float(np.mean(correctness[mask]))
            else:
                accuracy_of_remaining = np.nan
                
            rejection_rates.append(rejection_rate)
            accuracies_of_remaining.append(accuracy_of_remaining)
        
        return np.array(thresholds), np.array(rejection_rates), np.array(accuracies_of_remaining)

def plot_calibration(confidences, correctness, title="LLM Calibration", n_bins=10, save_path=None):
    """
    Plot calibration curve with ECE.
    
    Args:
        confidences: List of confidence scores
        correctness: List of correctness labels (0 or 1)
        title: Plot title
        n_bins: Number of bins for calibration
        save_path: Path to save the plot (optional)
    """
    ece, bin_accs, bin_confs, bins = compute_ece(confidences, correctness, n_bins)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    width = 1.0 / n_bins

    plt.figure(figsize=(10, 6))
    plt.bar(bin_centers, bin_accs * 100, width=width, color="steelblue", edgecolor="black", label="Accuracy")
    plt.bar(bin_centers, (bin_confs - bin_accs) * 100, width=width,
            bottom=bin_accs * 100, color="salmon", alpha=0.7, label="Gap (Overconfidence)")
    plt.plot([0, 1], [0, 100], 'r--', label="Perfect Calibration", linewidth=2)

    plt.xlabel("Confidence", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.title(f"{title}\nECE: {ece:.4f}", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 100)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_confidence_distribution(confidences, title="Confidence Distribution", n_bins=20, save_path=None):
    """Plot confidence distribution histogram."""
    plt.figure(figsize=(10, 6))
    plt.hist(confidences, bins=n_bins, range=(0, 1), edgecolor='black', alpha=0.7)
    plt.xlabel("Confidence", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_calibration_comparison(results_dict, title="Calibration Comparison", n_bins=10, save_path=None):
    """
    Plot calibration curves for multiple experiments.
    
    Args:
        results_dict: Dictionary of {experiment_name: (confidences, correctness)}
        title: Plot title
        n_bins: Number of bins
        save_path: Path to save the plot
    """
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(results_dict)))
    
    for (name, (confidences, correctness)), color in zip(results_dict.items(), colors):
        ece, bin_accs, bin_confs, bins = compute_ece(confidences, correctness, n_bins)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        
        plt.plot(bin_centers, bin_accs * 100, 'o-', label=f"{name} (ECE: {ece:.4f})", 
                color=color, linewidth=2, markersize=8)
    
    plt.plot([0, 1], [0, 100], 'r--', label="Perfect Calibration", linewidth=2)
    plt.xlabel("Confidence", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 100)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_prr_curve(confidences, correctness, title="PRR Curve", save_path=None):
    """
    Plot Prediction Rejection Rate curve showing accuracy vs rejection rate.
    
    Args:
        confidences: List or array of confidence scores
        correctness: List or array of correctness labels (0 or 1)
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    prr_result = compute_prr(confidences, correctness, threshold=None)
    thresholds, rejection_rates, accuracies = prr_result
    
    # Filter out NaN values
    valid_mask = ~np.isnan(accuracies)
    rejection_rates_filtered = rejection_rates[valid_mask]
    accuracies_filtered = accuracies[valid_mask]
    
    plt.figure(figsize=(10, 6))
    plt.plot(rejection_rates_filtered * 100, accuracies_filtered * 100, 'b-', linewidth=2, label="Accuracy vs Rejection Rate")
    
    # Add baseline (accuracy with no rejection)
    baseline_acc = float(np.mean(correctness)) * 100
    plt.axhline(y=baseline_acc, color='r', linestyle='--', linewidth=2, label=f"Baseline Accuracy: {baseline_acc:.2f}%")
    
    plt.xlabel("Rejection Rate (%)", fontsize=12)
    plt.ylabel("Accuracy of Remaining Predictions (%)", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()
    
    plt.close()



def create_results_table(metrics_list, save_path=None):
    """
    Create a summary table from multiple experiment metrics.
    
    Args:
        metrics_list: List of dictionaries with metrics
        save_path: Path to save the table (optional)
    """
    df = pd.DataFrame(metrics_list)
    
    # Select relevant columns
    columns = ['model', 'dataset', 'confidence_level', 'accuracy', 
               'average_confidence', 'ece', 'n_total']
    available_columns = [c for c in columns if c in df.columns]
    df_summary = df[available_columns]
    
    # Format numbers
    if 'accuracy' in df_summary.columns:
        df_summary['accuracy'] = df_summary['accuracy'].apply(lambda x: f"{x:.4f}")
    if 'average_confidence' in df_summary.columns:
        df_summary['average_confidence'] = df_summary['average_confidence'].apply(lambda x: f"{x:.4f}")
    if 'ece' in df_summary.columns:
        df_summary['ece'] = df_summary['ece'].apply(lambda x: f"{x:.4f}")
    
    if save_path:
        df_summary.to_csv(save_path, index=False)
        print(f"Saved results table to {save_path}")
    else:
        print(df_summary.to_string(index=False))
    
    return df_summary