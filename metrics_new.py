from utils import *
from tqdm.notebook import tqdm
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
try:
    from sklearn.metrics import roc_auc_score, roc_curve
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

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

def compute_auroc(confidences, correctness):
    """
    Compute Area Under ROC Curve (AUROC).
    
    AUROC evaluates the model's ability to distinguish between correct and incorrect
    answers by confidence level. It measures the probability that a correct prediction
    has higher confidence than an incorrect one.
    
    Args:
        confidences: List or array of confidence scores
        correctness: List or array of correctness labels (0 for incorrect, 1 for correct)
        
    Returns:
        AUROC score (float between 0 and 1, where 1 is perfect)
        If no errors or no correct predictions exist, returns 0.5 (random performance)
    """
    confidences = np.array(confidences)
    correctness = np.array(correctness)
    
    # Check if we have both correct and incorrect predictions
    n_correct = np.sum(correctness)
    n_incorrect = len(correctness) - n_correct
    
    if n_correct == 0 or n_incorrect == 0:
        # Cannot compute ROC if all predictions are the same class
        return 0.5
    
    # Use sklearn if available
    if HAS_SKLEARN:
        try:
            from sklearn.metrics import roc_auc_score
            return float(roc_auc_score(correctness, confidences))
        except ValueError:
            return 0.5
    else:
        # Manual implementation using pair counting
        # AUC = (# pairs where correct has higher confidence than incorrect) / (total pairs)
        correct_confidences = confidences[correctness == 1]
        incorrect_confidences = confidences[correctness == 0]
        
        if len(correct_confidences) == 0 or len(incorrect_confidences) == 0:
            return 0.5
        
        # Count pairs where correct confidence > incorrect confidence
        correct_confidences = correct_confidences.reshape(-1, 1)
        incorrect_confidences = incorrect_confidences.reshape(1, -1)
        
        # Count pairs where correct > incorrect
        pairs_correct_ranked_higher = np.sum(correct_confidences > incorrect_confidences)
        # Count pairs where correct == incorrect (tie)
        pairs_tied = np.sum(correct_confidences == incorrect_confidences)
        
        total_pairs = n_correct * n_incorrect
        auroc = (pairs_correct_ranked_higher + 0.5 * pairs_tied) / total_pairs if total_pairs > 0 else 0.5
        return float(auroc)

def compute_prr(confidences, correctness, threshold):
    """
    Compute Prediction Rejection Rate (PRR) at a given threshold.
    
    PRR shows what fraction of errors can be avoided by rejecting predictions
    with low confidence below the threshold.
    
    PRR(τ) = (sum of errors where confidence < threshold) / (total number of errors)
    
    Args:
        confidences: List or array of confidence scores
        correctness: List or array of correctness labels (0 for incorrect, 1 for correct)
        threshold: Confidence threshold for rejection (τ)
        
    Returns:
        PRR score (float between 0 and 1)
        Returns 0 if there are no errors
    """
    confidences = np.array(confidences)
    correctness = np.array(correctness)
    
    # Find all errors (where correctness == 0)
    errors_mask = (correctness == 0)
    n_errors = np.sum(errors_mask)
    
    if n_errors == 0:
        return 0.0
    
    # Count errors with confidence below threshold
    errors_below_threshold = np.sum((confidences < threshold) & errors_mask)
    
    prr = float(errors_below_threshold / n_errors)
    return prr

def compute_prr_curve(confidences, correctness, thresholds=None):
    """
    Compute PRR values across multiple thresholds.
    
    Args:
        confidences: List or array of confidence scores
        correctness: List or array of correctness labels (0 for incorrect, 1 for correct)
        thresholds: Array of thresholds to evaluate. If None, uses 100 evenly spaced values.
        
    Returns:
        thresholds: Array of threshold values
        prr_values: Array of PRR values for each threshold
    """
    confidences = np.array(confidences)
    correctness = np.array(correctness)
    
    if thresholds is None:
        thresholds = np.linspace(0, 1, 100)
    
    prr_values = [compute_prr(confidences, correctness, tau) for tau in thresholds]
    
    return np.array(thresholds), np.array(prr_values)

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


def plot_roc_curve(confidences, correctness, title="ROC Curve", save_path=None):
    """
    Plot ROC curve and display AUROC score.
    
    Args:
        confidences: List or array of confidence scores
        correctness: List or array of correctness labels (0 or 1)
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    confidences = np.array(confidences)
    correctness = np.array(correctness)
    
    auroc = compute_auroc(confidences, correctness)
    
    # Compute ROC curve
    if HAS_SKLEARN:
        try:
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve(correctness, confidences)
        except (ImportError, ValueError):
            # Fallback: simple approximation
            thresholds = np.linspace(1, 0, 100)
            fpr = []
            tpr = []
            for threshold in thresholds:
                pred = (confidences >= threshold).astype(int)
                tp = np.sum((pred == 1) & (correctness == 1))
                fp = np.sum((pred == 1) & (correctness == 0))
                tn = np.sum((pred == 0) & (correctness == 0))
                fn = np.sum((pred == 0) & (correctness == 1))
                
                tpr_val = tp / (tp + fn) if (tp + fn) > 0 else 0
                fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0
                tpr.append(tpr_val)
                fpr.append(fpr_val)
            fpr = np.array(fpr)
            tpr = np.array(tpr)
    else:
        # Manual computation
        thresholds = np.linspace(1, 0, 100)
        fpr = []
        tpr = []
        for threshold in thresholds:
            pred = (confidences >= threshold).astype(int)
            tp = np.sum((pred == 1) & (correctness == 1))
            fp = np.sum((pred == 1) & (correctness == 0))
            tn = np.sum((pred == 0) & (correctness == 0))
            fn = np.sum((pred == 0) & (correctness == 1))
            
            tpr_val = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0
            tpr.append(tpr_val)
            fpr.append(fpr_val)
        fpr = np.array(fpr)
        tpr = np.array(tpr)
    
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUROC: {auroc:.4f})')
    plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')
    
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_prr_curve(confidences, correctness, thresholds=None, title="PRR Curve", save_path=None):
    """
    Plot Prediction Rejection Rate curve across thresholds.
    
    Args:
        confidences: List or array of confidence scores
        correctness: List or array of correctness labels (0 or 1)
        thresholds: Array of thresholds to evaluate. If None, uses 100 evenly spaced values.
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    thresholds_arr, prr_values = compute_prr_curve(confidences, correctness, thresholds)
    
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds_arr, prr_values, 'b-', linewidth=2, label='PRR')
    
    plt.xlabel("Confidence Threshold (τ)", fontsize=12)
    plt.ylabel("Prediction Rejection Rate", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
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
               'average_confidence', 'ece', 'auroc', 'prr', 'n_total']
    available_columns = [c for c in columns if c in df.columns]
    df_summary = df[available_columns]
    
    # Format numbers
    if 'accuracy' in df_summary.columns:
        df_summary['accuracy'] = df_summary['accuracy'].apply(lambda x: f"{x:.4f}")
    if 'average_confidence' in df_summary.columns:
        df_summary['average_confidence'] = df_summary['average_confidence'].apply(lambda x: f"{x:.4f}")
    if 'ece' in df_summary.columns:
        df_summary['ece'] = df_summary['ece'].apply(lambda x: f"{x:.4f}")
    if 'auroc' in df_summary.columns:
        df_summary['auroc'] = df_summary['auroc'].apply(lambda x: f"{x:.4f}")
    if 'prr' in df_summary.columns:
        df_summary['prr'] = df_summary['prr'].apply(lambda x: f"{x:.4f}")
    
    if save_path:
        df_summary.to_csv(save_path, index=False)
        print(f"Saved results table to {save_path}")
    else:
        print(df_summary.to_string(index=False))
    
    return df_summary