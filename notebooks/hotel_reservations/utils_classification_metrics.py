
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import label_binarize


IMAGE_PATH = '../../hotel-reservations/images'
os.makedirs(IMAGE_PATH, exist_ok=True)


def get_confusion_matrix(y_true, y_pred):
    """
    Computes the confusion matrix for the given true and predicted labels.

    Parameters:
        y_true (array-like): True labels.
        y_pred (array-like): Predicted labels.
    """

    cm = confusion_matrix(y_true, y_pred)
    return cm


def print_classification_report(y_true, y_pred):
    """
    Prints the classification report for the given true and predicted labels.

    Parameters:
        y_true (array-like): True labels.
        y_pred (array-like): Predicted labels.
    """

    report = classification_report(y_true, y_pred)
    print(report)


def print_classification_metrics(y_true, y_pred, average='weighted'):
    """
    Prints various classification metrics for the given true and predicted labels.

    Parameters:
        y_true (array-like): True labels.
        y_pred (array-like): Predicted labels.
    """

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average=average, zero_division=0)
    recall = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")


def get_roc_auc(y_true, y_pred_proba, algorithm="knn", n_classes=2, plot_roc_curve=True, save_plot=True):
    """
    Computes the ROC AUC score and plots the ROC curve.

    Parameters:
        y_true (array-like): True labels.
        y_pred_proba (array-like): For binary — 1D array of positive-class probabilities
                                   (or 2D shape (n,2), uses column 1).
                                   For multi-class — 2D array of shape (n, n_classes).
        algorithm (str): Name of the algorithm used for saving the plot.
        n_classes (int): Number of classes. Use 2 for binary classification.
    """

    if n_classes == 2:
        proba = np.array(y_pred_proba)
        if proba.ndim == 2:
            proba = proba[:, 1]
        fpr, tpr, _ = roc_curve(y_true, proba)
        roc_auc = auc(fpr, tpr)
        if plot_roc_curve:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.plot(fpr, tpr, color='#e53935', linewidth=2,
                label=f'ROC крива (AUC = {roc_auc:.3f})')
    else:
        y_bin = label_binarize(y_true, classes=list(range(n_classes)))
        roc_auc = roc_auc_score(y_true, y_pred_proba, average='weighted', multi_class='ovr')
        colors = plt.cm.tab10.colors
        for i in range(n_classes):
            fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], np.array(y_pred_proba)[:, i])
            auc_i = auc(fpr_i, tpr_i)
            if plot_roc_curve:
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.plot(fpr_i, tpr_i, color=colors[i % 10], linewidth=1.8,
                    label=f'Класа {i} (AUC = {auc_i:.3f})')

    if plot_roc_curve:
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
        ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
        ax.set_title(f'ROC крива — {algorithm.upper()}', fontsize=14)
        ax.legend(loc='lower right')
        plt.tight_layout()
        if save_plot:
            plt.savefig(os.path.join(IMAGE_PATH, f'{algorithm}_roc_curve.png'), bbox_inches='tight', dpi=150)
        plt.show()

    return roc_auc


def plot_confusion_matrix(y_true, y_pred, labels=None, algorithm="knn", title='Матрица конфузије', cmap='Blues', save_plot=True):
    """
    Plots and saves an elegantly sized confusion matrix for documents/practicums.
    """
    cm = get_confusion_matrix(y_true, y_pred)

    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    # 1. Смањена димензија фигуре (одлична пропорција за штампу/Sphinx)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    
    # 2. Подешавање аннотација (annot_kws контролише фонт бројева унутар матрице)
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap=cmap, 
        ax=ax,
        cbar=False,  # Опционо: уклања колор-бар са стране да додатно уштеди простор
        annot_kws={"size": 13},  # Бројеви у матрици постају уочљиви
        xticklabels=labels,
        yticklabels=labels
    )
    
    # 3. Повећани и јасни фонтови за лабеле и наслов
    ax.set_xlabel('Предвиђене класе', fontsize=11)
    ax.set_ylabel('Стварне класе', fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    
    # 4. Подешавање ожака на осама
    ax.tick_params(axis='both', labelsize=10)
    
    plt.tight_layout()

    if save_plot:
        # Виши DPI (300) обезбеђује оштрину и при мањој димензији слике у PDF-u/HTML-u
        plt.savefig(
            os.path.join(IMAGE_PATH, f'{algorithm}_confusion_matrix.png'), 
            bbox_inches='tight', 
            dpi=300
        )

    plt.show()
