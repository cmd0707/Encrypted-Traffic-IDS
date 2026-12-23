from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


def binary_metrics(targets, probabilities, threshold=0.5):
    predictions = (probabilities > threshold).astype('int64')
    return {
        'accuracy': float(accuracy_score(targets, predictions)),
        'recall_macro': float(recall_score(targets, predictions, average='macro', zero_division=0)),
        'f1_macro': float(f1_score(targets, predictions, average='macro', zero_division=0)),
        'attack_recall': float(recall_score(targets, predictions, pos_label=1, zero_division=0)),
        'attack_f1': float(f1_score(targets, predictions, pos_label=1, zero_division=0)),
        'confusion_matrix': confusion_matrix(targets, predictions, labels=[0, 1]).tolist(),
    }
