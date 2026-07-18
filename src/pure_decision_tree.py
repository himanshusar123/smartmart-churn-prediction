import numpy as np
import pandas as pd

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None, prob=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.prob = prob
        
    def is_leaf_node(self):
        return self.value is not None

class PureDecisionTreeClassifier:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        
    def _gini(self, y):
        m = len(y)
        if m == 0:
            return 0.0
        p = np.bincount(y) / m
        return 1.0 - np.sum(p ** 2)
        
    def _best_split(self, X, y, num_features):
        best_gain = -1.0
        split_idx, split_thresh = None, None
        
        m, n = X.shape
        if m <= self.min_samples_split:
            return None, None
            
        current_gini = self._gini(y)
        
        # Check all features
        for feat_idx in range(num_features):
            X_column = X[:, feat_idx]
            thresholds = np.unique(X_column)
            
            # If too many unique values, subsample to speed up training
            if len(thresholds) > 50:
                thresholds = np.percentile(X_column, np.linspace(0, 100, 50))
                
            for thresh in thresholds:
                # Split indices
                left_idx = np.where(X_column <= thresh)[0]
                right_idx = np.where(X_column > thresh)[0]
                
                if len(left_idx) == 0 or len(right_idx) == 0:
                    continue
                    
                # Calculate Gini impurity of child nodes
                w_left = len(left_idx) / m
                w_right = len(right_idx) / m
                gini_left = self._gini(y[left_idx])
                gini_right = self._gini(y[right_idx])
                child_gini = w_left * gini_left + w_right * gini_right
                
                # Information Gain
                gain = current_gini - child_gini
                
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_thresh = thresh
                    
        return split_idx, split_thresh

    def fit(self, X, y):
        # Convert pandas DataFrame/Series to numpy arrays
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
            
        # Ensure y is integer
        y = y.astype(int)
        
        self.num_classes_ = len(np.unique(y))
        self.num_features_ = X.shape[1]
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _build_tree(self, X, y, depth):
        num_samples, num_features = X.shape
        num_labels = len(np.unique(y))
        
        # Check stopping criteria
        if (depth >= self.max_depth or 
            num_labels == 1 or 
            num_samples < self.min_samples_split):
            
            counts = np.bincount(y)
            # Pad counts if some classes are missing
            if len(counts) < 2:
                counts = np.append(counts, [0] * (2 - len(counts)))
            
            prob = counts / np.sum(counts)
            leaf_value = np.argmax(counts)
            return Node(value=leaf_value, prob=prob)
            
        # Find best split
        feat_idx, thresh = self._best_split(X, y, num_features)
        
        if feat_idx is None:
            counts = np.bincount(y)
            if len(counts) < 2:
                counts = np.append(counts, [0] * (2 - len(counts)))
            prob = counts / np.sum(counts)
            leaf_value = np.argmax(counts)
            return Node(value=leaf_value, prob=prob)
            
        # Split and recurse
        left_mask = X[:, feat_idx] <= thresh
        right_mask = X[:, feat_idx] > thresh
        
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return Node(feature=feat_idx, threshold=thresh, left=left_child, right=right_child)

    def _predict_row(self, node, x):
        if node.is_leaf_node():
            return node.value
            
        if x[node.feature] <= node.threshold:
            return self._predict_row(node.left, x)
        return self._predict_row(node.right, x)

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        predictions = [self._predict_row(self.root, x) for x in X]
        return np.array(predictions)

    def _predict_proba_row(self, node, x):
        if node.is_leaf_node():
            return node.prob
            
        if x[node.feature] <= node.threshold:
            return self._predict_proba_row(node.left, x)
        return self._predict_proba_row(node.right, x)

    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        probs = [self._predict_proba_row(self.root, x) for x in X]
        return np.array(probs)
        
    @property
    def feature_importances_(self):
        """
        Simple feature importances based on depth of feature splits.
        Features split closer to the root are more important.
        """
        importances = np.zeros(self.num_features_)
        
        def traverse(node, weight=1.0):
            if node.is_leaf_node():
                return
            importances[node.feature] += weight
            traverse(node.left, weight * 0.5)
            traverse(node.right, weight * 0.5)
            
        if self.root:
            traverse(self.root)
            
        total = np.sum(importances)
        if total > 0:
            importances /= total
        return importances
