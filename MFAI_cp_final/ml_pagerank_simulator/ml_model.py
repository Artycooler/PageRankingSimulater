import numpy as np

class LinearRegressionModel:
    def __init__(self, ridge_alpha=0.1):
        self.weights = None
        self.ridge_alpha = ridge_alpha
        self.mean = None
        self.std = None

    def fit(self, X, y):
        # Calculate scaling parameters
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)
        self.std[self.std == 0] = 1.0  # Prevent division by zero
        
        # Scale features
        X_scaled = (X - self.mean) / self.std
        
        # Add bias term (column of 1s)
        X_b = np.c_[np.ones((X_scaled.shape[0], 1)), X_scaled]
        
        # Ridge regression: (X^T * X + alpha * I) * w = X^T * y
        I = np.eye(X_b.shape[1])
        I[0, 0] = 0  # Do not regularize the bias term
        
        # Normal equation for exact mathematical solution
        A = X_b.T.dot(X_b) + self.ridge_alpha * I
        b = X_b.T.dot(y)
        
        # Solve for weights using NumPy's linear algebra solver
        self.weights = np.linalg.solve(A, b)

    def predict(self, X):
        # Scale features using training statistics
        X_scaled = (X - self.mean) / self.std
        # Add bias term
        X_b = np.c_[np.ones((X_scaled.shape[0], 1)), X_scaled]
        return X_b.dot(self.weights)

    @property
    def feature_importances_(self):
        # Absolute weights after standardizing represent feature importances
        return np.abs(self.weights[1:])


def train_test_split(X, y, test_size=0.2, random_state=42):
    """Custom train-test split function without using scikit-learn."""
    np.random.seed(random_state)
    indices = np.random.permutation(X.shape[0])
    test_set_size = int(X.shape[0] * test_size)
    
    test_indices = indices[:test_set_size]
    train_indices = indices[test_set_size:]
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def mean_squared_error(y_true, y_pred):
    """Custom Mean Squared Error function."""
    return np.mean((y_true - y_pred) ** 2)


def r2_score(y_true, y_pred):
    """Custom R^2 Score function."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1 - (ss_res / ss_tot)


def train_pagerank_model(features_df, pagerank_scores):
    """
    Trains a mathematical machine learning model (Ridge Linear Regression) 
    to approximate the PageRank scores based on the extracted node features.
    No scikit-learn or built-in ML libraries are used.
    
    Args:
        features_df (pd.DataFrame): DataFrame containing node features.
        pagerank_scores (np.array): Array of actual computed PageRank scores.
        
    Returns:
        tuple containing:
        - The trained model
        - Mean Squared Error (MSE)
        - R² Score
        - y_test (Actual values for the test set)
        - y_pred (Predicted values for the test set)
        - feature_importances (Importance array of features)
    """
    if features_df.empty or len(pagerank_scores) == 0:
        return None, 0.0, 0.0, [], [], []
        
    X = features_df.values
    y = pagerank_scores
    
    # Split the dataset 80/20
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize and train the internal model using pure mathematics
    model = LinearRegressionModel(ridge_alpha=0.1)
    model.fit(X_train, y_train)
    
    # Perform predictions
    y_pred = model.predict(X_test)
    
    # Evaluate the results
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Extract feature importances
    feature_importances = model.feature_importances_
    
    return model, mse, r2, y_test, y_pred, feature_importances
