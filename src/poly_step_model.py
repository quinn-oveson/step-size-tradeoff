import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression

class PolyStepModel:
    def __init__(self, step_size, degree, data_step_size):
        """Initialize the model with step size, degree, and k
        (the offset for pair building based on the time spacing of the data)"""
        self.step_size = step_size
        self.degree = degree
        self.k = round(step_size / data_step_size)
    
    def build_pairs(self, traj):
        """Build pairs from a trajectory using offset"""
        return traj[:-self.k], traj[self.k:]
    
    def fit(self, train):
        """Build pairs, create features, and run least squares"""
        x, y = self.build_pairs(train)
        self.scalar = StandardScaler()
        x = self.scalar.fit_transform(x)
        self.poly_feature_maker = PolynomialFeatures(self.degree)
        X = self.poly_feature_maker.fit_transform(x)
        self.model = LinearRegression(fit_intercept=False)
        self.model.fit(X, y)
        self.coeffs = self.model.coef_

    def predict(self, states):
        """Predict next states (advanced by step_size time units)"""
        states = self.scalar.transform(states)
        X = self.poly_feature_maker.transform(states)
        return self.model.predict(X)

    def one_step_error(self, traj):
        """Find RMSE on a trajectory"""
        x, y = self.build_pairs(traj)
        y_hat = self.predict(x)
        errors = np.linalg.norm(y - y_hat, axis=1)
        rmse = np.sqrt(np.mean(errors**2))
        return rmse