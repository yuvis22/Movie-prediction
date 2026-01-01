"""
Evaluation metrics for recommendation systems.
Implements RMSE, MAE, Precision@K, Recall@K, and other metrics.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from sklearn.model_selection import train_test_split


class RecommendationEvaluator:
    """Evaluate recommendation system performance."""
    
    def __init__(self, ratings_df: pd.DataFrame):
        """
        Initialize evaluator.
        
        Args:
            ratings_df: Ratings dataframe
        """
        self.ratings_df = ratings_df
    
    def train_test_split(self, test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """
        Split ratings into train and test sets.
        
        Args:
            test_size: Proportion of data for testing
            random_state: Random seed
            
        Returns:
            Tuple of (train_df, test_df)
        """
        train_df, test_df = train_test_split(
            self.ratings_df,
            test_size=test_size,
            random_state=random_state
        )
        return train_df, test_df
    
    def calculate_rmse(self, predictions: pd.DataFrame, 
                      actual: pd.DataFrame) -> float:
        """
        Calculate Root Mean Squared Error.
        
        Args:
            predictions: DataFrame with columns [userId, movieId, predicted_rating]
            actual: DataFrame with columns [userId, movieId, rating]
            
        Returns:
            RMSE value
        """
        merged = predictions.merge(
            actual,
            on=['userId', 'movieId'],
            suffixes=('_pred', '_actual')
        )
        
        if len(merged) == 0:
            return float('inf')
        
        squared_errors = (merged['predicted_rating'] - merged['rating']) ** 2
        rmse = np.sqrt(squared_errors.mean())
        
        return float(rmse)
    
    def calculate_mae(self, predictions: pd.DataFrame,
                    actual: pd.DataFrame) -> float:
        """
        Calculate Mean Absolute Error.
        
        Args:
            predictions: DataFrame with columns [userId, movieId, predicted_rating]
            actual: DataFrame with columns [userId, movieId, rating]
            
        Returns:
            MAE value
        """
        merged = predictions.merge(
            actual,
            on=['userId', 'movieId'],
            suffixes=('_pred', '_actual')
        )
        
        if len(merged) == 0:
            return float('inf')
        
        absolute_errors = np.abs(merged['predicted_rating'] - merged['rating'])
        mae = absolute_errors.mean()
        
        return float(mae)
    
    def precision_at_k(self, recommendations: Dict[int, List[int]],
                       test_ratings: pd.DataFrame, k: int = 10,
                       min_rating: float = 3.5) -> float:
        """
        Calculate Precision@K.
        
        Args:
            recommendations: Dictionary mapping user_id to list of recommended movie_ids
            test_ratings: Test ratings dataframe
            k: Number of top recommendations to consider
            min_rating: Minimum rating to consider as "relevant"
            
        Returns:
            Average Precision@K across all users
        """
        precisions = []
        
        for user_id, recs in recommendations.items():
            if len(recs) == 0:
                continue
            
            # Get top K recommendations
            top_k_recs = recs[:k]
            
            # Get user's relevant movies from test set
            user_test = test_ratings[
                (test_ratings['userId'] == user_id) &
                (test_ratings['rating'] >= min_rating)
            ]
            relevant_movies = set(user_test['movieId'].tolist())
            
            if len(relevant_movies) == 0:
                continue
            
            # Calculate precision
            recommended_and_relevant = len(set(top_k_recs) & relevant_movies)
            precision = recommended_and_relevant / min(k, len(top_k_recs))
            precisions.append(precision)
        
        return np.mean(precisions) if precisions else 0.0
    
    def recall_at_k(self, recommendations: Dict[int, List[int]],
                   test_ratings: pd.DataFrame, k: int = 10,
                   min_rating: float = 3.5) -> float:
        """
        Calculate Recall@K.
        
        Args:
            recommendations: Dictionary mapping user_id to list of recommended movie_ids
            test_ratings: Test ratings dataframe
            k: Number of top recommendations to consider
            min_rating: Minimum rating to consider as "relevant"
            
        Returns:
            Average Recall@K across all users
        """
        recalls = []
        
        for user_id, recs in recommendations.items():
            if len(recs) == 0:
                continue
            
            # Get top K recommendations
            top_k_recs = recs[:k]
            
            # Get user's relevant movies from test set
            user_test = test_ratings[
                (test_ratings['userId'] == user_id) &
                (test_ratings['rating'] >= min_rating)
            ]
            relevant_movies = set(user_test['movieId'].tolist())
            
            if len(relevant_movies) == 0:
                continue
            
            # Calculate recall
            recommended_and_relevant = len(set(top_k_recs) & relevant_movies)
            recall = recommended_and_relevant / len(relevant_movies)
            recalls.append(recall)
        
        return np.mean(recalls) if recalls else 0.0
    
    def f1_at_k(self, recommendations: Dict[int, List[int]],
               test_ratings: pd.DataFrame, k: int = 10,
               min_rating: float = 3.5) -> float:
        """
        Calculate F1@K (harmonic mean of Precision@K and Recall@K).
        
        Args:
            recommendations: Dictionary mapping user_id to list of recommended movie_ids
            test_ratings: Test ratings dataframe
            k: Number of top recommendations to consider
            min_rating: Minimum rating to consider as "relevant"
            
        Returns:
            Average F1@K across all users
        """
        precision = self.precision_at_k(recommendations, test_ratings, k, min_rating)
        recall = self.recall_at_k(recommendations, test_ratings, k, min_rating)
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1
    
    def coverage(self, recommendations: Dict[int, List[int]],
                all_movies: set) -> float:
        """
        Calculate catalog coverage (percentage of movies recommended).
        
        Args:
            recommendations: Dictionary mapping user_id to list of recommended movie_ids
            all_movies: Set of all available movie IDs
            
        Returns:
            Coverage percentage
        """
        all_recommended = set()
        for recs in recommendations.values():
            all_recommended.update(recs)
        
        if len(all_movies) == 0:
            return 0.0
        
        coverage_pct = len(all_recommended) / len(all_movies) * 100
        return coverage_pct
    
    def diversity(self, recommendations: Dict[int, List[int]],
                 movie_features: pd.DataFrame = None) -> float:
        """
        Calculate recommendation diversity (average pairwise dissimilarity).
        
        Args:
            recommendations: Dictionary mapping user_id to list of recommended movie_ids
            movie_features: Optional movie features for calculating diversity
            
        Returns:
            Average diversity score
        """
        # Simple diversity: count unique movies recommended
        all_recommended = []
        for recs in recommendations.values():
            all_recommended.extend(recs)
        
        if len(all_recommended) == 0:
            return 0.0
        
        unique_count = len(set(all_recommended))
        total_count = len(all_recommended)
        
        diversity_score = unique_count / total_count if total_count > 0 else 0.0
        return diversity_score

