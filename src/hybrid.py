"""
Hybrid Recommendation System.
Combines collaborative filtering and content-based filtering for better recommendations.
"""

from typing import List, Dict
from .collaborative_filtering import CollaborativeFiltering
from .content_based import ContentBasedFiltering


class HybridRecommender:
    """Hybrid recommendation system combining multiple approaches."""
    
    def __init__(self, collaborative_filter: CollaborativeFiltering,
                 content_based_filter: ContentBasedFiltering):
        """
        Initialize hybrid recommender.
        
        Args:
            collaborative_filter: Collaborative filtering model
            content_based_filter: Content-based filtering model
        """
        self.cf = collaborative_filter
        self.cb = content_based_filter
    
    def recommend(self, user_id: int, n_recommendations: int = 10,
                 cf_weight: float = 0.6, cb_weight: float = 0.4,
                 method: str = 'user') -> List[Dict]:
        """
        Generate hybrid recommendations combining CF and CB approaches.
        
        Args:
            user_id: Target user ID
            n_recommendations: Number of recommendations to return
            cf_weight: Weight for collaborative filtering (0-1)
            cb_weight: Weight for content-based filtering (0-1)
            method: 'user' or 'item' for collaborative filtering method
            
        Returns:
            List of recommended movies with combined scores
        """
        # Normalize weights
        total_weight = cf_weight + cb_weight
        cf_weight = cf_weight / total_weight
        cb_weight = cb_weight / total_weight
        
        # Get recommendations from both methods
        if method == 'user':
            cf_recommendations = self.cf.user_based_recommendations(
                user_id, n_recommendations * 2
            )
        else:
            cf_recommendations = self.cf.item_based_recommendations(
                user_id, n_recommendations * 2
            )
        
        cb_recommendations = self.cb.recommend_for_user(
            user_id, n_recommendations * 2
        )
        
        # Convert to dictionaries for easier merging
        cf_scores = {rec['movieId']: rec['score'] for rec in cf_recommendations}
        cb_scores = {rec['movieId']: rec['score'] for rec in cb_recommendations}
        
        # Normalize scores to [0, 1] range
        if cf_scores:
            max_cf = max(cf_scores.values())
            if max_cf > 0:
                cf_scores = {mid: score / max_cf for mid, score in cf_scores.items()}
        
        if cb_scores:
            max_cb = max(cb_scores.values())
            if max_cb > 0:
                cb_scores = {mid: score / max_cb for mid, score in cb_scores.items()}
        
        # Combine scores
        combined_scores = {}
        all_movies = set(cf_scores.keys()) | set(cb_scores.keys())
        
        for movie_id in all_movies:
            cf_score = cf_scores.get(movie_id, 0) * cf_weight
            cb_score = cb_scores.get(movie_id, 0) * cb_weight
            combined_scores[movie_id] = cf_score + cb_score
        
        # Sort and return top recommendations
        sorted_recommendations = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n_recommendations]
        
        return [
            {'movieId': int(movie_id), 'score': float(score)}
            for movie_id, score in sorted_recommendations
        ]
    
    def recommend_weighted(self, user_id: int, n_recommendations: int = 10,
                          cf_weight: float = 0.5, cb_weight: float = 0.5,
                          method: str = 'user') -> List[Dict]:
        """
        Generate weighted hybrid recommendations.
        Same as recommend() but with explicit weight normalization.
        
        Args:
            user_id: Target user ID
            n_recommendations: Number of recommendations to return
            cf_weight: Weight for collaborative filtering
            cb_weight: Weight for content-based filtering
            method: 'user' or 'item' for collaborative filtering
            
        Returns:
            List of recommended movies with combined scores
        """
        return self.recommend(user_id, n_recommendations, cf_weight, cb_weight, method)

