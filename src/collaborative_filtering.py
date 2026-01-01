"""
Collaborative Filtering Recommendation Algorithms.
Implements both user-based and item-based collaborative filtering.
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class CollaborativeFiltering:
    """Collaborative filtering recommendation system."""
    
    def __init__(self, user_movie_matrix: pd.DataFrame):
        """
        Initialize collaborative filtering model.
        
        Args:
            user_movie_matrix: User-movie rating matrix (users x movies)
        """
        self.user_movie_matrix = user_movie_matrix
        self.user_similarity = None
        self.item_similarity = None
        
    def compute_user_similarity(self, method: str = 'cosine') -> pd.DataFrame:
        """
        Compute similarity between users.
        
        Args:
            method: Similarity method ('cosine' or 'pearson')
            
        Returns:
            User similarity matrix
        """
        if method == 'cosine':
            # Use cosine similarity
            self.user_similarity = pd.DataFrame(
                cosine_similarity(self.user_movie_matrix),
                index=self.user_movie_matrix.index,
                columns=self.user_movie_matrix.index
            )
        elif method == 'pearson':
            # Pearson correlation
            self.user_similarity = self.user_movie_matrix.T.corr()
        else:
            raise ValueError(f"Unknown similarity method: {method}")
        
        return self.user_similarity
    
    def compute_item_similarity(self, method: str = 'cosine') -> pd.DataFrame:
        """
        Compute similarity between movies (items).
        
        Args:
            method: Similarity method ('cosine' or 'pearson')
            
        Returns:
            Item similarity matrix
        """
        if method == 'cosine':
            # Transpose matrix for item-based similarity
            item_matrix = self.user_movie_matrix.T
            self.item_similarity = pd.DataFrame(
                cosine_similarity(item_matrix),
                index=item_matrix.index,
                columns=item_matrix.index
            )
        elif method == 'pearson':
            self.item_similarity = self.user_movie_matrix.corr()
        else:
            raise ValueError(f"Unknown similarity method: {method}")
        
        return self.item_similarity
    
    def user_based_recommendations(self, user_id: int, n_recommendations: int = 10,
                                  n_similar_users: int = 50) -> List[Dict]:
        """
        Generate recommendations using user-based collaborative filtering.
        
        Args:
            user_id: Target user ID
            n_recommendations: Number of recommendations to return
            n_similar_users: Number of similar users to consider
            
        Returns:
            List of recommended movies with scores
        """
        if user_id not in self.user_movie_matrix.index:
            return []
        
        if self.user_similarity is None:
            self.compute_user_similarity()
        
        # Get user's rated movies
        user_ratings = self.user_movie_matrix.loc[user_id]
        rated_movies = user_ratings[user_ratings > 0].index
        
        # Find similar users
        user_sim = self.user_similarity[user_id].sort_values(ascending=False)
        similar_users = user_sim[user_sim.index != user_id].head(n_similar_users)
        
        # Calculate weighted scores for unrated movies
        recommendations = {}
        
        for movie_id in self.user_movie_matrix.columns:
            if movie_id in rated_movies:
                continue  # Skip already rated movies
            
            # Get ratings from similar users for this movie
            movie_ratings = self.user_movie_matrix.loc[similar_users.index, movie_id]
            
            # Calculate weighted average (weighted by user similarity)
            valid_ratings = movie_ratings[movie_ratings > 0]
            if len(valid_ratings) > 0:
                similar_user_ids = valid_ratings.index
                similarities = similar_users[similar_user_ids]
                
                # Weighted score
                weighted_sum = (valid_ratings * similarities).sum()
                similarity_sum = similarities.sum()
                
                if similarity_sum > 0:
                    score = weighted_sum / similarity_sum
                    recommendations[movie_id] = score
        
        # Sort and return top recommendations
        sorted_recommendations = sorted(
            recommendations.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n_recommendations]
        
        return [
            {'movieId': int(movie_id), 'score': float(score)}
            for movie_id, score in sorted_recommendations
        ]
    
    def item_based_recommendations(self, user_id: int, n_recommendations: int = 10,
                                   n_similar_items: int = 20) -> List[Dict]:
        """
        Generate recommendations using item-based collaborative filtering.
        
        Args:
            user_id: Target user ID
            n_recommendations: Number of recommendations to return
            n_similar_items: Number of similar items to consider for each rated movie
            
        Returns:
            List of recommended movies with scores
        """
        if user_id not in self.user_movie_matrix.index:
            return []
        
        if self.item_similarity is None:
            self.compute_item_similarity()
        
        # Get user's rated movies
        user_ratings = self.user_movie_matrix.loc[user_id]
        rated_movies = user_ratings[user_ratings > 0]
        
        if len(rated_movies) == 0:
            return []
        
        # Calculate scores for unrated movies
        recommendations = {}
        
        for movie_id in self.user_movie_matrix.columns:
            if movie_id in rated_movies.index:
                continue  # Skip already rated movies
            
            # Find similar movies that user has rated
            movie_similarities = self.item_similarity[movie_id].sort_values(ascending=False)
            similar_rated_movies = movie_similarities[
                movie_similarities.index.isin(rated_movies.index)
            ].head(n_similar_items)
            
            if len(similar_rated_movies) > 0:
                # Calculate weighted score
                weighted_sum = (similar_rated_movies * rated_movies[similar_rated_movies.index]).sum()
                similarity_sum = similar_rated_movies.sum()
                
                if similarity_sum > 0:
                    score = weighted_sum / similarity_sum
                    recommendations[movie_id] = score
        
        # Sort and return top recommendations
        sorted_recommendations = sorted(
            recommendations.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n_recommendations]
        
        return [
            {'movieId': int(movie_id), 'score': float(score)}
            for movie_id, score in sorted_recommendations
        ]
    
    def predict_rating(self, user_id: int, movie_id: int, method: str = 'user') -> float:
        """
        Predict rating for a user-movie pair.
        
        Args:
            user_id: User ID
            movie_id: Movie ID
            method: 'user' for user-based, 'item' for item-based
            
        Returns:
            Predicted rating
        """
        if user_id not in self.user_movie_matrix.index:
            return 0.0
        
        if movie_id not in self.user_movie_matrix.columns:
            return 0.0
        
        # Check if user already rated this movie
        existing_rating = self.user_movie_matrix.loc[user_id, movie_id]
        if existing_rating > 0:
            return float(existing_rating)
        
        if method == 'user':
            if self.user_similarity is None:
                self.compute_user_similarity()
            
            # Get similar users who rated this movie
            user_sim = self.user_similarity[user_id].sort_values(ascending=False)
            similar_users = user_sim[user_sim.index != user_id]
            
            movie_ratings = self.user_movie_matrix.loc[similar_users.index, movie_id]
            valid_ratings = movie_ratings[movie_ratings > 0]
            
            if len(valid_ratings) > 0:
                similar_user_ids = valid_ratings.index
                similarities = similar_users[similar_user_ids]
                weighted_sum = (valid_ratings * similarities).sum()
                similarity_sum = similarities.sum()
                
                if similarity_sum > 0:
                    return float(weighted_sum / similarity_sum)
        
        elif method == 'item':
            if self.item_similarity is None:
                self.compute_item_similarity()
            
            # Get user's rated movies
            user_ratings = self.user_movie_matrix.loc[user_id]
            rated_movies = user_ratings[user_ratings > 0]
            
            if len(rated_movies) > 0:
                # Find similar movies
                movie_similarities = self.item_similarity[movie_id]
                similar_rated = movie_similarities[movie_similarities.index.isin(rated_movies.index)]
                
                if len(similar_rated) > 0:
                    weighted_sum = (similar_rated * rated_movies[similar_rated.index]).sum()
                    similarity_sum = similar_rated.sum()
                    
                    if similarity_sum > 0:
                        return float(weighted_sum / similarity_sum)
        
        return 0.0

