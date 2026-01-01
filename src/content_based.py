"""
Content-Based Filtering Recommendation Algorithm.
Uses movie features (genres) to recommend similar movies.
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')


class ContentBasedFiltering:
    """Content-based recommendation system using movie features."""
    
    def __init__(self, movie_features: pd.DataFrame, ratings_df: pd.DataFrame = None):
        """
        Initialize content-based filtering model.
        
        Args:
            movie_features: DataFrame with movie features (one-hot encoded genres)
            ratings_df: Optional ratings dataframe for user preferences
        """
        self.movie_features = movie_features
        self.ratings_df = ratings_df
        self.movie_similarity = None
        
        # Extract feature matrix (excluding movieId and title)
        feature_columns = [col for col in movie_features.columns 
                          if col not in ['movieId', 'title']]
        self.feature_matrix = movie_features[feature_columns].values
        
        # Compute movie similarity matrix
        self.compute_movie_similarity()
    
    def compute_movie_similarity(self) -> pd.DataFrame:
        """
        Compute similarity between movies based on features.
        
        Returns:
            Movie similarity matrix
        """
        # Calculate cosine similarity between movies
        similarity_matrix = cosine_similarity(self.feature_matrix)
        
        self.movie_similarity = pd.DataFrame(
            similarity_matrix,
            index=self.movie_features['movieId'],
            columns=self.movie_features['movieId']
        )
        
        return self.movie_similarity
    
    def get_similar_movies(self, movie_id: int, n_similar: int = 10) -> List[Dict]:
        """
        Find movies similar to a given movie.
        
        Args:
            movie_id: Movie ID
            n_similar: Number of similar movies to return
            
        Returns:
            List of similar movies with similarity scores
        """
        if movie_id not in self.movie_similarity.index:
            return []
        
        # Get similarity scores for this movie
        similarities = self.movie_similarity[movie_id].sort_values(ascending=False)
        
        # Exclude the movie itself and get top N
        similar_movies = similarities[similarities.index != movie_id].head(n_similar)
        
        return [
            {'movieId': int(mid), 'score': float(score)}
            for mid, score in similar_movies.items()
        ]
    
    def recommend_based_on_movies(self, movie_ids: List[int], 
                                  ratings: List[float] = None,
                                  n_recommendations: int = 10) -> List[Dict]:
        """
        Recommend movies based on a list of movies (e.g., user's favorite movies).
        
        Args:
            movie_ids: List of movie IDs
            ratings: Optional ratings for each movie (for weighted recommendations)
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommended movies with scores
        """
        if ratings is None:
            ratings = [1.0] * len(movie_ids)
        
        if len(movie_ids) != len(ratings):
            raise ValueError("Number of movie IDs must match number of ratings")
        
        # Calculate weighted similarity scores
        recommendations = {}
        
        for movie_id in self.movie_features['movieId']:
            if movie_id in movie_ids:
                continue  # Skip movies already in the list
            
            # Calculate weighted average similarity
            total_score = 0.0
            total_weight = 0.0
            
            for ref_movie_id, rating in zip(movie_ids, ratings):
                if ref_movie_id in self.movie_similarity.index:
                    similarity = self.movie_similarity.loc[movie_id, ref_movie_id]
                    total_score += similarity * rating
                    total_weight += rating
            
            if total_weight > 0:
                recommendations[movie_id] = total_score / total_weight
        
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
    
    def recommend_for_user(self, user_id: int, n_recommendations: int = 10,
                          min_rating: float = 3.5) -> List[Dict]:
        """
        Recommend movies for a user based on their rated movies.
        
        Args:
            user_id: User ID
            n_recommendations: Number of recommendations to return
            min_rating: Minimum rating to consider a movie as "liked"
            
        Returns:
            List of recommended movies with scores
        """
        if self.ratings_df is None:
            raise ValueError("Ratings dataframe not provided")
        
        # Get user's highly rated movies
        user_ratings = self.ratings_df[
            (self.ratings_df['userId'] == user_id) & 
            (self.ratings_df['rating'] >= min_rating)
        ]
        
        if len(user_ratings) == 0:
            return []
        
        # Get movie IDs and ratings
        movie_ids = user_ratings['movieId'].tolist()
        ratings = user_ratings['rating'].tolist()
        
        # Get recommendations based on these movies
        return self.recommend_based_on_movies(movie_ids, ratings, n_recommendations)
    
    def get_movie_features_vector(self, movie_id: int) -> np.ndarray:
        """
        Get feature vector for a specific movie.
        
        Args:
            movie_id: Movie ID
            
        Returns:
            Feature vector as numpy array
        """
        movie_row = self.movie_features[self.movie_features['movieId'] == movie_id]
        
        if len(movie_row) == 0:
            return None
        
        feature_columns = [col for col in self.movie_features.columns 
                          if col not in ['movieId', 'title']]
        
        return movie_row[feature_columns].values[0]

