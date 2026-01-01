"""
Data loading and preprocessing module for Movie Recommendation System.
Handles loading MovieLens dataset and preparing it for recommendation algorithms.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List


class DataLoader:
    """Load and preprocess MovieLens dataset."""
    
    def __init__(self, data_path: str = "data/ml-latest-small"):
        """
        Initialize DataLoader.
        
        Args:
            data_path: Path to the MovieLens dataset directory
        """
        self.data_path = Path(data_path)
        self.movies_df = None
        self.ratings_df = None
        self.links_df = None
        self.user_movie_matrix = None
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load movies, ratings, and links data.
        
        Returns:
            Tuple of (movies_df, ratings_df, links_df)
        """
        try:
            # Load movies data
            movies_file = self.data_path / "movies.csv"
            if movies_file.exists():
                self.movies_df = pd.read_csv(movies_file)
                print(f"Loaded {len(self.movies_df)} movies")
            else:
                raise FileNotFoundError(f"Movies file not found at {movies_file}")
            
            # Load ratings data
            ratings_file = self.data_path / "ratings.csv"
            if ratings_file.exists():
                self.ratings_df = pd.read_csv(ratings_file)
                print(f"Loaded {len(self.ratings_df)} ratings")
            else:
                raise FileNotFoundError(f"Ratings file not found at {ratings_file}")
            
            # Load links data (optional)
            links_file = self.data_path / "links.csv"
            if links_file.exists():
                self.links_df = pd.read_csv(links_file)
                print(f"Loaded {len(self.links_df)} links")
            else:
                self.links_df = pd.DataFrame()
                print("Links file not found, continuing without it")
            
            return self.movies_df, self.ratings_df, self.links_df
            
        except Exception as e:
            print(f"Error loading data: {e}")
            raise
    
    def preprocess_ratings(self, min_ratings_per_user: int = 5, 
                          min_ratings_per_movie: int = 5) -> pd.DataFrame:
        """
        Preprocess ratings data by filtering sparse users and movies.
        
        Args:
            min_ratings_per_user: Minimum number of ratings a user must have
            min_ratings_per_movie: Minimum number of ratings a movie must have
            
        Returns:
            Filtered ratings dataframe
        """
        if self.ratings_df is None:
            raise ValueError("Ratings data not loaded. Call load_data() first.")
        
        print(f"Original ratings: {len(self.ratings_df)}")
        
        # Filter users with minimum ratings
        user_counts = self.ratings_df['userId'].value_counts()
        valid_users = user_counts[user_counts >= min_ratings_per_user].index
        filtered_ratings = self.ratings_df[self.ratings_df['userId'].isin(valid_users)]
        print(f"After filtering users: {len(filtered_ratings)}")
        
        # Filter movies with minimum ratings
        movie_counts = filtered_ratings['movieId'].value_counts()
        valid_movies = movie_counts[movie_counts >= min_ratings_per_movie].index
        filtered_ratings = filtered_ratings[filtered_ratings['movieId'].isin(valid_movies)]
        print(f"After filtering movies: {len(filtered_ratings)}")
        
        return filtered_ratings
    
    def create_user_movie_matrix(self, ratings_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Create user-movie rating matrix (pivot table).
        
        Args:
            ratings_df: Ratings dataframe (uses self.ratings_df if None)
            
        Returns:
            User-movie matrix with users as rows and movies as columns
        """
        if ratings_df is None:
            if self.ratings_df is None:
                raise ValueError("Ratings data not loaded.")
            ratings_df = self.ratings_df
        
        self.user_movie_matrix = ratings_df.pivot_table(
            index='userId',
            columns='movieId',
            values='rating',
            fill_value=0
        )
        
        print(f"Created user-movie matrix: {self.user_movie_matrix.shape}")
        return self.user_movie_matrix
    
    def get_movie_features(self) -> pd.DataFrame:
        """
        Extract movie features from genres for content-based filtering.
        
        Returns:
            DataFrame with movie features (one-hot encoded genres)
        """
        if self.movies_df is None:
            raise ValueError("Movies data not loaded. Call load_data() first.")
        
        # Split genres and create one-hot encoding
        movies_with_genres = self.movies_df.copy()
        
        # Get all unique genres
        all_genres = set()
        for genres in movies_with_genres['genres'].dropna():
            all_genres.update(genres.split('|'))
        
        # Create one-hot encoded columns for each genre
        for genre in all_genres:
            movies_with_genres[genre] = movies_with_genres['genres'].apply(
                lambda x: 1 if genre in str(x).split('|') else 0
            )
        
        # Drop the original genres column
        feature_columns = [col for col in movies_with_genres.columns 
                          if col not in ['movieId', 'title', 'genres']]
        
        return movies_with_genres[['movieId', 'title'] + feature_columns]
    
    def get_user_ratings(self, user_id: int) -> pd.DataFrame:
        """
        Get all ratings for a specific user.
        
        Args:
            user_id: User ID
            
        Returns:
            DataFrame with user's ratings
        """
        if self.ratings_df is None:
            raise ValueError("Ratings data not loaded.")
        
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id].copy()
        
        # Merge with movie information
        if self.movies_df is not None:
            user_ratings = user_ratings.merge(
                self.movies_df[['movieId', 'title', 'genres']],
                on='movieId',
                how='left'
            )
        
        return user_ratings
    
    def get_movie_info(self, movie_id: int) -> Dict:
        """
        Get information about a specific movie.
        
        Args:
            movie_id: Movie ID
            
        Returns:
            Dictionary with movie information
        """
        if self.movies_df is None:
            raise ValueError("Movies data not loaded.")
        
        movie_info = self.movies_df[self.movies_df['movieId'] == movie_id]
        
        if len(movie_info) == 0:
            return None
        
        return {
            'movieId': int(movie_info.iloc[0]['movieId']),
            'title': movie_info.iloc[0]['title'],
            'genres': movie_info.iloc[0]['genres']
        }
    
    def get_popular_movies(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get most popular movies by average rating and number of ratings.
        
        Args:
            top_n: Number of top movies to return
            
        Returns:
            DataFrame with popular movies
        """
        if self.ratings_df is None or self.movies_df is None:
            raise ValueError("Data not loaded.")
        
        # Calculate average rating and count for each movie
        movie_stats = self.ratings_df.groupby('movieId').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        
        movie_stats.columns = ['movieId', 'avg_rating', 'num_ratings']
        
        # Filter movies with minimum ratings
        movie_stats = movie_stats[movie_stats['num_ratings'] >= 10]
        
        # Sort by average rating and number of ratings
        movie_stats = movie_stats.sort_values(
            ['avg_rating', 'num_ratings'],
            ascending=[False, False]
        ).head(top_n)
        
        # Merge with movie information
        popular_movies = movie_stats.merge(
            self.movies_df[['movieId', 'title', 'genres']],
            on='movieId',
            how='left'
        )
        
        return popular_movies


if __name__ == "__main__":
    # Example usage
    loader = DataLoader("data/ml-latest-small")
    movies, ratings, links = loader.load_data()
    
    # Preprocess
    filtered_ratings = loader.preprocess_ratings()
    
    # Create matrix
    matrix = loader.create_user_movie_matrix(filtered_ratings)
    
    print("\nData loaded successfully!")
    print(f"Movies: {len(movies)}")
    print(f"Ratings: {len(filtered_ratings)}")
    print(f"Users: {matrix.shape[0]}")
    print(f"Movies in matrix: {matrix.shape[1]}")

