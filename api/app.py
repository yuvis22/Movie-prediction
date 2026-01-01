"""
FastAPI application for Movie Recommendation System.
Provides REST API endpoints for all recommendation methods.
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import sys
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_loader import DataLoader
from src.collaborative_filtering import CollaborativeFiltering
from src.content_based import ContentBasedFiltering
from src.hybrid import HybridRecommender

app = FastAPI(
    title="Movie Recommendation System API",
    description="RESTful API for movie recommendations using multiple algorithms",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models
data_loader = None
cf_model = None
cb_model = None
hybrid_model = None


# Pydantic models for request/response
class RecommendationRequest(BaseModel):
    user_id: int
    n_recommendations: Optional[int] = 10


class RecommendationResponse(BaseModel):
    movieId: int
    title: str
    genres: str
    score: float


class MovieInfo(BaseModel):
    movieId: int
    title: str
    genres: str


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    global data_loader, cf_model, cb_model, hybrid_model
    
    try:
        # Load data
        data_loader = DataLoader("data/ml-latest-small")
        movies_df, ratings_df, links_df = data_loader.load_data()
        
        # Preprocess ratings
        filtered_ratings = data_loader.preprocess_ratings()
        
        # Create user-movie matrix
        user_movie_matrix = data_loader.create_user_movie_matrix(filtered_ratings)
        
        # Initialize models
        cf_model = CollaborativeFiltering(user_movie_matrix)
        cf_model.compute_user_similarity()
        cf_model.compute_item_similarity()
        
        movie_features = data_loader.get_movie_features()
        cb_model = ContentBasedFiltering(movie_features, filtered_ratings)
        
        hybrid_model = HybridRecommender(cf_model, cb_model)
        
        print("✅ Models loaded successfully!")
        
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        print("Make sure the MovieLens dataset is in data/ml-latest-small/")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Movie Recommendation System API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "recommendations": [
                "/recommend/user-based",
                "/recommend/item-based",
                "/recommend/content-based",
                "/recommend/hybrid"
            ],
            "movies": "/movies/{movie_id}",
            "users": "/users/{user_id}/ratings",
            "popular": "/popular"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": all([cf_model, cb_model, hybrid_model])
    }


@app.post("/recommend/user-based", response_model=List[RecommendationResponse])
async def user_based_recommendations(request: RecommendationRequest):
    """Get user-based collaborative filtering recommendations."""
    if cf_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        recommendations = cf_model.user_based_recommendations(
            request.user_id,
            request.n_recommendations
        )
        
        # Add movie information
        result = []
        for rec in recommendations:
            movie_info = data_loader.get_movie_info(rec['movieId'])
            if movie_info:
                result.append(RecommendationResponse(
                    movieId=rec['movieId'],
                    title=movie_info['title'],
                    genres=movie_info['genres'],
                    score=rec['score']
                ))
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend/item-based", response_model=List[RecommendationResponse])
async def item_based_recommendations(request: RecommendationRequest):
    """Get item-based collaborative filtering recommendations."""
    if cf_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        recommendations = cf_model.item_based_recommendations(
            request.user_id,
            request.n_recommendations
        )
        
        # Add movie information
        result = []
        for rec in recommendations:
            movie_info = data_loader.get_movie_info(rec['movieId'])
            if movie_info:
                result.append(RecommendationResponse(
                    movieId=rec['movieId'],
                    title=movie_info['title'],
                    genres=movie_info['genres'],
                    score=rec['score']
                ))
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend/content-based", response_model=List[RecommendationResponse])
async def content_based_recommendations(request: RecommendationRequest):
    """Get content-based filtering recommendations."""
    if cb_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        recommendations = cb_model.recommend_for_user(
            request.user_id,
            request.n_recommendations
        )
        
        # Add movie information
        result = []
        for rec in recommendations:
            movie_info = data_loader.get_movie_info(rec['movieId'])
            if movie_info:
                result.append(RecommendationResponse(
                    movieId=rec['movieId'],
                    title=movie_info['title'],
                    genres=movie_info['genres'],
                    score=rec['score']
                ))
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend/hybrid", response_model=List[RecommendationResponse])
async def hybrid_recommendations(
    request: RecommendationRequest,
    cf_weight: float = Query(0.6, ge=0, le=1),
    cb_weight: float = Query(0.4, ge=0, le=1),
    method: str = Query("user", regex="^(user|item)$")
):
    """Get hybrid recommendations combining CF and CB methods."""
    if hybrid_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        recommendations = hybrid_model.recommend(
            request.user_id,
            request.n_recommendations,
            cf_weight,
            cb_weight,
            method
        )
        
        # Add movie information
        result = []
        for rec in recommendations:
            movie_info = data_loader.get_movie_info(rec['movieId'])
            if movie_info:
                result.append(RecommendationResponse(
                    movieId=rec['movieId'],
                    title=movie_info['title'],
                    genres=movie_info['genres'],
                    score=rec['score']
                ))
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/movies/{movie_id}", response_model=MovieInfo)
async def get_movie_info(movie_id: int):
    """Get information about a specific movie."""
    if data_loader is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    movie_info = data_loader.get_movie_info(movie_id)
    if movie_info is None:
        raise HTTPException(status_code=404, detail="Movie not found")
    
    return MovieInfo(**movie_info)


@app.get("/users/{user_id}/ratings")
async def get_user_ratings(user_id: int):
    """Get all ratings for a specific user."""
    if data_loader is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    try:
        user_ratings = data_loader.get_user_ratings(user_id)
        return user_ratings.to_dict('records')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/popular")
async def get_popular_movies(top_n: int = Query(20, ge=1, le=100)):
    """Get most popular movies."""
    if data_loader is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    try:
        popular_movies = data_loader.get_popular_movies(top_n)
        return popular_movies.to_dict('records')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

