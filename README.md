# Movie Recommendation System 🎬

A full-stack movie recommendation system with FastAPI backend and Next.js frontend, featuring multiple recommendation algorithms: collaborative filtering, content-based filtering, and hybrid approaches.

## Features

- **User-Based Collaborative Filtering**: Find similar users and recommend movies they liked
- **Item-Based Collaborative Filtering**: Find similar movies based on user ratings
- **Content-Based Filtering**: Recommend movies based on genres and features
- **Hybrid Approach**: Combine multiple methods for better recommendations
- **RESTful API**: FastAPI backend with automatic documentation
- **Modern Frontend**: Next.js with TypeScript and Tailwind CSS
- **Real-time Recommendations**: Interactive web interface

## Prerequisites

- **Python 3.8+** (Python 3.13 recommended)
- **Node.js 18+** and npm
- **MovieLens Dataset** (will be downloaded in setup)

## Quick Start

### 1. Clone/Download the Project

```bash
cd /Users/yuvis/Desktop/movie-recommendation-system
```

### 2. Backend Setup

#### Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# venv\Scripts\activate   # On Windows
```

#### Install Python Dependencies

```bash
pip install -r requirements.txt
```

#### Download MovieLens Dataset

**Option A: Using the download script**
```bash
# Make sure venv is activated
source venv/bin/activate
python3 download_dataset.py
```

**Option B: Using curl (macOS/Linux)**
```bash
cd data
curl -L -o ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip
cd ..
```

**Option C: Manual Download**
1. Visit: https://grouplens.org/datasets/movielens/
2. Download "ml-latest-small.zip"
3. Extract to `data/ml-latest-small/` directory

The dataset should contain:
- `movies.csv` - Movie information (title, genres)
- `ratings.csv` - User ratings (userId, movieId, rating, timestamp)
- `links.csv` - Links to external databases (optional)

### 3. Frontend Setup

#### Install Node Dependencies

```bash
cd frontend
npm install
```

#### Create Environment File

Create `.env.local` in the `frontend` directory:

```bash
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > frontend/.env.local
```

Or manually create `frontend/.env.local` with:
```
NEXT_PUBLIC_API_URL=http://localhost:8000
```

### 4. Run the Application

You need **two terminals** running simultaneously:

#### Terminal 1 - Backend (FastAPI)

```bash
# Activate virtual environment
source venv/bin/activate

# Start the API server
python3 run.py
```

The backend will start at: **http://localhost:8000**

#### Terminal 2 - Frontend (Next.js)

```bash
cd frontend
npm run dev
```

The frontend will start at: **http://localhost:3000**

### 5. Access the Application

- **Frontend UI**: http://localhost:3000
- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## Usage

1. Open http://localhost:3000 in your browser
2. Enter a **User ID** (1-610 for ml-latest-small dataset)
3. Choose the **number of recommendations** (1-50)
4. Click on any algorithm button:
   - **User-Based CF**: Finds users similar to you
   - **Item-Based CF**: Finds movies similar to ones you rated
   - **Content-Based**: Based on movie genres/features
   - **Hybrid**: Combines multiple methods

## API Endpoints

### Recommendation Endpoints

- `POST /recommend/user-based` - User-based collaborative filtering
- `POST /recommend/item-based` - Item-based collaborative filtering
- `POST /recommend/content-based` - Content-based recommendations
- `POST /recommend/hybrid` - Hybrid recommendations (with weights)

**Request Body:**
```json
{
  "user_id": 1,
  "n_recommendations": 10
}
```

**Hybrid Endpoint Query Parameters:**
- `cf_weight` (0-1): Weight for collaborative filtering (default: 0.6)
- `cb_weight` (0-1): Weight for content-based filtering (default: 0.4)
- `method` ("user" or "item"): CF method to use (default: "user")

### Other Endpoints

- `GET /health` - Health check and model status
- `GET /movies/{movie_id}` - Get movie details
- `GET /users/{user_id}/ratings` - Get user's rating history
- `GET /popular?top_n=20` - Get most popular movies

## Project Structure

```
movie-recommendation-system/
├── api/
│   └── app.py              # FastAPI application
├── src/
│   ├── data_loader.py      # Data loading and preprocessing
│   ├── collaborative_filtering.py  # User-based and item-based CF
│   ├── content_based.py    # Content-based recommendations
│   ├── hybrid.py           # Hybrid recommendation approach
│   └── evaluation.py       # Model evaluation metrics
├── frontend/
│   ├── app/                # Next.js app directory
│   ├── components/         # React components
│   ├── lib/               # API client
│   └── types/             # TypeScript types
├── data/
│   └── ml-latest-small/   # MovieLens dataset (download separately)
├── venv/                  # Python virtual environment
├── requirements.txt        # Python dependencies
├── run.py                 # Backend startup script
├── download_dataset.py    # Dataset download script
└── README.md              # This file
```

## Technologies

### Backend
- **Python 3.13**
- **FastAPI** - REST API framework
- **Pandas & NumPy** - Data manipulation
- **Scikit-learn** - Similarity calculations
- **Uvicorn** - ASGI server

### Frontend
- **Next.js 16** - React framework
- **TypeScript** - Type safety
- **Tailwind CSS** - Styling
- **React 19** - UI library

## Troubleshooting

### Backend Issues

**"Model not loaded" error**
- Make sure dataset is in `data/ml-latest-small/`
- Check that `movies.csv` and `ratings.csv` exist
- Verify the dataset was extracted correctly

**Port 8000 already in use**
```bash
# Change port in run.py or api/app.py
uvicorn.run("api.app:app", host="0.0.0.0", port=8001)
```

**Import errors**
```bash
# Make sure venv is activated and dependencies are installed
source venv/bin/activate
pip install -r requirements.txt
```

**Python command not found (macOS)**
- Use `python3` instead of `python`
- Make sure Python 3 is installed: `python3 --version`

### Frontend Issues

**Connection errors**
- Make sure backend is running on `http://localhost:8000`
- Check `.env.local` has correct API URL
- Verify CORS is enabled (already configured in backend)

**Port 3000 already in use**
```bash
npm run dev -- -p 3001
```

**Build errors**
```bash
cd frontend
rm -rf .next node_modules
npm install
```

**Module not found errors**
```bash
cd frontend
npm install
```

## How It Works

### Recommendation Algorithms

1. **User-Based Collaborative Filtering**
   - Finds users with similar rating patterns
   - Recommends movies those similar users liked
   - Uses cosine similarity to compute user similarity

2. **Item-Based Collaborative Filtering**
   - Finds movies similar to ones you rated highly
   - Uses movie-to-movie similarity matrix
   - More stable than user-based approach

3. **Content-Based Filtering**
   - Uses movie features (genres) to find similar movies
   - One-hot encodes genres for similarity calculation
   - Good for new users with few ratings

4. **Hybrid Approach**
   - Combines collaborative and content-based methods
   - Weighted averaging of scores from both methods
   - Default: 60% CF, 40% CB (adjustable)

### System Architecture

- **Memory-Based**: No trained models, computes similarities on-the-fly
- **Similarity-Based**: Uses cosine similarity and Pearson correlation
- **Real-Time**: Recommendations computed instantly from similarity matrices

## Development

### Backend Development

```bash
# Activate venv
source venv/bin/activate

# Run with auto-reload
python3 run.py

# Or directly
python3 api/app.py
```

### Frontend Development

```bash
cd frontend
npm run dev      # Development server
npm run build    # Production build
npm start        # Production server
npm run lint     # Run ESLint
```

## License

This project is for educational purposes.

## Notes

- The system uses **memory-based collaborative filtering** (not trained ML models)
- Similarity matrices are computed at startup
- No training phase required - works immediately after loading data
- Dataset: MovieLens ml-latest-small (~610 users, ~9,742 movies)
