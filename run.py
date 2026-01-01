#!/usr/bin/env python3
"""
Quick start script for the Movie Recommendation System.
Run this to start the API server.
"""

import uvicorn
from pathlib import Path
import sys

# Add api directory to path
sys.path.append(str(Path(__file__).parent))

if __name__ == "__main__":
    print("🎬 Starting Movie Recommendation System API...")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("🌐 Web Interface: http://localhost:8000/web")
    print("💡 Make sure you've downloaded the MovieLens dataset to data/ml-latest-small/")
    print("\n" + "="*50 + "\n")
    
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)

