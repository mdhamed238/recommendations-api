"""
Cinephile Recommendations API - FastAPI Service
Deployed on Render with TF-IDF + Cosine Similarity recommendations
"""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import jwt
import httpx
import json
import time
import certifi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import asyncio

ROOT_DIR = Path(__file__).parent.parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url, tlsCAFile=certifi.where())
db = client[os.environ['DB_NAME']]

# JWT Configuration
JWT_SECRET = os.environ.get('JWT_SECRET', 'your-secret-key-change-in-production')
JWT_ALGORITHM = 'HS256'

# TMDB Configuration
TMDB_API_KEY = os.environ.get('TMDB_API_KEY', '')
TMDB_BASE_URL = 'https://api.themoviedb.org/3'
TMDB_IMAGE_BASE = 'https://image.tmdb.org/t/p/'

# Cache for TMDB requests
tmdb_cache = {}
CACHE_TTL_DEFAULT = 60 * 60  # 1 hour

security = HTTPBearer()

# Create the FastAPI app
app = FastAPI(title="Cinephile Recommendations API")

# Models
class RecommendationResponse(BaseModel):
    movie_id: int
    title: str
    poster_path: Optional[str] = None
    overview: Optional[str] = None
    vote_average: float
    release_date: Optional[str] = None
    genres: List[int] = []
    media_type: str = "movie"
    reason: str  # Explanation for recommendation
    similarity_score: float


# Helper Functions
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict[str, Any]:
    """Extract and verify JWT token from Authorization header."""
    try:
        token = credentials.credentials
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user = await db.users.find_one({'id': payload['user_id']}, {'_id': 0, 'password_hash': 0})
        if not user:
            raise HTTPException(status_code=401, detail='User not found')
        return user
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail='Token expired')
    except Exception:
        raise HTTPException(status_code=401, detail='Invalid token')


# TMDB API Helper
async def tmdb_request(endpoint: str, params: Optional[Dict] = None, ttl: int = CACHE_TTL_DEFAULT):
    """Make requests to TMDB API with caching."""
    params = params or {}
    cache_key = f"{endpoint}_{json.dumps(params, sort_keys=True)}"

    # Check cache
    cached = tmdb_cache.get(cache_key)
    if cached and time.time() - cached['ts'] < ttl:
        return cached['data']

    url = f"{TMDB_BASE_URL}{endpoint}"
    params['api_key'] = TMDB_API_KEY
    params = {k: v for k, v in params.items() if v is not None}

    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, params=params, timeout=10)
            if response.status_code == 429:
                retry_after = int(response.headers.get('Retry-After', 2))
                await asyncio.sleep(retry_after)
                response = await client.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            # Cache the result
            tmdb_cache[cache_key] = {'data': data, 'ts': time.time()}
            return data
        except Exception as e:
            logging.error(f"TMDB API error: {e}")
            return None


def get_image_url(path: Optional[str], size: str = 'w500') -> Optional[str]:
    """Format TMDB image URL."""
    return f"{TMDB_IMAGE_BASE}{size}{path}" if path else None


# Recommendations Endpoint
@app.get("/api/recommendations")
async def get_recommendations(current_user: Dict = Depends(get_current_user)):
    """
    Get personalized recommendations for the current user.

    Uses TF-IDF + Cosine Similarity algorithm:
    1. Fetches user's ratings from MongoDB
    2. Discovers content based on top genres
    3. Builds user profile from liked content
    4. Vectorizes and calculates similarity with scikit-learn
    5. Returns top 12 recommendations with reasoning
    """
    # Get user's ratings
    ratings = await db.ratings.find({'user_id': current_user['id']}, {'_id': 0}).to_list(1000)

    if len(ratings) < 3:
        # Not enough data, return trending movies
        trending_data = await tmdb_request('/trending/movie/week')
        if not trending_data:
            return []

        recommendations = []
        for movie in trending_data.get('results', [])[:10]:
            recommendations.append({
                'movie_id': movie['id'],
                'title': movie['title'],
                'poster_path': movie.get('poster_path'),
                'overview': movie.get('overview'),
                'vote_average': movie.get('vote_average', 0),
                'release_date': movie.get('release_date'),
                'genres': movie.get('genre_ids', []),
                'media_type': 'movie',
                'reason': 'Trending this week - discover popular movies!',
                'similarity_score': 0.9
            })
        return recommendations

    # Build user profile from highly rated content (>= 3.5 stars)
    liked_content = [r for r in ratings if r['rating'] >= 3.5]

    if not liked_content:
        # Fallback to trending
        trending_data = await tmdb_request('/trending/movie/week')
        if not trending_data:
            return []
        recommendations = []
        for movie in trending_data.get('results', [])[:10]:
            recommendations.append({
                'movie_id': movie['id'],
                'title': movie['title'],
                'poster_path': movie.get('poster_path'),
                'overview': movie.get('overview'),
                'vote_average': movie.get('vote_average', 0),
                'release_date': movie.get('release_date'),
                'genres': movie.get('genre_ids', []),
                'media_type': 'movie',
                'reason': 'Popular movies you might enjoy',
                'similarity_score': 0.8
            })
        return recommendations

    # Get genre mapping
    genres_data = await tmdb_request('/genre/movie/list', ttl=24*60*60)
    tv_genres_data = await tmdb_request('/genre/tv/list', ttl=24*60*60)
    genre_map = {}
    if genres_data:
        genre_map.update({g['id']: g['name'] for g in genres_data.get('genres', [])})
    if tv_genres_data:
        genre_map.update({g['id']: g['name'] for g in tv_genres_data.get('genres', [])})

    # Fetch detailed info for liked content to get keywords
    liked_details = []
    for content in liked_content[:10]:  # Limit to top 10 to avoid too many API calls
        media_type = content.get('media_type', 'movie')
        detail = await tmdb_request(f'/{media_type}/{content["movie_id"]}', {
            'append_to_response': 'keywords'
        })
        if detail:
            liked_details.append({
                'rating': content['rating'],
                'genres': [genre_map.get(g, '') for g in content.get('genres', [])],
                'keywords': [k.get('name', '') for k in (detail.get('keywords', {}).get('keywords') or detail.get('keywords', {}).get('results', []))][:10],
                'overview': detail.get('overview', ''),
                'title': content['title']
            })

    # Build user profile text with weighted repetition
    user_profile_parts = []
    for item in liked_details:
        weight = int(item['rating'])  # 4 or 5 stars
        # Add genres (weighted by rating)
        user_profile_parts.extend(item['genres'] * weight)
        # Add keywords (weighted by rating)
        user_profile_parts.extend(item['keywords'] * weight)
        # Add overview once
        user_profile_parts.append(item['overview'])

    user_profile_text = ' '.join(filter(None, user_profile_parts))

    if not user_profile_text:
        # Fallback if no text extracted
        trending_data = await tmdb_request('/trending/movie/week')
        if not trending_data:
            return []
        recommendations = []
        for movie in trending_data.get('results', [])[:10]:
            recommendations.append({
                'movie_id': movie['id'],
                'title': movie['title'],
                'poster_path': movie.get('poster_path'),
                'overview': movie.get('overview'),
                'vote_average': movie.get('vote_average', 0),
                'release_date': movie.get('release_date'),
                'genres': movie.get('genre_ids', []),
                'media_type': 'movie',
                'reason': 'Popular content you might enjoy',
                'similarity_score': 0.8
            })
        return recommendations

    # Get top genres for discovery
    genre_counts = {}
    for item in liked_details:
        for genre in item['genres']:
            if genre:
                genre_counts[genre] = genre_counts.get(genre, 0) + 1

    top_genre_names = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:3]
    top_genre_ids = [gid for gid, name in genre_map.items() if name in [g[0] for g in top_genre_names]]

    # Discover content
    genre_str = ','.join(map(str, top_genre_ids[:3]))

    movie_discover = await tmdb_request('/discover/movie', {
        'with_genres': genre_str,
        'sort_by': 'vote_average.desc',
        'vote_count.gte': 100,
        'page': 1
    })

    tv_discover = await tmdb_request('/discover/tv', {
        'with_genres': genre_str,
        'sort_by': 'vote_average.desc',
        'vote_count.gte': 100,
        'page': 1
    })

    # Combine results
    candidates = []
    if movie_discover:
        for m in movie_discover.get('results', [])[:15]:
            m['media_type'] = 'movie'
            candidates.append(m)
    if tv_discover:
        for t in tv_discover.get('results', [])[:15]:
            t['media_type'] = 'tv'
            candidates.append(t)

    # Filter out already rated
    rated_ids = {r['movie_id'] for r in ratings}
    candidates = [c for c in candidates if c['id'] not in rated_ids]

    if not candidates:
        return []

    # Fetch details for candidates
    candidate_details = []
    for candidate in candidates[:30]:  # Limit API calls
        media_type = candidate.get('media_type', 'movie')
        detail = await tmdb_request(f'/{media_type}/{candidate["id"]}', {
            'append_to_response': 'keywords'
        })
        if detail:
            candidate_details.append({
                'id': candidate['id'],
                'title': candidate.get('title') or candidate.get('name', ''),
                'media_type': media_type,
                'poster_path': candidate.get('poster_path'),
                'overview': detail.get('overview', ''),
                'vote_average': detail.get('vote_average', 0),
                'release_date': candidate.get('release_date') or candidate.get('first_air_date'),
                'genres': [genre_map.get(g['id'], g['name']) for g in detail.get('genres', [])],
                'genre_ids': [g['id'] for g in detail.get('genres', [])],
                'keywords': [k.get('name', '') for k in (detail.get('keywords', {}).get('keywords') or detail.get('keywords', {}).get('results', []))][:10]
            })

    if not candidate_details:
        return []

    # TF-IDF Vectorization
    try:
        # Build candidate texts
        candidate_texts = []
        for item in candidate_details:
            text_parts = item['genres'] + item['keywords'] + [item['overview']]
            candidate_texts.append(' '.join(filter(None, text_parts)))

        # Create vectorizer with memory optimization
        vectorizer = TfidfVectorizer(
            max_features=300,      # Limit vocabulary size
            max_df=0.85,           # Remove very common words
            min_df=2,              # Remove very rare words
            stop_words='english',
            lowercase=True
        )

        # Fit on all texts (user + candidates)
        all_texts = [user_profile_text] + candidate_texts
        tfidf_matrix = vectorizer.fit_transform(all_texts)

        # User profile is first vector
        user_vector = tfidf_matrix[0:1]
        candidate_vectors = tfidf_matrix[1:]

        # Calculate cosine similarities
        similarities = cosine_similarity(user_vector, candidate_vectors)[0]

        # Build recommendations with similarity scores
        recommendations = []
        top_rated = max(liked_details, key=lambda x: x['rating']) if liked_details else None

        for idx, item in enumerate(candidate_details):
            similarity_score = float(similarities[idx])

            # Generate reason
            overlapping_genres = [g for g in item['genres'] if g in [ld['genres'][0] for ld in liked_details if ld['genres']]]
            content_type_label = 'show' if item['media_type'] == 'tv' else 'movie'

            if top_rated and overlapping_genres:
                reason = f"Because you liked '{top_rated['title']}' - similar {', '.join(overlapping_genres[:2])} {content_type_label}"
            elif overlapping_genres:
                reason = f"Based on your love for {', '.join(overlapping_genres[:2])} content"
            else:
                reason = f"Recommended based on your taste ({int(similarity_score*100)}% match)"

            recommendations.append({
                'movie_id': item['id'],
                'title': item['title'],
                'poster_path': item['poster_path'],
                'overview': item['overview'],
                'vote_average': item['vote_average'],
                'release_date': item['release_date'],
                'genres': item['genre_ids'],
                'media_type': item['media_type'],
                'reason': reason,
                'similarity_score': similarity_score
            })

        # Sort by similarity score (primary) and rating (secondary)
        recommendations.sort(key=lambda x: (x['similarity_score'], x['vote_average']), reverse=True)

        return recommendations[:12]

    except Exception as e:
        logging.error(f"TF-IDF recommendation error: {e}")
        # Fallback to simple genre-based if TF-IDF fails
        simple_recs = []
        for item in candidate_details[:12]:
            simple_recs.append({
                'movie_id': item['id'],
                'title': item['title'],
                'poster_path': item['poster_path'],
                'overview': item['overview'],
                'vote_average': item['vote_average'],
                'release_date': item['release_date'],
                'genres': item['genre_ids'],
                'media_type': item['media_type'],
                'reason': 'Recommended based on your preferences',
                'similarity_score': 0.7
            })
        return simple_recs


# Health check endpoint
@app.get("/")
async def health_check():
    """Health check endpoint."""
    return {"message": "Cinephile Recommendations API", "status": "healthy"}


# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Startup/Shutdown events
@app.on_event("startup")
async def startup_db_client():
    """Test MongoDB connection on startup."""
    try:
        # Test connection
        await db.users.find_one({})
        logger.info("MongoDB connection successful")
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {e}")


@app.on_event("shutdown")
async def shutdown_db_client():
    """Close MongoDB connection on shutdown."""
    client.close()
