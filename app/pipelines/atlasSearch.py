from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
from light_embed import TextEmbedding
from typing import Dict, List
import os


# Model for VECTORIZING
model = TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')


# This is for pinecone / GENERAL Searching
async def atlasSearch(generalSearchInputs: Dict) -> List:
    # MongoDB connection
    uri = os.getenv('MONGODB_URI')
    client = MongoClient(uri, server_api=ServerApi('1'))
    db = client["connext"]
    collection = db["job_listings"]
    interactions_collection = db["job_interactions"]

    # User inputs
    seekerUID = generalSearchInputs['seekerUID']
    userSearch = generalSearchInputs['userSearch']['query']
    searchIndustry = generalSearchInputs['userSearch']['queryIndustry']
    jobTypes = generalSearchInputs['jobTypes']
    currentJobPostings = generalSearchInputs['currentJobPostings']

    interactions_cursor = interactions_collection.find(
        {"seekerUID": seekerUID},
        {"jobUID": 1, "_id": 0}
    )
    interactedJobs = [doc["jobUID"] for doc in interactions_cursor]
    swipesFilter = interactedJobs + currentJobPostings

    # Build filter dynamically
    match_stage = {}

    if searchIndustry:
        match_stage["jobIndustry"] = {"$in": searchIndustry}

    if swipesFilter:  # exclude jobs already interacted with
        match_stage["jobUID"] = {"$nin": swipesFilter}

    if jobTypes:  # only add if non-empty
        match_stage["employment"] = {"$in": jobTypes}
        
        

    # Vectorize query
    userSearchVectorized = model.encode(userSearch).tolist()

    # Aggregation pipeline
    generalSearchResult = collection.aggregate([
        # 1. Vector search
        {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "jobTitleVector",
                "queryVector": userSearchVectorized,
                "numCandidates": 75,
                "limit": 50,
                "filter": match_stage or {}
            }
        },

        # 2. Lookup employer details (internal jobs only)
        {
            "$lookup": {
                "from": "employers",
                "localField": "employerUID",
                "foreignField": "employerUID",
                "as": "employerData"
            }
        },

        # 3. Flatten employerData (keep null for externals)
        {
            "$unwind": {
                "path": "$employerData",
                "preserveNullAndEmptyArrays": True
            }
        },

        # 4. Unified company object
        {
            "$set": {
                "company": {
                    "name": {
                        "$cond": [
                            {"$eq": ["$isExternal", True]},
                            "$companyName",              # external job
                            "$employerData.companyName"  # internal job
                        ]
                    },
                    "profilePic": {
                        "$cond": [
                            {"$eq": ["$isExternal", True]},
                            "$profilePic",
                            "$employerData.profilePic"
                        ]
                    }
                }
            }
        },
        # 5. Projection cleanup
        {
            "$project": {
                "score": {"$meta": "vectorSearchScore"},
                "jobTitleVector": 0,
                "employerData": 0,
                "companyName": 0,
                "profilePic": 0
            }
        },
        # 6. Score threshold
        {
            "$match": {
                "score": {"$gte": 0.40}
            }
        }
    ])
    
    return list(generalSearchResult)
