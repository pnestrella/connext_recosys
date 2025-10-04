from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict

from dotenv import load_dotenv

#pipelines
from app.pipelines.generation import generation
from app.pipelines.atlasSearch import atlasSearch
from app.pipelines.reranking import reranking


#converting to string before passing the outputs
from bson import ObjectId
from datetime import datetime

def make_jsonable(doc):
    """Recursively convert ObjectId and datetime into str/isoformat."""
    if isinstance(doc, list):
        return [make_jsonable(d) for d in doc]
    if isinstance(doc, dict):
        return {k: make_jsonable(v) for k, v in doc.items()}
    if isinstance(doc, ObjectId):
        return str(doc)
    if isinstance(doc, datetime):
        return doc.isoformat()
    return doc


load_dotenv()

app = FastAPI()

class RecommendationRequest(BaseModel):
    profileQuery: Dict 

@app.get('/')
async def root():
    return ({"message": "fast api is running :)"})

#To get the recommendation request from models
@app.post('/api/getReco')
async def getRecommendation(req: RecommendationRequest):
    if req.profileQuery['profileSummary'] is None:
     req.profileQuery['profileSummary'] = ''

        
    print(req,'pppppppppppp')
    

    #General search outputs
    generalSearchInputs = {
        "seekerUID" : req.profileQuery['seekerUID'],
        "userSearch": req.profileQuery['userSearch'],
        "jobTypes": req.profileQuery['jobTypes'],
        "currentJobPostings": req.profileQuery['currentJobPostings']
    }
    
    #Reranking inputs
    rerankingInputs = {
            "skills" : req.profileQuery['skills'],
            "industries": req.profileQuery['industries'],
            "profileSummary":req.profileQuery['profileSummary']
    }

    generationInputs = {
        "profileSummary": req.profileQuery['profileSummary'],
        "industries": req.profileQuery['industries'],
        "skills": req.profileQuery['skills'],
        "experience": req.profileQuery['experience'],
        "certifications":req.profileQuery['certifications']
    }
    

      
    try:
        #Part (1)
            #(Phase 1) - General Search
        generalSearch = await atlasSearch(generalSearchInputs)
        if(len(generalSearch) == 0):
            return ({"success":True, "message":{"code": "NO_JOBS","text": "No jobs were fetched"}})
        print(generalSearch)
            #(Phase 2) - Semantic Reranking
        rerankingPhase = await reranking(generalSearch, rerankingInputs)
        # #Part (2)
            #(Phase 3) - Feedback from LLM/ Generation
        generationPhase = await generation(generationInputs,rerankingPhase)

        print(generalSearch, "gensearch", len(generalSearch))
        
        for i in generalSearch:
            job_title = i.get("jobTitle")
            job_uid = i.get("jobUID")

            # Only print employerUID if it exists and is not None/empty
            if "employerUID" in i and i["employerUID"]:
                print(job_title, job_uid, "| EMPLOYERUID: ", i["employerUID"])
            else:
                print(job_title, job_uid)

        final_ouputs = []
        for i in range(len(generalSearch)):
            final_output = generationPhase[i].copy()

            for k, v in generalSearch[i].items():
                if k != 'score':
                 final_output[k] = v

            final_ouputs.append(final_output)
            
        print(len(final_ouputs))
        
        return make_jsonable(final_ouputs)

    except Exception as err:
        HTTPException(status_code=500, detail=f"There's an error in {str(err)}")()




    
