import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.config.config import settings, logger
from backend.app.database.database import init_db
from backend.app.api.router import router

app = FastAPI(
    title="AI-Powered Person Analysis & Re-Identification System",
    description="Backend API for real-time person detection, tracking, dress color detection, body type classification, height estimation, and vector ReID search.",
    version="1.0.0"
)

# Set up CORS middleware to allow communication with React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    logger.info("Starting FastAPI application...")
    await init_db()

@app.get("/")
def read_root():
    return {
        "status": "online",
        "system": "Person Analysis & ReID API",
        "docs_url": "/docs"
    }

# Include routers
app.include_router(router)

if __name__ == "__main__":
    uvicorn.run(
        "backend.app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True
    )
