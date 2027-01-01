from fastapi import APIRouter

from app.api.v1 import health
from app.api.v1 import documents
from app.api.v1 import search
from app.api.v1 import answers

router = APIRouter()
router.include_router(health.router)
router.include_router(documents.router)
router.include_router(search.router)
router.include_router(answers.router)
