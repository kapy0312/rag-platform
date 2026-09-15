from fastapi import APIRouter, HTTPException
from models import CategoryCreate, CategoryOut
from services.vector_store import delete_by_category_id
import database

router = APIRouter(prefix="/api/categories", tags=["categories"])


@router.get("", response_model=list[CategoryOut])
async def list_categories():
    return database.list_categories()


@router.post("", response_model=CategoryOut, status_code=201)
async def create_category(body: CategoryCreate):
    try:
        item = database.create_category(body.name, body.description, body.color)
    except ValueError as e:
        if str(e) == "DUPLICATE_NAME":
            raise HTTPException(status_code=409, detail="類別名稱已存在")
        raise
    return item


@router.delete("/{cat_id}", status_code=204)
async def delete_category(cat_id: int):
    existing = database.get_category(cat_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="類別不存在")

    try:
        await delete_by_category_id(cat_id)
    except Exception as e:
        print(f"[WARN] Qdrant delete failed: {e}")

    database.delete_category(cat_id)