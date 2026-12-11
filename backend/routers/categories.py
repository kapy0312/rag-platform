from fastapi import APIRouter, HTTPException, Depends
from models import CategoryCreate, CategoryOut
from services.vector_store import delete_by_category_id
import database
from routers.documents import remove_stored_file
from services.auth import require_admin

router = APIRouter(prefix="/api/categories", tags=["categories"])


@router.get("", response_model=list[CategoryOut])
async def list_categories():
    return database.list_categories()


@router.post("", response_model=CategoryOut, status_code=201,
             dependencies=[Depends(require_admin)])
async def create_category(body: CategoryCreate):
    try:
        item = database.create_category(body.name, body.description, body.color)
    except ValueError as e:
        if str(e) == "DUPLICATE_NAME":
            raise HTTPException(status_code=409, detail="類別名稱已存在")
        raise
    return item


@router.delete("/{cat_id}", status_code=204, dependencies=[Depends(require_admin)])
async def delete_category(cat_id: int):
    existing = database.get_category(cat_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="類別不存在")

    # 先記下底下有哪些文件：database.delete_category 會把文件資料列一起刪掉，
    # 刪完就查不到檔名，S3／本機的原始 PDF 會變成沒人管的孤兒檔
    docs = database.list_documents(cat_id)

    try:
        await delete_by_category_id(cat_id)
    except Exception as e:
        print(f"[WARN] Qdrant delete failed: {e}")

    for d in docs:
        try:
            remove_stored_file(d["filename"])
        except Exception as e:  # 單一檔案刪失敗不影響其他檔案跟資料列的刪除
            print(f"[WARN] 刪除原始檔失敗 {d['filename']}: {e}")

    database.delete_category(cat_id)