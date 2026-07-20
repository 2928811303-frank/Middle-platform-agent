"""技能库管理 API - /skills"""

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from api.auth import get_current_user
from agents.skills_manager import get_skill_registry, SkillMeta

router = APIRouter(prefix="/skills", tags=["技能库"])


class CreateSkillRequest(BaseModel):
    skill_id: str
    name: str
    description: str
    industry: str = "通用"
    tags: Optional[List[str]] = None
    input_schema: Optional[dict] = None
    output_schema: Optional[dict] = None
    requires_rpa: bool = False
    requires_http: bool = False
    allowed_roles: Optional[List[str]] = None


class UpdateSkillRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    industry: Optional[str] = None
    tags: Optional[List[str]] = None
    enabled: Optional[bool] = None
    requires_rpa: Optional[bool] = None
    requires_http: Optional[bool] = None
    allowed_roles: Optional[List[str]] = None


class ExecuteSkillRequest(BaseModel):
    params: dict = {}
    context: Optional[dict] = None


@router.get("", summary="获取技能列表")
async def list_skills(
    industry: Optional[str] = None,
    tag: Optional[str] = None,
    current_user: dict = Depends(get_current_user),
):
    registry = get_skill_registry()
    user_role = current_user.get("role", "user")
    tags = [tag] if tag else None
    skills = registry.list_skills(industry=industry, tags=tags, role=user_role)
    return {
        "skills": [s.to_dict() for s in skills],
        "total": len(skills),
    }


@router.post("", summary="注册自定义技能")
async def create_skill(req: CreateSkillRequest, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    registry = get_skill_registry()
    if registry.get(req.skill_id):
        raise HTTPException(status_code=400, detail=f"技能 {req.skill_id} 已存在")
    meta = SkillMeta(
        skill_id=req.skill_id,
        name=req.name,
        description=req.description,
        industry=req.industry,
        tags=req.tags or [],
        input_schema=req.input_schema or {},
        output_schema=req.output_schema or {},
        requires_rpa=req.requires_rpa,
        requires_http=req.requires_http,
        allowed_roles=req.allowed_roles or ["admin", "user"],
    )
    registry.register(meta, persist=True)
    return {"status": "success", "skill_id": req.skill_id, "message": f"技能 {req.name} 注册成功"}


@router.get("/{skill_id}", summary="获取技能详情")
async def get_skill(skill_id: str, current_user: dict = Depends(get_current_user)):
    skill = get_skill_registry().get(skill_id)
    if not skill:
        raise HTTPException(status_code=404, detail="技能不存在")
    return skill.to_dict()


@router.put("/{skill_id}", summary="更新技能配置")
async def update_skill(skill_id: str, req: UpdateSkillRequest, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    success = get_skill_registry().update_skill(skill_id, updates)
    if not success:
        raise HTTPException(status_code=404, detail="技能不存在")
    return {"status": "success", "message": f"技能 {skill_id} 已更新"}


@router.delete("/{skill_id}", summary="删除自定义技能")
async def delete_skill(skill_id: str, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    success = get_skill_registry().delete_skill(skill_id)
    if not success:
        raise HTTPException(status_code=400, detail="技能不存在或为内置技能（不可删除）")
    return {"status": "success", "message": f"技能 {skill_id} 已删除"}


@router.post("/{skill_id}/execute", summary="测试执行技能")
async def execute_skill(
    skill_id: str,
    req: ExecuteSkillRequest,
    current_user: dict = Depends(get_current_user),
):
    registry = get_skill_registry()
    skill = registry.get(skill_id)
    if not skill:
        raise HTTPException(status_code=404, detail="技能不存在")
    user_role = current_user.get("role", "user")
    if user_role not in skill.allowed_roles:
        raise HTTPException(status_code=403, detail="无权执行此技能")
    result = await registry.execute(skill_id, req.params, req.context)
    return result


@router.get("/{skill_id}/search", summary="按描述搜索技能")
async def search_skills(q: str, current_user: dict = Depends(get_current_user)):
    registry = get_skill_registry()
    results = registry.search_by_description(q)
    return {"skills": [s.to_dict() for s in results], "total": len(results), "query": q}
