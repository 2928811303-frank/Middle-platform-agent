"""提示词库管理 API - /prompts"""

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from api.auth import get_current_user
from agents.prompt_library import get_prompt_library

router = APIRouter(prefix="/prompts", tags=["提示词库"])


class CreatePromptRequest(BaseModel):
    name: str
    content: str
    prompt_id: Optional[str] = None   # 手动指定 ID，为空则自动生成
    category: str = "通用"
    prompt_type: str = "system"
    industry: str = "通用"
    tags: Optional[List[str]] = None
    description: str = ""
    tenant_id: Optional[str] = None


class UpdatePromptRequest(BaseModel):
    name: Optional[str] = None
    content: Optional[str] = None
    category: Optional[str] = None
    prompt_type: Optional[str] = None
    industry: Optional[str] = None
    tags: Optional[List[str]] = None
    enabled: Optional[bool] = None
    description: Optional[str] = None


class RenderPromptRequest(BaseModel):
    variables: Optional[dict] = None


@router.get("", summary="获取提示词列表")
async def list_prompts(
    category: Optional[str] = None,
    industry: Optional[str] = None,
    prompt_type: Optional[str] = None,
    search: Optional[str] = None,
    current_user: dict = Depends(get_current_user),
):
    lib = get_prompt_library()
    # 普通用户只能看自己租户和全局提示词
    from api.tenant_routes import get_user_tenant_id
    tenant_id = get_user_tenant_id(current_user.get("sub", ""))
    # admin 能看所有
    filter_tenant = None if current_user.get("role") == "admin" else tenant_id

    prompts = lib.list_prompts(
        category=category,
        industry=industry,
        prompt_type=prompt_type,
        tenant_id=filter_tenant,
        search=search,
    )
    return {
        "prompts": [p.to_dict() for p in prompts],
        "total": len(prompts),
    }


@router.post("", summary="新增提示词")
async def create_prompt(req: CreatePromptRequest, current_user: dict = Depends(get_current_user)):
    lib = get_prompt_library()
    # platform_admin 可创建全局提示词（tenant_id=None）；其他角色强制绑定自己的租户
    if current_user.get("role") != "platform_admin":
        from api.tenant_routes import get_user_tenant_id
        tenant_id = get_user_tenant_id(current_user.get("sub", ""))
        req.tenant_id = tenant_id

    # 校验自定义 prompt_id 是否已存在
    if req.prompt_id:
        if lib.get(req.prompt_id):
            raise HTTPException(status_code=400, detail=f"ID '{req.prompt_id}' 已被占用，请换一个")

    template = lib.add(
        name=req.name,
        content=req.content,
        category=req.category,
        prompt_type=req.prompt_type,
        industry=req.industry,
        tags=req.tags or [],
        tenant_id=req.tenant_id,
        created_by=current_user.get("sub", "user"),
        description=req.description,
        prompt_id=req.prompt_id or None,
    )
    return {"status": "success", "prompt_id": template.prompt_id, "message": f"提示词 {req.name} 已创建"}


@router.get("/top-used", summary="获取最常用的提示词")
async def top_used_prompts(limit: int = 10, current_user: dict = Depends(get_current_user)):
    lib = get_prompt_library()
    top = lib.get_top_used(limit)
    return {"prompts": [p.to_dict() for p in top]}


@router.get("/{prompt_id}", summary="获取提示词详情")
async def get_prompt(prompt_id: str, current_user: dict = Depends(get_current_user)):
    lib = get_prompt_library()
    template = lib.get(prompt_id)
    if not template:
        raise HTTPException(status_code=404, detail="提示词不存在")
    return template.to_dict()


@router.put("/{prompt_id}", summary="更新提示词")
async def update_prompt(
    prompt_id: str,
    req: UpdatePromptRequest,
    current_user: dict = Depends(get_current_user),
):
    lib = get_prompt_library()
    template = lib.get(prompt_id)
    if not template:
        raise HTTPException(status_code=404, detail="提示词不存在")
    # 权限：admin / platform_admin 可改所有；普通用户只能改自己租户的
    role = current_user.get("role")
    if role not in ("admin", "platform_admin"):
        from api.tenant_routes import get_user_tenant_id
        tenant_id = get_user_tenant_id(current_user.get("sub", ""))
        if template.tenant_id is None:
            raise HTTPException(status_code=403, detail="无权修改此提示词（system 类型提示词仅平台管理员可修改）")
        if template.tenant_id != tenant_id:
            raise HTTPException(status_code=403, detail="无权修改此提示词")

    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    success = lib.update(prompt_id, updates)
    if not success:
        raise HTTPException(status_code=404, detail="提示词不存在")
    return {"status": "success", "message": f"提示词 {prompt_id} 已更新（版本已升级）"}


@router.delete("/{prompt_id}", summary="删除提示词")
async def delete_prompt(prompt_id: str, current_user: dict = Depends(get_current_user)):
    lib = get_prompt_library()
    template = lib.get(prompt_id)
    if not template:
        raise HTTPException(status_code=404, detail="提示词不存在")

    role = current_user.get("role")
    if role in ("admin", "platform_admin"):
        # admin / platform_admin 可删除任何非内置提示词
        pass
    else:
        # 普通用户只能删除属于自己租户的提示词（system 类型无租户归属，不允许普通用户删除）
        from api.tenant_routes import get_user_tenant_id
        tenant_id = get_user_tenant_id(current_user.get("sub", ""))
        if template.tenant_id is None:
            raise HTTPException(status_code=403, detail="无权删除此提示词（system 类型提示词仅平台管理员可删除）")
        if template.tenant_id != tenant_id:
            raise HTTPException(status_code=403, detail="无权删除此提示词（只能删除本租户的提示词）")

    success = lib.delete(prompt_id)
    if not success:
        raise HTTPException(status_code=400, detail="内置提示词不可删除")
    return {"status": "success", "message": f"提示词 {prompt_id} 已删除"}


@router.post("/{prompt_id}/render", summary="渲染提示词（填充变量）")
async def render_prompt(
    prompt_id: str,
    req: RenderPromptRequest,
    current_user: dict = Depends(get_current_user),
):
    lib = get_prompt_library()
    rendered = lib.render(prompt_id, req.variables)
    if rendered is None:
        raise HTTPException(status_code=404, detail="提示词不存在")
    return {"prompt_id": prompt_id, "rendered": rendered}


@router.get("/{prompt_id}/history", summary="获取提示词历史版本")
async def get_prompt_history(prompt_id: str, current_user: dict = Depends(get_current_user)):
    lib = get_prompt_library()
    history = lib.get_history(prompt_id)
    return {"prompt_id": prompt_id, "history": history, "total": len(history)}


@router.post("/{prompt_id}/rollback/{version}", summary="回滚到指定版本")
async def rollback_prompt(
    prompt_id: str,
    version: int,
    current_user: dict = Depends(get_current_user),
):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    lib = get_prompt_library()
    success = lib.rollback(prompt_id, version)
    if not success:
        raise HTTPException(status_code=400, detail="版本不存在或回滚失败")
    return {"status": "success", "message": f"提示词 {prompt_id} 已回滚到版本 {version}"}
