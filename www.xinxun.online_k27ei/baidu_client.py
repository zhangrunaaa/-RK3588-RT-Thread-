import base64
import asyncio
import httpx
from config import BAIDU_API_KEY, BAIDU_SECRET_KEY

TOKEN_URL = "https://aip.baidubce.com/oauth/2.0/token"
SUBMIT_URL = "https://aip.baidubce.com/rest/2.0/image-classify/v1/image-understanding/request"
RESULT_URL = "https://aip.baidubce.com/rest/2.0/image-classify/v1/image-understanding/get-result"

QUESTION = "请推理一下图片中的相关场景内容以及分析是否存在危险行为"

_access_token = None


async def _get_access_token() -> str:
    global _access_token
    if _access_token:
        return _access_token
    async with httpx.AsyncClient() as client:
        resp = await client.post(TOKEN_URL, params={
            "grant_type": "client_credentials",
            "client_id": BAIDU_API_KEY,
            "client_secret": BAIDU_SECRET_KEY,
        })
    data = resp.json()
    _access_token = data["access_token"]
    return _access_token


def _reset_token():
    global _access_token
    _access_token = None


async def analyze_image(image_bytes: bytes) -> str:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    token = await _get_access_token()

    # Step 1: submit task
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{SUBMIT_URL}?access_token={token}",
            json={"image": b64, "question": QUESTION},
        )
    data = resp.json()
    if "error_code" in data:
        if data["error_code"] == 110:
            _reset_token()
            return await analyze_image(image_bytes)
        raise Exception(f"提交失败: {data.get('error_msg', '未知错误')}")

    task_id = data["result"]["task_id"]

    # Step 2: poll for result
    await asyncio.sleep(2)
    for _ in range(30):
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{RESULT_URL}?access_token={token}",
                json={"task_id": task_id},
            )
        result = resp.json()
        if "error_code" in result:
            raise Exception(f"查询失败: {result.get('error_msg', '未知错误')}")

        ret_code = result["result"]["ret_code"]
        if ret_code == 0:
            return result["result"]["description"]
        await asyncio.sleep(1)

    raise Exception("处理超时")