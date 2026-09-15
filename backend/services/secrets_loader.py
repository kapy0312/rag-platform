"""
共用的 Secrets Manager 讀取工具。

同一個 Lambda 執行環境裡，Python 對同一支模組只會真正 import 一次
（之後的 import 都是從快取拿），所以 llm.py / embedding.py / vector_store.py
就算各自呼叫 load_secret() 讀同一個 secret name，實際只會打一次
Secrets Manager API，不用擔心重複呼叫的成本或延遲。
"""
import json
import os

import boto3

_cache: dict[str, dict] = {}


def load_secret(secret_name: str) -> dict:
    if secret_name in _cache:
        return _cache[secret_name]

    client = boto3.client(
        "secretsmanager", region_name=os.getenv("AWS_REGION", "us-east-1")
    )
    resp = client.get_secret_value(SecretId=secret_name)
    secret = json.loads(resp["SecretString"])
    _cache[secret_name] = secret
    return secret