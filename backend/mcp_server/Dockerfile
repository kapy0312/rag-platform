# rag-platform MCP Server（Phase D）：部署成 AWS Lambda 容器
# 跟 api Lambda 同一套做法：Lambda Web Adapter 把 Lambda 的呼叫轉成一般 HTTP 請求，
# server.py 不用知道自己跑在 Lambda 上
FROM public.ecr.aws/docker/library/python:3.12-slim

COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

# PORT：Lambda Web Adapter 把請求轉送到哪個 port
# MCP_HOST=0.0.0.0：容器裡要聽所有介面，Lambda Web Adapter 才連得到
#   （聽 127.0.0.1 時 MCP SDK 會開 DNS rebinding 防護，只接受 Host 是 localhost 的請求，Lambda 網址會被擋成 421）
# /health 不需要密碼，給 Lambda Web Adapter 做存活檢查
ENV PORT=8000 \
    AWS_LWA_READINESS_CHECK_PATH=/health \
    MCP_TRANSPORT=http \
    MCP_HOST=0.0.0.0 \
    MCP_PORT=8000

WORKDIR /var/task

COPY requirements-lambda.txt ./
RUN pip install --no-cache-dir -r requirements-lambda.txt

COPY server.py ./

CMD ["python", "server.py"]
