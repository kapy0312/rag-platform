FROM public.ecr.aws/docker/library/python:3.12-slim

# 這一行是 Lambda Web Adapter 的全部安裝步驟：把官方預編譯好的 binary
# 複製進容器的 /opt/extensions/ 目錄，Lambda 啟動時會自動把它當 extension 載入，
# 不需要改你任何一行 FastAPI/uvicorn 程式碼
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

ENV PORT=8000
# 對應你 query.py 的 SSE 串流，沒開這個 Lambda 會等全部生成完才一次吐出來，
# 前端就看不到逐字跳出的效果了
ENV AWS_LWA_INVOKE_MODE=RESPONSE_STREAM
# 指定用你自己寫的 /health 端點做存活檢查，而不是預設檢查 "/" 那個沒定義的路徑
ENV AWS_LWA_READINESS_CHECK_PATH=/health

WORKDIR /var/task

# 先只複製 requirements.txt 再裝套件，是常見的 Docker layer 快取技巧：
# 之後只要 requirements.txt 沒變，重新 build 時這一層可以直接用快取，
# 不用每次改一行程式碼就重新跑一次 pip install
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD exec uvicorn --host 0.0.0.0 --port=$PORT main:app