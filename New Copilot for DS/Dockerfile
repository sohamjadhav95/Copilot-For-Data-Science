FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user backend ./backend
COPY --chown=user:user frontend ./frontend
COPY --chown=user:user example ./example

ENV PYTHONUNBUFFERED=1 \
    AUTH_REQUIRED=1 \
    ADMIN_EMAIL=mail.sohamjadhav@gmail.com \
    ALLOWED_HOSTS=* \
    MAX_UPLOAD_MB=5 \
    RATE_LIMIT_PER_MIN=6 \
    RATE_LIMIT_PER_DAY=60 \
    FRAME_ANCESTORS="'none'"

USER user
EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips=*"]
