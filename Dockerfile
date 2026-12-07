FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY helping_funcs.py .
COPY for_prod/ for_prod/

EXPOSE 8000

CMD ["uvicorn", "for_prod.main:app", "--host", "0.0.0.0", "--port", "8000"]