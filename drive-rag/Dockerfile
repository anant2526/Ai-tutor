FROM python:3.12-slim
WORKDIR /app
# The CPU build of PyTorch saves several GB compared with the default one.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home app && mkdir -p data /home/app/.cache && chown -R app data /home/app/.cache
USER app
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
