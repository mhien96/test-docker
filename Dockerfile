# Chọn Python base image
FROM python:3.11

# Đặt thư mục làm việc bên trong container
WORKDIR /app

# Copy toàn bộ file project vào container
COPY . .

# Cài đặt thư viện
RUN pip install --no-cache-dir -r requirements.txt

# Expose cổng Flask (5000)
EXPOSE 5000

# Chạy Flask app khi container start
CMD ["python", "app.py"]
