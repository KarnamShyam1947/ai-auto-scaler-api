FROM tensorflow/tensorflow:2.19.0

RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libgl1

WORKDIR /app

COPY requirements.txt .

RUN /usr/bin/python3 -m pip install --upgrade pip

RUN pip install --no-cache-dir --ignore-installed blinker -r requirements.txt

COPY . .

EXPOSE 5050

CMD ["python", "-m", "flask", "run"]
