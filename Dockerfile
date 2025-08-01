# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /code

# Copy the requirements file into the container at /code
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
# --no-cache-dir: Disables the cache, which reduces the image size.
# --trusted-host pypi.python.org: Can help avoid SSL issues in some networks.
RUN pip install --no-cache-dir --trusted-host pypi.python.org -r requirements.txt

# Copy the rest of the application code into the container at /code
COPY ./app /code/app

# Make port 8501 available to the world outside this container
# This is the default port for Streamlit
EXPOSE 8501

# Run app.py when the container launches
# The --server.address=0.0.0.0 flag makes the app accessible from the host machine
# The API key (e.g., OPENAI_API_KEY) must be passed at runtime using the -e flag.
CMD ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0"]
