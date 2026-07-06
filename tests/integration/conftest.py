import os

# Set INTEGRATION_TEST env var so that FastAPI server and agent workflows know
# to run in mock mode during integration test runs.
os.environ["INTEGRATION_TEST"] = "TRUE"
