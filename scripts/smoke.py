"""Exercise real release loading through the ASGI boundary."""

from fastapi.testclient import TestClient
from src.api.main import app
from src.data.schema import EXAMPLE


def main():
    c = TestClient(app)
    info = c.get("/model/info").raise_for_status().json()
    assert c.get("/ready").status_code == 200
    row = {**EXAMPLE, "TotalCharges": None}
    single = c.post("/predict", json=row).raise_for_status().json()
    batch = c.post("/predict/batch", json=[EXAMPLE, row]).raise_for_status().json()
    explanation = c.post("/explain", json=row).raise_for_status().json()
    assert abs(single["churn_probability"] - batch[1]["churn_probability"]) < 1e-10
    assert abs(single["churn_probability"] - explanation["reconstructed_probability"]) < 1e-6
    assert single["run_id"] == info["run_id"] == explanation["run_id"]
    print("Smoke test passed", info["run_id"])


if __name__ == "__main__":
    main()
