"""Smoke test API: python scripts/smoke_api.py --url URL [--database-url URL_BAZY]."""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

SAMPLE = {
    "Administrative": 2,
    "Administrative_Duration": 30.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 20,
    "ProductRelated_Duration": 500.0,
    "BounceRates": 0.02,
    "ExitRates": 0.03,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


class SmokeFailure(Exception):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)
    print(f"  ok   {message}")


def read_api_key(env_file: Path) -> str | None:
    if os.environ.get("API_KEY"):
        return os.environ["API_KEY"]
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "API_KEY" and value.strip():
                return value.strip().strip("\"'")
    return None


def request(url: str, method: str = "GET", body: dict | None = None, api_key: str | None = None):
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["X-API-Key"] = api_key
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as error:
        return error.code, None


def count_predictions(database_url: str) -> int:
    from sqlalchemy import create_engine, text

    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            return connection.execute(text("SELECT COUNT(*) FROM predictions")).scalar_one()
    finally:
        engine.dispose()


def run(url: str, database_url: str | None, api_key: str) -> None:
    status, health = request(f"{url}/healthz")
    check(status == 200, "/healthz -> 200 bez tokenu")
    check(health.get("status") == "ok", "/healthz: status = ok")
    version = health.get("model_version")
    check(bool(version), f"/healthz: model_version = {version}")
    persistence = health.get("persistence")
    check(persistence in ("sql", "disabled"), f"/healthz: persistence = {persistence}")

    status, _ = request(f"{url}/predict", "POST", SAMPLE)
    check(status == 401, "/predict bez tokenu -> 401")
    status, _ = request(f"{url}/predict", "POST", SAMPLE, api_key="zly-token")
    check(status == 401, "/predict ze złym tokenem -> 401")

    if persistence == "sql":
        check(database_url is not None, "podano --database-url (wymagane przy persistence = sql)")
        before = count_predictions(database_url)

    status, body = request(f"{url}/predict", "POST", SAMPLE, api_key=api_key)
    check(status == 200, "/predict z poprawnym tokenem -> 200")
    check(set(body) == {"label", "probability", "model_version"}, f"schemat odpowiedzi: {body}")
    check(body["label"] in (0, 1), "label to 0 albo 1")
    check(0.0 <= body["probability"] <= 1.0, "probability w zakresie [0, 1]")
    check(body["model_version"] == health["model_version"], "model_version jak w /healthz")

    if persistence == "sql":
        after = count_predictions(database_url)
        check(after == before + 1, f"zapisano dokładnie 1 rekord ({before} -> {after})")
    else:
        print("  ok   persistence = disabled: brak zapisu jest poprawnym zachowaniem")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--database-url", help="np. sqlite:///docker-data/predictions.db")
    parser.add_argument("--env-file", default=".env", type=Path)
    args = parser.parse_args(argv)

    api_key = read_api_key(args.env_file)
    if not api_key:
        print("Smoke test: FAIL - brak API_KEY (zmienna środowiskowa albo .env)")
        return 1
    print(f"Smoke test API: {args.url}")
    try:
        run(args.url.rstrip("/"), args.database_url, api_key)
    except (SmokeFailure, OSError) as error:
        print(f"Smoke test: FAIL - {error}")
        return 1
    print("Smoke test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
