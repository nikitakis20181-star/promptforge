"""HTTP API and web UI. Run with: uvicorn promptforge.api:app"""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__, billing
from .config import PLANS, Settings
from .db import Database
from .engine import Optimizer
from .llm import LLMError, make_llm
from .schemas import OptimizeRequest

log = logging.getLogger("promptforge")
STATIC = Path(__file__).parent / "static"


class CheckoutRequest(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=200)
    plan: str


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.db = Database(settings.db_path)
        app.state.db.fail_interrupted()
        app.state.tasks = {}
        app.state.semaphore = asyncio.Semaphore(settings.concurrency)
        yield
        for task in list(app.state.tasks.values()):
            task.cancel()

    app = FastAPI(title="PromptForge", version=__version__, lifespan=lifespan)

    def account(request: Request, authorization: str = Header(default="")):
        row = request.app.state.db.account_by_key(authorization.removeprefix("Bearer ").strip())
        if row is None:
            raise HTTPException(401, "Invalid or inactive API key")
        return row

    async def execute(db: Database, run_id: str, req: OptimizeRequest,
                      semaphore: asyncio.Semaphore):
        llm = None
        try:
            llm = make_llm(settings)
            optimizer = Optimizer(
                llm, req, settings.concurrency,
                lambda stage, calls: db.update_run(run_id, stage=stage, calls=calls),
                semaphore=semaphore)
            result = await optimizer.run()
            db.update_run(run_id, status="done", stage="done", calls=result.llm_calls,
                          result=result.model_dump_json())
        except (ValueError, LLMError) as exc:
            db.update_run(run_id, status="failed", error=str(exc)[:500])
        except Exception:
            log.exception("run %s crashed", run_id)
            db.update_run(run_id, status="failed", error="internal error")
        finally:
            if llm:
                await llm.close()

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "demo": settings.provider == "mock"}

    @app.get("/v1/plans")
    def plans():
        return PLANS

    @app.get("/v1/me")
    def me(request: Request, acc=Depends(account)):
        return {"email": acc["email"], "plan": acc["plan"],
                "runs_used": request.app.state.db.runs_this_month(acc["id"]),
                "limits": PLANS[acc["plan"]]}

    @app.post("/v1/optimizations", status_code=202)
    async def optimize(body: OptimizeRequest, request: Request, acc=Depends(account)):
        db: Database = request.app.state.db
        limits = PLANS[acc["plan"]]
        if body.population > limits["max_population"]:
            raise HTTPException(403, f"Plan allows population up to {limits['max_population']}")
        if body.max_calls > limits["max_calls_per_run"]:
            raise HTTPException(403, f"Plan allows max_calls up to {limits['max_calls_per_run']}")
        # No await between the check and the insert, so the quota cannot be raced.
        if db.runs_this_month(acc["id"]) >= limits["runs_per_month"]:
            raise HTTPException(429, "Monthly run quota exhausted")
        run_id = db.create_run(acc["id"], body.model_dump_json())
        tasks = request.app.state.tasks
        task = asyncio.create_task(execute(db, run_id, body, request.app.state.semaphore))
        tasks[run_id] = task
        task.add_done_callback(lambda _: tasks.pop(run_id, None))
        db.audit(acc["id"], "run.create", run_id)
        return {"id": run_id, "status": "running"}

    @app.get("/v1/optimizations/{run_id}")
    async def get_run(run_id: str, request: Request, acc=Depends(account)):
        row = request.app.state.db.get_run(run_id, acc["id"])
        if row is None:
            raise HTTPException(404, "Run not found")
        return {"id": row["id"], "status": row["status"], "stage": row["stage"],
                "llm_calls": row["calls"], "error": row["error"],
                "result": json.loads(row["result"]) if row["result"] else None}

    def own_run(request: Request, run_id: str, account_id: int):
        row = request.app.state.db.get_run(run_id, account_id)
        if row is None:
            raise HTTPException(404, "Run not found")
        return row

    def stop(request: Request, run_id: str) -> None:
        task = request.app.state.tasks.get(run_id)
        if task:
            task.cancel()

    @app.get("/v1/optimizations")
    async def history(request: Request, acc=Depends(account)):
        return [{"id": r["id"], "status": r["status"], "llm_calls": r["calls"],
                 "task": json.loads(r["request"])["task"], "created_at": r["created_at"]}
                for r in request.app.state.db.list_runs(acc["id"])]

    @app.post("/v1/optimizations/{run_id}/cancel")
    async def cancel(run_id: str, request: Request, acc=Depends(account)):
        row = own_run(request, run_id, acc["id"])
        if row["status"] != "running":
            raise HTTPException(409, "Run already finished")
        stop(request, run_id)
        # A cancelled run still counts against the quota: its LLM calls were paid for.
        request.app.state.db.update_run(run_id, status="cancelled")
        request.app.state.db.audit(acc["id"], "run.cancel", run_id)
        return {"id": run_id, "status": "cancelled"}

    @app.delete("/v1/optimizations/{run_id}", status_code=204)
    async def delete(run_id: str, request: Request, acc=Depends(account)):
        row = own_run(request, run_id, acc["id"])
        if row["status"] == "running":
            raise HTTPException(409, "Cancel the run first")
        request.app.state.db.erase_run(run_id)
        request.app.state.db.audit(acc["id"], "run.delete", run_id)

    @app.post("/v1/keys/rotate", status_code=201)
    async def rotate(request: Request, authorization: str = Header(default=""),
                     acc=Depends(account)):
        db: Database = request.app.state.db
        key = db.rotate_key(authorization.removeprefix("Bearer ").strip(), acc["id"])
        db.audit(acc["id"], "key.rotate")
        return {"api_key": key}

    @app.get("/v1/audit")
    async def audit(request: Request, acc=Depends(account)):
        return [dict(row) for row in request.app.state.db.audit_log(acc["id"])]

    @app.post("/v1/team/keys", status_code=201)
    async def team_key(request: Request, acc=Depends(account)):
        db: Database = request.app.state.db
        if db.key_count(acc["id"]) >= PLANS[acc["plan"]]["seats"]:
            raise HTTPException(403, "No free seats on this plan")
        db.audit(acc["id"], "key.create")
        return {"api_key": db.add_key(acc["id"])}

    @app.post("/billing/checkout")
    async def checkout(body: CheckoutRequest, request: Request):
        if body.plan not in PLANS:
            raise HTTPException(422, "Unknown plan")
        if not (settings.stripe_secret and getattr(settings, f"stripe_price_{body.plan}")):
            raise HTTPException(503, "Billing is not configured")
        db: Database = request.app.state.db
        account_id, key = db.create_account(body.email, body.plan, active=False)
        try:
            url = await billing.create_checkout(settings, body.plan, body.email, account_id)
        except Exception:
            log.exception("checkout failed")
            raise HTTPException(502, "Payment provider error") from None
        return {"checkout_url": url, "api_key": key,
                "note": "Save the key now. It starts working after payment."}

    @app.post("/billing/webhook")
    async def webhook(request: Request, stripe_signature: str = Header(default="")):
        payload = await request.body()
        if not billing.verify_signature(payload, stripe_signature,
                                        settings.stripe_webhook_secret):
            raise HTTPException(400, "Bad signature")
        event = json.loads(payload)
        obj = event["data"]["object"]
        db: Database = request.app.state.db
        if event["type"] in ("checkout.session.completed",
                             "checkout.session.async_payment_succeeded"):
            if obj.get("payment_status") in ("paid", "no_payment_required"):
                db.activate(int(obj["client_reference_id"]), obj.get("subscription"))
        elif event["type"] == "customer.subscription.deleted":
            db.deactivate_subscription(obj["id"])
        return {"received": True}

    return app


app = create_app()
