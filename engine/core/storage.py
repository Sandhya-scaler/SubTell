import os
from datetime import datetime, timezone
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

TABLE = "call_debriefs"
TIMEOUT_SEC = 5


class CloudStorage:
    """
    Optional Supabase persistence for post-call summaries.

    With no SUPABASE_URL / SUPABASE_KEY in engine/.env it stays switched off, and any
    cloud error is logged instead of raised, so the app always works without it.
    """

    def __init__(self, url: Optional[str] = None, key: Optional[str] = None):
        url = (url if url is not None else os.getenv("SUPABASE_URL", "")).strip()
        key = (key if key is not None else os.getenv("SUPABASE_KEY", "")).strip()
        self.client = None

        if not url or not key:
            print("☁️ Cloud history is off (no Supabase keys). Everything else works as normal.")
            return
        try:
            # Imported here so the engine still starts if the package isn't installed.
            from supabase import ClientOptions, create_client

            self.client = create_client(
                url, key, options=ClientOptions(postgrest_client_timeout=TIMEOUT_SEC)
            )
            print("☁️ Cloud history is on (Supabase).")
        except Exception as e:
            print(f"[Storage Warning] Supabase is unavailable, cloud history is off: {e}")

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def save_debrief(self, session_id: str, mode: str, debrief: dict) -> bool:
        """Save one call's summary. Re-opening the summary updates the same row."""
        if not self.enabled:
            return False
        row = {
            "session_id": session_id,
            "mode": mode,
            "rating": debrief.get("rating", ""),
            "takeaway": debrief.get("takeaway", ""),
            "moments": debrief.get("moments", []),
            "follow_up": debrief.get("follow_up", ""),
            "total_moments": debrief.get("total_moments", 0),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self.client.table(TABLE).upsert(row, on_conflict="session_id").execute()
            return True
        except Exception as e:
            print(f"[Storage Warning] Could not save the call summary: {e}")
            return False

    def get_history(self, limit: int = 20) -> dict:
        """Most recent summaries first. Always returns the same shape, even on failure."""
        if not self.enabled:
            return {"enabled": False, "calls": [], "error": None}
        try:
            result = (
                self.client.table(TABLE)
                .select("*")
                .order("created_at", desc=True)
                .limit(limit)
                .execute()
            )
            return {"enabled": True, "calls": result.data or [], "error": None}
        except Exception as e:
            print(f"[Storage Warning] Could not load call history: {e}")
            return {"enabled": True, "calls": [], "error": "Could not reach cloud history."}
