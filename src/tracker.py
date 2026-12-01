"""Persistent JSON sent-log tracker to prevent duplicate company/contact outreach."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .discovery import extract_domain

IST = timezone(timedelta(hours=5, minutes=30))


class SentTracker:
    """Tracks sent outreach emails and emailed companies in a versioned JSON file."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.log_path.exists():
            return {"records": {}, "sent_companies": {}, "last_updated_utc": None}
        with self.log_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if "records" not in data or not isinstance(data["records"], dict):
            data["records"] = {}
        if "sent_companies" not in data or not isinstance(data["sent_companies"], dict):
            # Backfill from existing sent records for backward compatibility
            sent_companies: dict[str, Any] = {}
            for rec in data["records"].values():
                if rec.get("status") == "sent" and rec.get("company_id"):
                    sent_companies[rec["company_id"]] = {
                        "company_name": rec.get("company_name", ""),
                        "domain": extract_domain(rec.get("email", "")),
                        "last_sent_utc": rec.get("sent_at_utc"),
                    }
            data["sent_companies"] = sent_companies
        return data

    def is_sent(self, email: str) -> bool:
        """Return True if this recipient email has already been sent successfully."""
        key = email.strip().lower()
        record = self._data["records"].get(key)
        return bool(record and record.get("status") == "sent")

    def is_company_sent(self, company_id: str, website: str = "") -> bool:
        """Return True if this company (by id or domain) was already contacted."""
        if company_id in self._data["sent_companies"]:
            return True
        domain = extract_domain(website)
        if domain:
            for meta in self._data["sent_companies"].values():
                if meta.get("domain") == domain:
                    return True
        return False

    def sent_emails(self) -> set[str]:
        return {
            k for k, v in self._data["records"].items() if v.get("status") == "sent"
        }

    def sent_company_ids(self) -> set[str]:
        return set(self._data["sent_companies"].keys())

    def sent_domains(self) -> set[str]:
        domains = {
            str(v.get("domain", "")).lower()
            for v in self._data["sent_companies"].values()
            if v.get("domain")
        }
        return domains

    def mark_sent(
        self,
        *,
        company_id: str,
        company_name: str,
        website: str = "",
        contact_name: str,
        role_type: str,
        email: str,
        subject: str,
        personalization_source: str,
        message_id: str,
    ) -> None:
        """Record a successfully sent email and company, then persist immediately."""
        now_utc = datetime.now(timezone.utc)
        now_ist = now_utc.astimezone(IST)
        key = email.strip().lower()
        self._data["records"][key] = {
            "company_id": company_id,
            "company_name": company_name,
            "contact_name": contact_name,
            "role_type": role_type,
            "email": email.strip(),
            "subject": subject,
            "personalization_source": personalization_source,
            "message_id": message_id,
            "status": "sent",
            "sent_at_utc": now_utc.isoformat(),
            "sent_at_ist": now_ist.isoformat(),
        }
        domain = extract_domain(website) or extract_domain(email)
        self._data["sent_companies"][company_id] = {
            "company_name": company_name,
            "domain": domain,
            "last_sent_utc": now_utc.isoformat(),
        }
        self._data["last_updated_utc"] = now_utc.isoformat()
        self._save()

    def mark_failed(
        self,
        *,
        company_id: str,
        company_name: str,
        contact_name: str,
        role_type: str,
        email: str,
        error: str,
    ) -> None:
        """Record a failed attempt without blocking future retries."""
        now_utc = datetime.now(timezone.utc)
        key = email.strip().lower()
        existing = self._data["records"].get(key)
        if existing and existing.get("status") == "sent":
            return
        self._data["records"][key] = {
            "company_id": company_id,
            "company_name": company_name,
            "contact_name": contact_name,
            "role_type": role_type,
            "email": email.strip(),
            "status": "failed",
            "last_error": error,
            "last_attempt_utc": now_utc.isoformat(),
        }
        self._data["last_updated_utc"] = now_utc.isoformat()
        self._save()

    def sent_count(self) -> int:
        """Return total number of recipients with status == 'sent'."""
        return sum(1 for r in self._data["records"].values() if r.get("status") == "sent")

    def sent_companies_count(self) -> int:
        """Return total number of distinct companies contacted."""
        return len(self._data["sent_companies"])

    def companies_sent_on_ist_date(self, ist_date: date) -> int:
        """Return number of distinct companies with at least one sent email on `ist_date` (IST)."""
        companies_today: set[str] = set()
        for rec in self._data["records"].values():
            if rec.get("status") != "sent" or not rec.get("company_id"):
                continue
            ts_raw = rec.get("sent_at_ist") or rec.get("sent_at_utc")
            if not ts_raw:
                continue
            try:
                parsed = datetime.fromisoformat(str(ts_raw))
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            if parsed.astimezone(IST).date() == ist_date:
                companies_today.add(str(rec["company_id"]))
        return len(companies_today)

    def emails_sent_on_ist_date(self, ist_date: date) -> int:
        """Return number of individual emails sent on `ist_date` (IST)."""
        count = 0
        for rec in self._data["records"].values():
            if rec.get("status") != "sent":
                continue
            ts_raw = rec.get("sent_at_ist") or rec.get("sent_at_utc")
            if not ts_raw:
                continue
            try:
                parsed = datetime.fromisoformat(str(ts_raw))
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            if parsed.astimezone(IST).date() == ist_date:
                count += 1
        return count

    def _save(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.log_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(self._data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        tmp_path.replace(self.log_path)
