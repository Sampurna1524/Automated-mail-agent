"""Data models, config loaders, and validation helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
UNRESOLVED_PLACEHOLDER_RE = re.compile(r"(\{[a-zA-Z0-9_]+\}|\[(?:Your|Company|Role|Name|Insert)[^\]]*\])")

VALID_ROLE_TYPES = {"hr", "hiring_manager", "team_manager"}
TEAM_KEYWORDS = ("team", "careers", "hr", "talent", "people", "hiring", "intake", "operations", "support")


@dataclass(frozen=True)
class Contact:
    """Represents a single verified outreach recipient at a target company."""

    name: str
    title: str
    role_type: str
    email: str
    source: str


@dataclass(frozen=True)
class Company:
    """Represents a target company and its outreach contacts."""

    id: str
    company: str
    location: str
    work_mode: str
    website: str
    focus_area: str
    target_roles: list[str]
    why_sampurna_fits: str
    contacts: list[Contact]


@dataclass(frozen=True)
class DraftEmail:
    """Represents a rendered, validated email ready to send."""

    subject: str
    body: str
    source: str  # "curated_draft", "gemini", or "groq"


def load_json(path: Path) -> dict[str, Any]:
    """Load and parse a UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_companies(path: Path) -> list[Company]:
    """Load and validate target companies and contacts from JSON."""
    raw = load_json(path)
    companies: list[Company] = []
    for entry in raw.get("companies", []):
        contacts: list[Contact] = []
        for c in entry.get("contacts", []):
            role_type = c["role_type"].strip()
            if role_type not in VALID_ROLE_TYPES:
                raise ValueError(f"Invalid role_type '{role_type}' for {entry['id']}")
            email = c["email"].strip()
            if not EMAIL_RE.match(email):
                raise ValueError(f"Invalid email '{email}' for {entry['id']}")
            contacts.append(
                Contact(
                    name=c["name"].strip(),
                    title=c["title"].strip(),
                    role_type=role_type,
                    email=email,
                    source=c.get("source", "").strip(),
                )
            )
        companies.append(
            Company(
                id=entry["id"].strip(),
                company=entry["company"].strip(),
                location=entry["location"].strip(),
                work_mode=entry["work_mode"].strip(),
                website=entry["website"].strip(),
                focus_area=entry["focus_area"].strip(),
                target_roles=[r.strip() for r in entry.get("target_roles", [])],
                why_sampurna_fits=entry["why_sampurna_fits"].strip(),
                contacts=contacts,
            )
        )
    return companies


def derive_recipient_greeting(contact_name: str) -> str:
    """Return a natural greeting name without awkward titles or team suffixes."""
    cleaned = contact_name.strip()
    lower = cleaned.lower()
    if any(kw in lower for kw in TEAM_KEYWORDS):
        return cleaned
    parts = cleaned.split()
    if parts and parts[0].rstrip(".") in {"Dr", "Mr", "Ms", "Mrs", "Prof"} and len(parts) >= 2:
        return f"{parts[0]} {parts[1]}"
    return parts[0] if parts else "Team"


def render_draft_text(text: str, contact: Contact, company: Company) -> str:
    """Resolve supported greeting placeholders in a draft string."""
    greeting = derive_recipient_greeting(contact.name)
    return (
        text.replace("{recipient_greeting}", greeting)
        .replace("{recipient_name}", contact.name)
        .replace("{company_name}", company.company)
    )


def validate_email_content(subject: str, body: str) -> None:
    """Ensure subject and body are non-empty and free of unresolved template placeholders."""
    if not subject.strip():
        raise ValueError("Email subject cannot be empty.")
    if not body.strip():
        raise ValueError("Email body cannot be empty.")
    for field_name, content in (("subject", subject), ("body", body)):
        match = UNRESOLVED_PLACEHOLDER_RE.search(content)
        if match:
            raise ValueError(f"Unresolved placeholder '{match.group(0)}' found in {field_name}.")
