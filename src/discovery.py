"""Daily multi-source safe web discovery for AI/ML companies and HR/Manager contacts."""

from __future__ import annotations

import html
import json
import os
import random
import re
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .models import EMAIL_RE, Company, Contact

USER_AGENT = "Mozilla/5.0 (compatible; SampurnaOutreachAgent/1.0; +https://github.com/Sampurna1524)"

RAW_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b")
URL_RE = re.compile(r"https?://[^\s<>\"')]+")

BLOCKED_LOCAL_PARTS = {
    "noreply",
    "no-reply",
    "donotreply",
    "do-not-reply",
    "mailer-daemon",
    "postmaster",
    "abuse",
    "security",
    "privacy",
    "legal",
    "dmca",
    "compliance",
    "billing",
    "invoices",
    "accounts",
    "press",
    "media",
    "pr",
    "support",
    "help",
    "helpdesk",
    "feedback",
    "sales",
    "marketing",
    "newsletter",
    "unsubscribe",
    "webmaster",
    "admin",
    "root",
    "test",
    "example",
}

BLOCKED_DOMAINS = {
    "example.com",
    "example.org",
    "test.com",
    "sentry.io",
    "wixpress.com",
    "squarespace.com",
    "cloudflare.com",
    "googletagmanager.com",
    "w3.org",
    "schema.org",
    "github.com",
    "users.noreply.github.com",
    "linkedin.com",
    "twitter.com",
    "x.com",
    "facebook.com",
    "instagram.com",
    "youtube.com",
    "ycombinator.com",
}

IMAGE_OR_ASSET_TLDS = {"png", "jpg", "jpeg", "gif", "svg", "webp", "css", "js", "woff", "woff2"}

AI_RELEVANCE_KEYWORDS = (
    "ai",
    "artificial intelligence",
    "machine learning",
    "ml",
    "deep learning",
    "llm",
    "rag",
    "genai",
    "generative",
    "nlp",
    "computer vision",
    "opencv",
    "yolo",
    "pytorch",
    "tensorflow",
    "data science",
    "robotics",
    "agent",
    "python",
    "analytics",
    "software engineer",
    "full stack",
    "full-stack",
    "backend",
    "java",
    "spring boot",
    "fastapi",
    "flask",
    "sql",
    "cloud",
    "data engineer",
    "it services",
    "enterprise software",
)

LOCATION_MATCH_KEYWORDS = (
    "remote",
    "anywhere",
    "worldwide",
    "global",
    "india",
    "mumbai",
    "pune",
    "noida",
    "delhi ncr",
    "ncr",
    "thane",
    "maharashtra",
    "apac",
    "async",
)

HR_PREFIXES = ("hr", "careers", "career", "jobs", "job", "talent", "people", "recruiting", "recruitment", "hiring", "join")
MANAGER_KEYWORDS = ("cto", "chief", "head of", "vp ", "director", "engineering manager", "ai lead", "ml lead", "team lead", "lead", "manager")
FOUNDER_KEYWORDS = ("founder", "co-founder", "ceo", "hiring manager")


class _PageTextAndLinksParser(HTMLParser):
    """Lightweight HTML parser extracting visible text, title, meta description, mailto & links."""

    def __init__(self) -> None:
        super().__init__()
        self.in_title = False
        self.skip_depth = 0
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.meta_description = ""
        self.mailtos: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t in {"script", "style", "noscript", "svg"}:
            self.skip_depth += 1
        elif t == "title":
            self.in_title = True
        elif t == "meta" and attr_map.get("name", "").lower() in {"description", "og:description"}:
            if not self.meta_description and attr_map.get("content"):
                self.meta_description = attr_map["content"].strip()
        elif t == "a":
            href = attr_map.get("href", "").strip()
            if href.lower().startswith("mailto:"):
                addr = href[7:].split("?")[0].strip()
                if addr:
                    self.mailtos.append(addr)
            elif href:
                self.links.append(href)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript", "svg"} and self.skip_depth > 0:
            self.skip_depth -= 1
        elif t == "title":
            self.in_title = False

    def handle_data(self, data: str) -> None:
        if self.skip_depth > 0:
            return
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if self.in_title:
            self.title_parts.append(cleaned)
        else:
            self.text_parts.append(cleaned)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "company"


def extract_domain(url: str) -> str:
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url if "://" in url else f"https://{url}")
    host = parsed.netloc.lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    return host


def is_valid_outreach_email(email: str) -> bool:
    """Filter out invalid, noreply, asset-like, and non-hiring utility addresses."""
    addr = email.strip().lower()
    if not EMAIL_RE.match(addr):
        return False
    local, domain = addr.split("@", 1)
    tld = domain.rsplit(".", 1)[-1]
    if tld in IMAGE_OR_ASSET_TLDS:
        return False
    if domain in BLOCKED_DOMAINS:
        return False
    if local in BLOCKED_LOCAL_PARTS or any(local.startswith(f"{b}+") or local.startswith(f"{b}.") for b in ("noreply", "no-reply")):
        return False
    return True


def _infer_work_mode(location_text: str, default: str = "remote_global") -> str:
    """Infer standardized work_mode from free-form location or posting text."""
    lower = location_text.lower()
    if "mumbai" in lower or "thane" in lower:
        return "onsite_mumbai"
    if "pune" in lower:
        return "onsite_pune"
    if "noida" in lower or "delhi ncr" in lower:
        return "onsite_noida"
    return default


def _infer_location_label(location_text: str, default: str = "Remote (Global / India)") -> str:
    """Return a clean human-readable location summary when detected in text."""
    lower = location_text.lower()
    matched = [
        label
        for token, label in (
            ("mumbai", "Mumbai"),
            ("pune", "Pune"),
            ("noida", "Noida"),
            ("delhi ncr", "Delhi NCR"),
        )
        if token in lower
    ]
    return " / ".join(matched) if matched else default


def classify_role_type(email: str, context_hint: str = "") -> tuple[str, str]:
    """Classify an email into (role_type, human_title)."""
    local = email.split("@", 1)[0].lower()
    hint = context_hint.lower()

    if local in HR_PREFIXES or any(local.startswith(p) for p in ("hr.", "hr_", "talent", "recruit", "careers", "jobs", "people")):
        return "hr", "Talent Acquisition / HR"
    if any(k in hint for k in ("hr ", "human resources", "recruiter", "talent", "people ops")):
        return "hr", "Talent Acquisition / HR"
    if any(k in hint for k in MANAGER_KEYWORDS):
        return "team_manager", "Engineering / AI Team Manager"
    if any(k in hint for k in FOUNDER_KEYWORDS) or local in {"founders", "team", "hello", "contact", "info"}:
        return "hiring_manager", "Hiring Manager / Leadership"
    return "hiring_manager", "Hiring / Engineering Contact"


def _http_get_text(url: str, headers: dict[str, str] | None = None, timeout: int = 8) -> str:
    req_headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/json;q=0.9,*/*;q=0.8"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(512_000)
        return raw.decode("utf-8", errors="ignore")


def _http_get_json(url: str, headers: dict[str, str] | None = None, timeout: int = 10) -> Any:
    return json.loads(_http_get_text(url, headers=headers, timeout=timeout))


def _crawl_company_site(website: str) -> tuple[str, list[Contact]]:
    """Safely inspect homepage + /careers /jobs /about /team /contact for public emails and context."""
    domain = extract_domain(website)
    if not domain or domain in BLOCKED_DOMAINS:
        return "", []

    base_url = f"https://{domain}"
    candidate_paths = ["", "/careers", "/jobs", "/about", "/team", "/contact"]
    found_emails: dict[str, str] = {}
    descriptions: list[str] = []
    visited: set[str] = set()

    for path in candidate_paths:
        url = f"{base_url}{path}"
        if url in visited:
            continue
        visited.add(url)
        try:
            body = _http_get_text(url, timeout=6)
        except Exception:
            continue

        parser = _PageTextAndLinksParser()
        try:
            parser.feed(body)
        except Exception:
            pass

        if parser.meta_description:
            descriptions.append(parser.meta_description)
        elif parser.title_parts:
            descriptions.append(" ".join(parser.title_parts))

        visible_text = " ".join(parser.text_parts)
        for addr in parser.mailtos + RAW_EMAIL_RE.findall(visible_text):
            clean_addr = addr.strip().rstrip(".,;:")
            if not is_valid_outreach_email(clean_addr):
                continue
            # Prefer emails on the company's own domain when crawling their site
            if extract_domain(clean_addr) != domain and clean_addr.split("@")[0].lower() not in HR_PREFIXES:
                continue
            if clean_addr.lower() not in found_emails:
                idx = visible_text.lower().find(clean_addr.lower())
                snippet = visible_text[max(0, idx - 80) : idx + 80] if idx >= 0 else path
                found_emails[clean_addr.lower()] = snippet

        if len(found_emails) >= 4:
            break

    contacts: list[Contact] = []
    for email_lower, hint in list(found_emails.items())[:4]:
        role_type, title = classify_role_type(email_lower, hint)
        local = email_lower.split("@", 1)[0]
        name_guess = local.replace(".", " ").replace("_", " ").title() if local not in HR_PREFIXES else f"{domain} Hiring Team"
        contacts.append(
            Contact(
                name=name_guess,
                title=title,
                role_type=role_type,
                email=email_lower,
                source=f"company website ({base_url})",
            )
        )

    summary = descriptions[0][:300] if descriptions else ""
    return summary, contacts


def discover_from_hackernews(limit_threads: int = 3, max_companies: int = 25) -> list[Company]:
    """Fetch recent HN 'Who is hiring?' comments containing direct emails + AI/Remote/India fit."""
    discovered: list[Company] = []
    try:
        stories = _http_get_json(
            "https://hn.algolia.com/api/v1/search_by_date?query=Ask%20HN%3A%20Who%20is%20hiring&tags=story&hitsPerPage=6"
        )
    except Exception as exc:
        print(f"[discovery:hn] failed to fetch stories: {exc}")
        return []

    story_ids = [
        str(h["objectID"])
        for h in stories.get("hits", [])
        if "who is hiring" in str(h.get("title", "")).lower()
    ][:limit_threads]

    seen_domains: set[str] = set()
    for sid in story_ids:
        try:
            res = _http_get_json(
                f"https://hn.algolia.com/api/v1/search_by_date?tags=comment,story_{sid}&hitsPerPage=150"
            )
        except Exception:
            continue

        for hit in res.get("hits", []):
            raw_html = hit.get("comment_text") or ""
            text = html.unescape(re.sub(r"<[^>]+>", " ", raw_html))
            text = " ".join(text.split())
            lower = text.lower()
            if not any(k in lower for k in AI_RELEVANCE_KEYWORDS):
                continue
            if not any(loc in lower for loc in LOCATION_MATCH_KEYWORDS):
                continue
            if any(ex in lower for ex in ("us only", "us-only", "usa only", "uk only", "eu only")) and not any(
                ok in lower for ok in ("india", "mumbai", "pune", "noida", "worldwide", "anywhere")
            ):
                continue

            emails = [e for e in RAW_EMAIL_RE.findall(text) if is_valid_outreach_email(e)]
            if not emails:
                continue

            urls = URL_RE.findall(text)
            website = urls[0] if urls else f"https://{emails[0].split('@', 1)[1]}"
            domain = extract_domain(website) or extract_domain(emails[0])
            if not domain or domain in seen_domains or domain in BLOCKED_DOMAINS:
                continue
            seen_domains.add(domain)

            first_chunk = text.split("|")[0].strip()
            company_name = first_chunk[:60] if 2 <= len(first_chunk) <= 60 else domain.split(".")[0].title()
            work_mode = _infer_work_mode(lower, default="remote_global")

            contacts: list[Contact] = []
            for email_addr in emails[:4]:
                role_type, title = classify_role_type(email_addr, text[:350])
                contacts.append(
                    Contact(
                        name=f"{company_name} Hiring Team" if role_type == "hr" else f"{company_name} Team Lead",
                        title=title,
                        role_type=role_type,
                        email=email_addr,
                        source=f"HN Who is Hiring (story {sid})",
                    )
                )

            discovered.append(
                Company(
                    id=slugify(company_name),
                    company=company_name,
                    location=_infer_location_label(lower, default="Remote (Global / India)"),
                    work_mode=work_mode,
                    website=website,
                    focus_area=text[:240],
                    target_roles=["AI/ML Engineer", "Software Engineer", "Python Engineer", "Data Scientist"],
                    why_sampurna_fits="Posted active AI/ML/Software engineering hiring with direct contact on Hacker News.",
                    contacts=contacts,
                )
            )
            if len(discovered) >= max_companies:
                return discovered

    return discovered


def discover_from_yc_oss(max_companies: int = 20) -> list[Company]:
    """Sample hiring AI/ML/Data YC companies and extract verified emails from their public websites."""
    try:
        rows = _http_get_json("https://yc-oss.github.io/api/companies/hiring.json", timeout=15)
    except Exception as exc:
        print(f"[discovery:yc] failed to fetch yc-oss hiring list: {exc}")
        return []

    candidates = []
    for row in rows:
        blob = " ".join(
            [
                str(row.get("one_liner", "")),
                str(row.get("long_description", "")),
                " ".join(row.get("tags", []) or []),
                str(row.get("industry", "")),
                str(row.get("subindustry", "")),
            ]
        ).lower()
        loc = str(row.get("all_locations", "")).lower()
        if not any(
            k in blob
            for k in (
                "ai",
                "machine learning",
                "llm",
                "computer vision",
                "data",
                "robotics",
                "nlp",
                "software",
                "python",
                "backend",
                "enterprise",
            )
        ):
            continue
        if not any(k in loc for k in ("remote", "india", "mumbai", "pune", "noida", "delhi", "worldwide")) and not row.get("isHiring"):
            continue
        if row.get("website"):
            candidates.append(row)

    random.shuffle(candidates)
    discovered: list[Company] = []
    for row in candidates[: max_companies * 3]:
        website = str(row["website"]).strip()
        summary, contacts = _crawl_company_site(website)
        if not contacts:
            continue
        name = str(row.get("name", "")).strip() or extract_domain(website)
        one_liner = str(row.get("one_liner", "")).strip() or summary or "AI & software company"
        all_loc = str(row.get("all_locations", "")).strip() or "Remote"
        work_mode = _infer_work_mode(all_loc, default="remote_global")

        discovered.append(
            Company(
                id=slugify(name),
                company=name,
                location=all_loc,
                work_mode=work_mode,
                website=website,
                focus_area=one_liner[:240],
                target_roles=["AI/ML Engineer", "Python Engineer", "Applied AI Engineer"],
                why_sampurna_fits=f"Strong overlap with Sampurna's production RAG/LLM, Computer Vision (YOLOv8/OpenCV), and Python engineering at Selec Controls & Roboserv4i ({one_liner[:120]}).",
                contacts=contacts,
            )
        )
        if len(discovered) >= max_companies:
            break
    return discovered


def discover_from_github(max_companies: int = 15) -> list[Company]:
    """Find active AI/ML GitHub organizations (Mumbai, Pune, India, Remote) with public contact emails."""
    token = os.getenv("GITHUB_TOKEN", "").strip()
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    queries = [
        "location:Mumbai ai OR machine-learning OR llm OR python",
        "location:Pune ai OR machine-learning OR robotics OR python",
        "location:Noida ai OR ml OR python OR software OR data",
        "location:India ai OR machine-learning OR software OR data",
        "type:org ai OR llm OR rag OR computer-vision",
    ]
    discovered: list[Company] = []
    seen_logins: set[str] = set()

    for q in queries:
        encoded = urllib.parse.quote(q)
        try:
            res = _http_get_json(f"https://api.github.com/search/users?q={encoded}&per_page=15", headers=headers)
        except Exception as exc:
            print(f"[discovery:github] query error: {exc}")
            continue

        for item in res.get("items", []):
            login = item.get("login", "")
            if not login or login in seen_logins:
                continue
            seen_logins.add(login)
            try:
                org = _http_get_json(f"https://api.github.com/users/{login}", headers=headers)
            except Exception:
                continue

            blog = (org.get("blog") or "").strip()
            org_email = (org.get("email") or "").strip()
            bio = (org.get("bio") or "").strip()
            loc = (org.get("location") or "Remote / India").strip()
            name = (org.get("name") or login).strip()

            contacts: list[Contact] = []
            if org_email and is_valid_outreach_email(org_email):
                role_type, title = classify_role_type(org_email, bio)
                contacts.append(
                    Contact(
                        name=name,
                        title=title,
                        role_type=role_type,
                        email=org_email.lower(),
                        source=f"GitHub org profile ({login})",
                    )
                )

            summary = bio
            if blog and extract_domain(blog):
                site_summary, site_contacts = _crawl_company_site(blog)
                if not summary:
                    summary = site_summary
                existing = {c.email for c in contacts}
                for c in site_contacts:
                    if c.email not in existing:
                        contacts.append(c)
                        existing.add(c.email)

            if not contacts:
                continue

            work_mode = _infer_work_mode(loc, default="remote_india")
            discovered.append(
                Company(
                    id=slugify(name),
                    company=name,
                    location=loc,
                    work_mode=work_mode,
                    website=blog or f"https://github.com/{login}",
                    focus_area=(summary or f"AI/ML & software engineering organization ({login})")[:240],
                    target_roles=["AI/ML Engineer", "Software Engineer", "Python Engineer"],
                    why_sampurna_fits="Active engineering team on GitHub aligned with Sampurna's Python, Java, RAG, and Computer Vision stack.",
                    contacts=contacts[:4],
                )
            )
            if len(discovered) >= max_companies:
                return discovered

    return discovered


def discover_with_gemini_search(
    *,
    gemini_api_key: str,
    exclude_domains: set[str],
    needed: int,
) -> list[Company]:
    """Use Gemini 2.5 Flash Google Search Grounding to find additional companies + HR/Manager emails."""
    if not gemini_api_key or needed <= 0:
        return []

    prompt = (
        f"Find {min(needed + 5, 25)} real AI/ML startups, MNCs (multinational tech companies), and IT services / product companies "
        "hiring in AI, Machine Learning, Data Science, Computer Vision, Software Engineering, Python, Java/Full-Stack, or Cloud/Data "
        "that are EITHER in Mumbai, Pune, or Noida / Delhi NCR (onsite/hybrid) OR Remote (Global / India), and are NOT in this excluded domain list: "
        f"{sorted(exclude_domains)[:120]}.\n"
        "For EACH company, use Google Search to find 3 to 4 real, publicly published email addresses from safe webpages "
        "(company career/team/contact pages, GitHub, YC/HN posts, conference pages, or public LinkedIn snippets) across:\n"
        "- HR / Talent Acquisition / Campus & Early-Career Recruiting (`hr`)\n"
        "- Hiring Manager / Engineering Director / Founder (`hiring_manager`)\n"
        "- Relevant AI/ML/Data/Software Engineering Team Managers (`team_manager`)\n"
        "STRICT RULES:\n"
        "1. NEVER guess or invent an email address. Only return emails you actually observed in search results.\n"
        "2. Return ONLY a JSON object: {\"companies\": [{\"company\": str, \"location\": str, \"work_mode\": \"onsite_mumbai\"|\"onsite_pune\"|\"onsite_noida\"|\"remote_india\"|\"remote_global\", \"website\": str, \"focus_area\": str, \"contacts\": [{\"name\": str, \"title\": str, \"role_type\": \"hr\"|\"hiring_manager\"|\"team_manager\", \"email\": str, \"source\": str}]}]}.\n"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.2},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        if text.startswith("```"):
            lines = text.splitlines()[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        parsed = json.loads(text)
    except Exception as exc:
        print(f"[discovery:gemini_search] failed: {exc}")
        return []

    results: list[Company] = []
    for item in parsed.get("companies", []):
        website = str(item.get("website", "")).strip()
        domain = extract_domain(website)
        if domain in exclude_domains:
            continue
        valid_contacts: list[Contact] = []
        for c in item.get("contacts", []):
            email_addr = str(c.get("email", "")).strip().lower()
            if not is_valid_outreach_email(email_addr):
                continue
            role_type = str(c.get("role_type", "hiring_manager")).strip()
            if role_type not in {"hr", "hiring_manager", "team_manager"}:
                role_type = "hiring_manager"
            valid_contacts.append(
                Contact(
                    name=str(c.get("name", "")).strip() or "Hiring Contact",
                    title=str(c.get("title", "")).strip() or "Team / Hiring",
                    role_type=role_type,
                    email=email_addr,
                    source=str(c.get("source", "Gemini web search")).strip(),
                )
            )
        if not valid_contacts:
            continue
        cname = str(item.get("company", "")).strip()
        if not cname:
            continue
        results.append(
            Company(
                id=slugify(cname),
                company=cname,
                location=str(item.get("location", "Remote")).strip(),
                work_mode=str(item.get("work_mode", "remote_global")).strip(),
                website=website,
                focus_area=str(item.get("focus_area", "AI/ML Engineering")).strip()[:240],
                target_roles=["AI/ML Engineer", "Data Scientist", "Python Engineer"],
                why_sampurna_fits="Discovered active AI/ML company matching Sampurna's RAG/LLM, Computer Vision, and Python background.",
                contacts=valid_contacts[:4],
            )
        )
    return results


def load_discovered_cache(cache_path: Path) -> list[Company]:
    if not cache_path.exists():
        return []
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    companies: list[Company] = []
    for entry in raw.get("companies", []):
        contacts = [Contact(**c) for c in entry.get("contacts", []) if is_valid_outreach_email(c.get("email", ""))]
        if not contacts:
            continue
        companies.append(
            Company(
                id=entry["id"],
                company=entry["company"],
                location=entry["location"],
                work_mode=entry["work_mode"],
                website=entry["website"],
                focus_area=entry["focus_area"],
                target_roles=entry.get("target_roles", []),
                why_sampurna_fits=entry["why_sampurna_fits"],
                contacts=contacts,
            )
        )
    return companies


def save_discovered_cache(cache_path: Path, companies: list[Company]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "companies": [
            {
                "id": c.id,
                "company": c.company,
                "location": c.location,
                "work_mode": c.work_mode,
                "website": c.website,
                "focus_area": c.focus_area,
                "target_roles": c.target_roles,
                "why_sampurna_fits": c.why_sampurna_fits,
                "contacts": [
                    {
                        "name": ct.name,
                        "title": ct.title,
                        "role_type": ct.role_type,
                        "email": ct.email,
                        "source": ct.source,
                    }
                    for ct in c.contacts
                ],
            }
            for c in companies
        ]
    }
    tmp = cache_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(cache_path)


def discover_new_companies(
    *,
    needed: int,
    already_known_ids: set[str],
    already_known_domains: set[str],
    already_sent_emails: set[str],
    cache_path: Path,
) -> list[Company]:
    """Gather at least `needed` new companies from cache + live safe web discovery sources."""
    if needed <= 0:
        return []

    collected: list[Company] = []
    seen_ids = set(already_known_ids)
    seen_domains = set(already_known_domains)
    seen_emails = {e.lower() for e in already_sent_emails}

    def accept(candidates: list[Company]) -> None:
        for comp in candidates:
            domain = extract_domain(comp.website)
            if comp.id in seen_ids or (domain and domain in seen_domains):
                continue
            fresh_contacts = [c for c in comp.contacts if c.email.lower() not in seen_emails]
            if not fresh_contacts:
                continue
            seen_ids.add(comp.id)
            if domain:
                seen_domains.add(domain)
            for c in fresh_contacts:
                seen_emails.add(c.email.lower())
            collected.append(
                Company(
                    id=comp.id,
                    company=comp.company,
                    location=comp.location,
                    work_mode=comp.work_mode,
                    website=comp.website,
                    focus_area=comp.focus_area,
                    target_roles=comp.target_roles,
                    why_sampurna_fits=comp.why_sampurna_fits,
                    contacts=fresh_contacts,
                )
            )

    # 1. Reuse any previously discovered, unsent companies from cache first
    cached = load_discovered_cache(cache_path)
    accept(cached)

    # 2. Live safe discovery if we still need more companies
    if len(collected) < needed:
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_key:
            accept(discover_with_gemini_search(gemini_api_key=gemini_key, exclude_domains=seen_domains, needed=needed - len(collected)))

    if len(collected) < needed:
        accept(discover_from_hackernews(limit_threads=3, max_companies=max(needed - len(collected) + 5, 15)))

    if len(collected) < needed:
        accept(discover_from_yc_oss(max_companies=max(needed - len(collected) + 5, 15)))

    if len(collected) < needed:
        accept(discover_from_github(max_companies=max(needed - len(collected) + 5, 15)))

    # Persist all unsent discovered companies so extras carry forward to tomorrow
    save_discovered_cache(cache_path, collected)
    return collected
