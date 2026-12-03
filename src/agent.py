"""Main CLI entrypoint for Sampurna Roy's daily 20-company job outreach agent."""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .discovery import (
    discover_new_companies,
    extract_domain,
    load_discovered_cache,
    save_discovered_cache,
)
from .llm_personalizer import build_dynamic_fallback_draft, refine_draft_with_llm
from .mailer import (
    AppsScriptMailer,
    DailySendLimitExceededError,
    GmailMailer,
    build_email_message,
    validate_resume_pdf,
)
from .models import (
    Company,
    Contact,
    DraftEmail,
    load_companies,
    load_json,
    render_draft_text,
    validate_email_content,
)
from .tracker import SentTracker

IST = timezone(timedelta(hours=5, minutes=30))
ROLE_PRIORITY = ("hr", "hiring_manager", "team_manager")


def resolve_draft(
    *,
    profile: dict[str, Any],
    drafts_map: dict[str, Any],
    company: Company,
    contact: Contact,
) -> DraftEmail:
    """Resolve a curated draft if available, or build a dynamic domain/role-tailored draft."""
    company_drafts = drafts_map.get(company.id)
    if isinstance(company_drafts, dict):
        raw_draft = company_drafts.get(contact.role_type)
        if raw_draft is None:
            for fallback_role in ROLE_PRIORITY:
                if fallback_role in company_drafts:
                    raw_draft = company_drafts[fallback_role]
                    break
        if raw_draft is not None:
            subject = render_draft_text(raw_draft["subject"], contact, company)
            body = render_draft_text(raw_draft["body"], contact, company)
            validate_email_content(subject, body)
            return DraftEmail(subject=subject, body=body, source="curated_draft")

    return build_dynamic_fallback_draft(profile=profile, company=company, contact=contact)


def adapt_draft_for_deliverability(
    draft: DraftEmail,
    *,
    attach_resume: bool,
    resume_url: str = "",
    portfolio_url: str = "",
    plain_links: bool = False,
) -> DraftEmail:
    """Optionally swap PDF-attachment wording for resume/portfolio links and format links."""
    body = draft.body
    clean_resume = resume_url.strip()
    clean_portfolio = portfolio_url.strip()

    if not attach_resume:
        if clean_resume and clean_portfolio and clean_portfolio not in body:
            replacement_sentence = (
                f"You can view my resume at {clean_resume} and my project portfolio at {clean_portfolio}."
            )
            and_replacement = (
                f"and you can view my resume at {clean_resume} and my project portfolio at {clean_portfolio}."
            )
        elif clean_resume:
            replacement_sentence = f"You can view my resume at {clean_resume}."
            and_replacement = f"and you can view my resume at {clean_resume}."
        elif clean_portfolio and clean_portfolio not in body:
            replacement_sentence = (
                f"I would be glad to share my resume upon reply, and you can view my portfolio at {clean_portfolio}."
            )
            and_replacement = (
                f"and would be glad to share my resume upon reply (portfolio: {clean_portfolio})."
            )
        else:
            replacement_sentence = "I would be glad to share my resume upon reply."
            and_replacement = "and would be glad to share my resume upon reply."

        body = re.sub(
            r"and have attached my resume for your (?:review|consideration)\.",
            and_replacement,
            body,
            flags=re.IGNORECASE,
        )
        body = re.sub(
            r"Please find my resume attached(?:\s+for your (?:review|consideration))?\.",
            replacement_sentence,
            body,
            flags=re.IGNORECASE,
        )
        if "attached" in body.lower():
            body = re.sub(r"\battached\b", "available on request", body, flags=re.IGNORECASE)
    elif clean_portfolio and clean_portfolio not in body and "LinkedIn:" in body:
        body = body.replace("LinkedIn:", f"Portfolio: {clean_portfolio} | LinkedIn:", 1)

    if plain_links:
        body = body.replace("https://", "").replace("http://", "")

    if body == draft.body:
        return draft
    validate_email_content(draft.subject, body)
    return DraftEmail(subject=draft.subject, body=body, source=draft.source)


def write_preview_file(
    preview_dir: Path,
    *,
    index: int,
    company: Company,
    contact: Contact,
    draft: DraftEmail,
    resume_attached: bool,
) -> Path:
    """Write a dry-run preview file to inspect subject, body, and metadata."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    safe_email = contact.email.replace("@", "_at_").replace("/", "_")
    out_path = preview_dir / f"{index:02d}_{company.id}_{contact.role_type}_{safe_email}.txt"
    content = (
        f"Company:   {company.company} ({company.location} | {company.work_mode})\n"
        f"Website:   {company.website}\n"
        f"Recipient: {contact.name} <{contact.email}> [{contact.role_type} — {contact.title}]\n"
        f"Source:    {draft.source}\n"
        f"Resume:    {'ATTACHED' if resume_attached else 'MISSING (dry-run preview only)'}\n"
        f"Subject:   {draft.subject}\n"
        f"{'-' * 72}\n"
        f"{draft.body}\n"
    )
    out_path.write_text(content, encoding="utf-8")
    return out_path


def write_github_summary(summary_lines: list[str]) -> None:
    """Append Markdown run summary to GITHUB_STEP_SUMMARY when running in GitHub Actions."""
    summary_file = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_file:
        return
    with Path(summary_file).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(summary_lines) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Daily tailored outreach agent (20+ companies/day).")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--dry-run", action="store_true", help="Render and preview emails without sending.")
    parser.add_argument(
        "--refresh-with-llm",
        action="store_true",
        help="Polish curated drafts using Gemini -> Groq failover (discovered companies always try LLM when keys exist).",
    )
    parser.add_argument("--target-companies", type=int, default=20, help="Minimum/target number of new companies per day.")
    parser.add_argument(
        "--batch-companies",
        type=int,
        default=0,
        help="Max distinct companies to email in this single run (0 = full remaining target_companies).",
    )
    parser.add_argument(
        "--once-per-day",
        action="store_true",
        help="Cap live runs at target-companies distinct companies per IST day (prevents duplicate sends across backup cron slots).",
    )
    parser.add_argument("--max-contacts-per-company", type=int, default=4, help="Max contacts to email per company.")
    parser.add_argument("--no-discover", action="store_true", help="Disable live web discovery (use config/companies.json only).")
    parser.add_argument("--company", type=str, default="", help="Filter to a single company id or substring.")
    parser.add_argument("--role-type", type=str, default="", help="Filter by hr, hiring_manager, or team_manager.")
    parser.add_argument("--limit", type=int, default=0, help="Max individual emails to send in this run (0 = no cap).")
    parser.add_argument("--delay-min", type=float, default=4.0, help="Min seconds between SMTP sends.")
    parser.add_argument("--delay-max", type=float, default=8.0, help="Max seconds between SMTP sends.")
    parser.add_argument(
        "--no-attach-resume",
        action="store_true",
        help="Send text-only cold emails without PDF attachment to avoid Gmail spam blocking.",
    )
    parser.add_argument(
        "--resume-url",
        type=str,
        default="",
        help="Optional resume URL included when --no-attach-resume is enabled.",
    )
    parser.add_argument(
        "--plain-links",
        action="store_true",
        help="Strip https:// schemes in body/signature to avoid link-based spam filters.",
    )
    parser.add_argument(
        "--test-recipient",
        type=str,
        default="",
        help="Send a single test email to this address using a sample draft without updating sent_log.",
    )
    parser.add_argument("--allow-missing-resume-dry-run", action="store_true", help="Allow dry-run if PDF not placed yet.")
    return parser.parse_args(argv)


def _select_daily_companies(
    *,
    curated: list[Company],
    tracker: SentTracker,
    target_companies: int,
    allow_discover: bool,
    cache_path: Path,
    company_filter: str,
) -> list[Company]:
    """Select up to `target_companies` unsent companies, discovering new ones if curated pool is short."""
    selected: list[Company] = []
    known_ids = tracker.sent_company_ids()
    known_domains = tracker.sent_domains()
    sent_emails = tracker.sent_emails()

    for comp in curated:
        if company_filter and company_filter not in comp.id.lower() and company_filter not in comp.company.lower():
            continue
        if tracker.is_company_sent(comp.id, comp.website):
            continue
        fresh_contacts = [c for c in comp.contacts if not tracker.is_sent(c.email)]
        if not fresh_contacts:
            continue
        selected.append(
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
        known_ids.add(comp.id)
        dom = extract_domain(comp.website)
        if dom:
            known_domains.add(dom)

    if not company_filter and allow_discover and len(selected) < target_companies:
        needed = target_companies - len(selected)
        print(f"[info] Curated unsent companies: {len(selected)}/{target_companies}. Discovering {needed}+ new companies...")
        discovered = discover_new_companies(
            needed=needed,
            already_known_ids=known_ids,
            already_known_domains=known_domains,
            already_sent_emails=sent_emails,
            cache_path=cache_path,
        )
        selected.extend(discovered)

    if not company_filter and target_companies > 0:
        return selected[:target_companies]
    return selected


def run_agent(args: argparse.Namespace) -> int:
    root: Path = args.root
    profile = load_json(root / "config" / "profile.json")
    curated_companies = load_companies(root / "config" / "companies.json")
    drafts_map = load_json(root / "drafts" / "tailored_emails.json")
    tracker = SentTracker(root / "data" / "sent_log.json")
    cache_path = root / "data" / "discovered_companies.json"

    sender_name = profile["full_name"]
    sender_email = (
        os.getenv("SMTP_FROM", "").strip()
        or os.getenv("GMAIL_ADDRESS", "").strip()
        or profile["sender_email"]
    )
    resume_path = root / profile.get("resume_path", "assets/Sampurna_Roy_Resume.pdf")
    attach_resume = not args.no_attach_resume
    resume_url = args.resume_url.strip() or os.getenv("RESUME_URL", "").strip() or str(profile.get("resume_url", "")).strip()
    portfolio_url = os.getenv("PORTFOLIO_URL", "").strip() or str(profile.get("portfolio", "")).strip()
    plain_links = args.plain_links

    resume_bytes: bytes | None = None
    if attach_resume:
        try:
            resume_bytes = validate_resume_pdf(resume_path)
        except FileNotFoundError as exc:
            if args.dry_run and args.allow_missing_resume_dry_run:
                print(f"[warn] {exc} Continuing in dry-run preview mode.")
            else:
                print(f"[error] {exc}", file=sys.stderr)
                return 2

    use_llm_for_curated = args.refresh_with_llm or os.getenv("USE_LLM_REFRESH", "").strip().lower() in {"1", "true", "yes"}
    company_filter = args.company.strip().lower()
    role_filter = args.role_type.strip().lower()
    test_recipient = args.test_recipient.strip()

    now_ist_dt = datetime.now(timezone.utc).astimezone(IST)
    now_ist = now_ist_dt.strftime("%Y-%m-%d %H:%M:%S IST")

    effective_target = args.target_companies
    effective_email_limit = args.limit
    sent_today = 0

    if test_recipient:
        sample_comp = next(
            (
                c
                for c in curated_companies
                if not company_filter or company_filter in c.id.lower() or company_filter in c.company.lower()
            ),
            curated_companies[0],
        )
        base_contact = sample_comp.contacts[0]
        queue = [
            (
                sample_comp,
                Contact(
                    name=base_contact.name,
                    title=base_contact.title,
                    role_type=base_contact.role_type,
                    email=test_recipient,
                    source="manual test",
                ),
            )
        ]
        effective_target = 1
    else:
        if args.once_per_day and not args.dry_run and not company_filter and args.target_companies > 0:
            sent_today = tracker.companies_sent_on_ist_date(now_ist_dt.date())
            emails_today = tracker.emails_sent_on_ist_date(now_ist_dt.date())
            remaining_today = args.target_companies - sent_today
            remaining_emails = (args.limit - emails_today) if args.limit > 0 else 0
            email_headroom_exhausted = (
                args.limit > 0
                and sent_today > 0
                and (emails_today + max(1, args.max_contacts_per_company) > args.limit)
            )
            if remaining_today <= 0 or email_headroom_exhausted:
                print(
                    f"[info] Daily target already reached for {now_ist_dt.date()} IST "
                    f"({sent_today}/{args.target_companies} companies, {emails_today} emails). Skipping scheduled run."
                )
                write_github_summary([
                    "## Daily Outreach Run Summary",
                    f"- **Time (IST):** {now_ist}",
                    f"- **Status:** Daily target already met today ({sent_today}/{args.target_companies} companies, {emails_today} emails); skipped.",
                    f"- **Cumulative Companies Contacted:** {tracker.sent_companies_count()}",
                    f"- **Cumulative Emails Sent:** {tracker.sent_count()}",
                ])
                return 0
            effective_target = remaining_today
            if args.limit > 0 and sent_today > 0:
                effective_email_limit = max(0, remaining_emails)

        if not company_filter and args.batch_companies > 0:
            effective_target = min(effective_target, args.batch_companies) if effective_target > 0 else args.batch_companies

        daily_companies = _select_daily_companies(
            curated=curated_companies,
            tracker=tracker,
            target_companies=effective_target,
            allow_discover=not args.no_discover,
            cache_path=cache_path,
            company_filter=company_filter,
        )

        company_batches: list[list[tuple[Company, Contact]]] = []
        total_queued = 0
        for comp in daily_companies:
            comp_contacts: list[tuple[Company, Contact]] = []
            for contact in comp.contacts:
                if role_filter and contact.role_type != role_filter:
                    continue
                if tracker.is_sent(contact.email):
                    continue
                comp_contacts.append((comp, contact))
                if args.max_contacts_per_company > 0 and len(comp_contacts) >= args.max_contacts_per_company:
                    break
            if not comp_contacts:
                continue
            # Keep whole companies together when an email cap applies (never split a company across days/waves)
            if (
                effective_email_limit > 0
                and (company_batches or (args.once_per_day and sent_today > 0))
                and total_queued + len(comp_contacts) > effective_email_limit
            ):
                break
            company_batches.append(comp_contacts)
            total_queued += len(comp_contacts)

        # Interleave round-robin across companies so contacts at the same domain aren't emailed back-to-back.
        queue: list[tuple[Company, Contact]] = []
        max_rounds = max((len(b) for b in company_batches), default=0)
        for round_idx in range(max_rounds):
            for batch in company_batches:
                if round_idx < len(batch):
                    queue.append(batch[round_idx])

        if effective_email_limit > 0 and len(queue) > effective_email_limit:
            queue = queue[:effective_email_limit]

    distinct_queued_companies = len({c.id for c, _ in queue})
    print(
        f"[info] Run started at {now_ist} | mode={'DRY-RUN' if args.dry_run else 'LIVE'} | "
        f"companies={distinct_queued_companies} (target={effective_target}) | emails={len(queue)}"
    )

    if not queue:
        print("[info] No unsent companies/contacts found for this run.")
        write_github_summary([
            "## Daily Outreach Run Summary",
            f"- **Time (IST):** {now_ist}",
            "- **Status:** No unsent companies/contacts queued.",
            f"- **Cumulative Companies Contacted:** {tracker.sent_companies_count()}",
            f"- **Cumulative Emails Sent:** {tracker.sent_count()}",
        ])
        return 0

    sent_this_run = 0
    failed_this_run = 0
    daily_limit_hit = False
    companies_reached: set[str] = set()
    preview_dir = root / "data" / "preview_outbox"
    summary_rows: list[str] = []

    def process_one(idx: int, comp: Company, contact: Contact, mailer: GmailMailer | AppsScriptMailer | None) -> bool:
        nonlocal sent_this_run, failed_this_run, daily_limit_hit
        base_draft = resolve_draft(profile=profile, drafts_map=drafts_map, company=comp, contact=contact)
        should_polish = use_llm_for_curated or base_draft.source == "dynamic_template"
        polished_draft = (
            refine_draft_with_llm(profile=profile, company=comp, contact=contact, base_draft=base_draft)
            if should_polish
            else base_draft
        )
        final_draft = adapt_draft_for_deliverability(
            polished_draft,
            attach_resume=attach_resume,
            resume_url=resume_url,
            portfolio_url=portfolio_url,
            plain_links=plain_links,
        )
        msg = build_email_message(
            sender_name=sender_name,
            sender_email=sender_email,
            recipient_email=contact.email,
            subject=final_draft.subject,
            body=final_draft.body,
            resume_bytes=resume_bytes,
            resume_filename=resume_path.name,
        )

        if args.dry_run:
            out_file = write_preview_file(
                preview_dir,
                index=idx,
                company=comp,
                contact=contact,
                draft=final_draft,
                resume_attached=resume_bytes is not None,
            )
            print(f"[dry-run {idx}/{len(queue)}] {comp.company} -> {contact.email} ({contact.role_type}) [{final_draft.source}] -> {out_file.name}")
            summary_rows.append(f"| {comp.company} | {contact.email} | {contact.role_type} | {final_draft.source} | dry-run |")
            companies_reached.add(comp.id)
            sent_this_run += 1
            return True

        assert mailer is not None
        try:
            msg_id = mailer.send(msg)
            if not test_recipient:
                tracker.mark_sent(
                    company_id=comp.id,
                    company_name=comp.company,
                    website=comp.website,
                    contact_name=contact.name,
                    role_type=contact.role_type,
                    email=contact.email,
                    subject=final_draft.subject,
                    personalization_source=final_draft.source,
                    message_id=msg_id,
                )
            print(f"[sent {idx}/{len(queue)}] {comp.company} -> {contact.email} ({contact.role_type}) [{final_draft.source}]")
            summary_rows.append(f"| {comp.company} | {contact.email} | {contact.role_type} | {final_draft.source} | sent |")
            companies_reached.add(comp.id)
            sent_this_run += 1
        except DailySendLimitExceededError as exc:
            tracker.mark_failed(
                company_id=comp.id,
                company_name=comp.company,
                contact_name=contact.name,
                role_type=contact.role_type,
                email=contact.email,
                error=str(exc),
            )
            print(
                f"[warn {idx}/{len(queue)}] Gmail daily sending limit reached at {comp.company} -> {contact.email}; "
                "halting remaining sends for this run so unsent companies stay queued.",
                file=sys.stderr,
            )
            summary_rows.append(f"| {comp.company} | {contact.email} | {contact.role_type} | {final_draft.source} | quota-limit |")
            failed_this_run += 1
            daily_limit_hit = True
            return False
        except Exception as exc:
            tracker.mark_failed(
                company_id=comp.id,
                company_name=comp.company,
                contact_name=contact.name,
                role_type=contact.role_type,
                email=contact.email,
                error=str(exc),
            )
            print(f"[error {idx}/{len(queue)}] {comp.company} -> {contact.email}: {exc}", file=sys.stderr)
            summary_rows.append(f"| {comp.company} | {contact.email} | {contact.role_type} | {final_draft.source} | failed |")
            failed_this_run += 1

        if idx < len(queue) and args.delay_max > 0:
            delay = random.uniform(max(0.0, args.delay_min), max(args.delay_min, args.delay_max))
            time.sleep(delay)
        return True

    if args.dry_run:
        for idx, (comp, contact) in enumerate(queue, start=1):
            process_one(idx, comp, contact, None)
    else:
        apps_script_url = os.getenv("APPS_SCRIPT_URL", "").strip()
        apps_script_token = os.getenv("APPS_SCRIPT_TOKEN", "").strip()
        if apps_script_url:
            mailer_cm: Any = AppsScriptMailer(
                webhook_url=apps_script_url,
                webhook_token=apps_script_token,
                sender_name=sender_name,
                sender_email=sender_email,
            )
        else:
            smtp_password = (
                os.getenv("SMTP_PASSWORD", "").strip()
                or os.getenv("GMAIL_APP_PASSWORD", "").strip()
            )
            smtp_host = os.getenv("SMTP_HOST", "").strip() or "smtp.gmail.com"
            smtp_port_raw = os.getenv("SMTP_PORT", "").strip()
            smtp_port = int(smtp_port_raw) if smtp_port_raw else 465
            smtp_username = os.getenv("SMTP_USERNAME", "").strip() or sender_email
            mailer_cm = GmailMailer(
                sender_email=sender_email,
                app_password=smtp_password,
                smtp_host=smtp_host,
                smtp_port=smtp_port,
                smtp_username=smtp_username,
            )

        with mailer_cm as mailer:
            for idx, (comp, contact) in enumerate(queue, start=1):
                if not process_one(idx, comp, contact, mailer):
                    break

        # Prune already-contacted companies from discovered cache after live send
        if cache_path.exists():
            remaining = [
                c
                for c in load_discovered_cache(cache_path)
                if not tracker.is_company_sent(c.id, c.website)
            ]
            save_discovered_cache(cache_path, remaining)

    summary_header = [
        "## Daily Outreach Run Summary",
        f"- **Time (IST):** {now_ist}",
        f"- **Mode:** {'Dry Run' if args.dry_run else 'Live Send'}",
        f"- **Companies Reached This Run:** {len(companies_reached)} (Target: {effective_target})",
        f"- **Emails Processed:** {sent_this_run} | **Failed:** {failed_this_run}",
        f"- **Cumulative Companies Contacted:** {tracker.sent_companies_count()} | **Cumulative Emails:** {tracker.sent_count()}",
    ]
    if daily_limit_hit:
        summary_header.append("- **Note:** Stopped early after Gmail SMTP returned 550 5.4.5 daily sending limit exceeded.")
    write_github_summary([
        *summary_header,
        "",
        "| Company | Recipient | Role Type | Draft Source | Status |",
        "|---|---|---|---|---|",
        *summary_rows,
    ])
    return 1 if failed_this_run > 0 else 0


def main() -> None:
    raise SystemExit(run_agent(parse_args()))


if __name__ == "__main__":
    main()
