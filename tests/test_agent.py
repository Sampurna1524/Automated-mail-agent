"""Unit and integration tests for the daily 20-company tailored job outreach agent."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agent import adapt_draft_for_deliverability, parse_args, resolve_draft, run_agent
from src.discovery import (
    _infer_location_label,
    _infer_work_mode,
    classify_role_type,
    extract_domain,
    is_valid_outreach_email,
)
from src.llm_personalizer import build_dynamic_fallback_draft, refine_draft_with_llm
from src.mailer import AppsScriptMailer, DailySendLimitExceededError, GmailMailer, build_email_message, validate_resume_pdf
from src.models import Company, Contact, DraftEmail, load_companies, load_json
from src.tracker import SentTracker

REPO_ROOT = Path(__file__).resolve().parent.parent


class ConfigAndDraftIntegrityTests(unittest.TestCase):
    def test_exactly_20_curated_companies_and_valid_emails(self) -> None:
        companies = load_companies(REPO_ROOT / "config" / "companies.json")
        self.assertEqual(len(companies), 20)
        total_contacts = sum(len(c.contacts) for c in companies)
        self.assertGreaterEqual(total_contacts, 30)

        seen_emails: set[str] = set()
        for comp in companies:
            self.assertTrue(comp.contacts, f"{comp.id} must have at least one contact")
            for contact in comp.contacts:
                lower = contact.email.lower()
                self.assertNotIn(lower, seen_emails, f"Duplicate contact email: {contact.email}")
                seen_emails.add(lower)

    def test_every_company_and_contact_has_valid_resolved_draft(self) -> None:
        profile = load_json(REPO_ROOT / "config" / "profile.json")
        companies = load_companies(REPO_ROOT / "config" / "companies.json")
        drafts_map = load_json(REPO_ROOT / "drafts" / "tailored_emails.json")

        for comp in companies:
            for contact in comp.contacts:
                draft = resolve_draft(profile=profile, drafts_map=drafts_map, company=comp, contact=contact)
                self.assertIn("Sampurna Roy", draft.body)
                self.assertIn("resume", draft.body.lower())
                self.assertNotIn("{", draft.subject)
                self.assertNotIn("{", draft.body)

    def test_wadhwani_hr_distinguishes_individual_vs_team_greeting(self) -> None:
        profile = load_json(REPO_ROOT / "config" / "profile.json")
        companies = {c.id: c for c in load_companies(REPO_ROOT / "config" / "companies.json")}
        drafts_map = load_json(REPO_ROOT / "drafts" / "tailored_emails.json")
        wadhwani = companies["wadhwani-ai"]

        careers = next(c for c in wadhwani.contacts if c.email == "careers@wadhwaniai.org")
        neha = next(c for c in wadhwani.contacts if c.email == "neha.vats@wadhwaniai.org")

        careers_draft = resolve_draft(profile=profile, drafts_map=drafts_map, company=wadhwani, contact=careers)
        neha_draft = resolve_draft(profile=profile, drafts_map=drafts_map, company=wadhwani, contact=neha)

        self.assertTrue(careers_draft.body.startswith("Dear Wadhwani AI Careers,"))
        self.assertTrue(neha_draft.body.startswith("Dear Neha,"))


class DiscoveryAndDynamicDraftTests(unittest.TestCase):
    def test_email_filtering_and_classification(self) -> None:
        self.assertTrue(is_valid_outreach_email("careers@acme-ai.io"))
        self.assertTrue(is_valid_outreach_email("alpan.raval@wadhwaniai.org"))
        self.assertFalse(is_valid_outreach_email("noreply@acme-ai.io"))
        self.assertFalse(is_valid_outreach_email("support@acme-ai.io"))
        self.assertFalse(is_valid_outreach_email("logo@2x.png"))
        self.assertFalse(is_valid_outreach_email("user@example.com"))

        self.assertEqual(classify_role_type("careers@acme.ai")[0], "hr")
        self.assertEqual(classify_role_type("lead@acme.ai", "Engineering Manager AI")[0], "team_manager")
        self.assertEqual(extract_domain("https://www.qure.ai/careers"), "qure.ai")
        self.assertEqual(_infer_work_mode("Noida, Uttar Pradesh, India"), "onsite_noida")
        self.assertEqual(_infer_location_label("Hiring in Noida / Delhi NCR"), "Noida / Delhi NCR")

    def test_dynamic_fallback_draft_for_it_mnc_in_noida(self) -> None:
        profile = load_json(REPO_ROOT / "config" / "profile.json")
        comp = Company(
            id="noida-it-corp",
            company="Noida Enterprise IT Corp",
            location="Noida, India",
            work_mode="onsite_noida",
            website="https://noidait.example.com",
            focus_area="Enterprise IT services, cloud backend, Java Spring Boot & Python APIs",
            target_roles=["Software Engineer", "Python / Java Developer"],
            why_sampurna_fits="Flask/FastAPI + Java Spring Boot + AWS RDS",
            contacts=[
                Contact(
                    name="Priya Sharma",
                    title="Talent Acquisition",
                    role_type="hr",
                    email="priya@noidait.example.com",
                    source="careers page",
                )
            ],
        )
        draft = build_dynamic_fallback_draft(profile=profile, company=comp, contact=comp.contacts[0])
        self.assertEqual(draft.source, "dynamic_template")
        self.assertIn("Java Spring Boot", draft.body)
        self.assertIn("Software & AI/ML Engineering", draft.subject)

    def test_dynamic_fallback_draft_for_newly_discovered_company(self) -> None:
        profile = load_json(REPO_ROOT / "config" / "profile.json")
        comp = Company(
            id="visionbot-ai",
            company="VisionBot AI",
            location="Pune, India",
            work_mode="onsite_pune",
            website="https://visionbot.ai",
            focus_area="Real-time industrial robotics and computer vision inspection",
            target_roles=["Computer Vision Engineer"],
            why_sampurna_fits="YOLOv8 + OpenCV + DuctBot",
            contacts=[
                Contact(
                    name="Rohan Mehta",
                    title="Head of AI",
                    role_type="team_manager",
                    email="rohan@visionbot.ai",
                    source="team page",
                )
            ],
        )
        draft = build_dynamic_fallback_draft(profile=profile, company=comp, contact=comp.contacts[0])
        self.assertEqual(draft.source, "dynamic_template")
        self.assertIn("YOLOv8", draft.body)
        self.assertTrue(draft.body.startswith("Dear Rohan,"))
        self.assertIn("VisionBot AI", draft.subject)


class MailerAndDailyLoopTests(unittest.TestCase):
    def test_resume_validation_and_mime_attachment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "Sampurna_Roy_Resume.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n" + b"0" * 2048)

            data = validate_resume_pdf(pdf_path)
            msg = build_email_message(
                sender_name="Sampurna Roy",
                sender_email="connect.sampurnacs@gmail.com",
                recipient_email="careers@qure.ai",
                subject="Test Subject",
                body="Hello Qure.ai Team, please find my resume attached.",
                resume_bytes=data,
                resume_filename=pdf_path.name,
            )
            self.assertEqual(msg["To"], "careers@qure.ai")
            self.assertIn("connect.sampurnacs@gmail.com", msg["From"])
            attachments = list(msg.iter_attachments())
            self.assertEqual(len(attachments), 1)
            self.assertEqual(attachments[0].get_filename(), "Sampurna_Roy_Resume.pdf")

    def test_gmail_mailer_strips_internal_spaces_from_app_password(self) -> None:
        mailer = GmailMailer(sender_email="connect.sampurnacs@gmail.com", app_password=" abcd efgh ijkl mnop ")
        self.assertEqual(mailer.app_password, "abcdefghijklmnop")

    def test_missing_resume_fails_in_live_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "config").mkdir()
            (tmp_root / "drafts").mkdir()
            (tmp_root / "data").mkdir()

            for rel in ("config/profile.json", "config/companies.json", "drafts/tailored_emails.json"):
                (tmp_root / rel).write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

            with patch.dict("os.environ", {"GITHUB_STEP_SUMMARY": ""}):
                args = parse_args(["--root", str(tmp_root), "--no-discover"])
                exit_code = run_agent(args)
            self.assertEqual(exit_code, 2)

    def test_llm_failover_falls_back_to_curated_draft_without_keys(self) -> None:
        companies = load_companies(REPO_ROOT / "config" / "companies.json")
        comp = companies[0]
        contact = comp.contacts[0]
        profile = load_json(REPO_ROOT / "config" / "profile.json")
        base = DraftEmail(subject="Base Subject", body="Base Body with resume attached.", source="curated_draft")

        result = refine_draft_with_llm(
            profile=profile,
            company=comp,
            contact=contact,
            base_draft=base,
            gemini_api_key="",
            groq_api_key="",
        )
        self.assertEqual(result, base)

    def test_llm_gemini_to_groq_failover(self) -> None:
        companies = load_companies(REPO_ROOT / "config" / "companies.json")
        comp = companies[0]
        contact = comp.contacts[0]
        profile = load_json(REPO_ROOT / "config" / "profile.json")
        base = DraftEmail(subject="Base Subject", body="Base Body with resume attached.", source="curated_draft")

        with (
            patch("src.llm_personalizer._call_gemini", side_effect=RuntimeError("429 quota")),
            patch(
                "src.llm_personalizer._call_groq",
                return_value={"subject": "Groq Polished Subject", "body": "Groq polished body with resume attached."},
            ),
        ):
            result = refine_draft_with_llm(
                profile=profile,
                company=comp,
                contact=contact,
                base_draft=base,
                gemini_api_key="fake-gemini",
                groq_api_key="fake-groq",
            )
        self.assertEqual(result.source, "groq")
        self.assertEqual(result.subject, "Groq Polished Subject")

    def test_daily_discovery_backfills_when_curated_companies_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "config").mkdir()
            (tmp_root / "drafts").mkdir()
            (tmp_root / "data").mkdir()
            (tmp_root / "assets").mkdir()
            (tmp_root / "assets" / "Sampurna_Roy_Resume.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * 2048)

            for rel in ("config/profile.json", "config/companies.json", "drafts/tailored_emails.json"):
                (tmp_root / rel).write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

            # Mark all 20 curated companies as already sent on Day 1
            tracker = SentTracker(tmp_root / "data" / "sent_log.json")
            for comp in load_companies(tmp_root / "config" / "companies.json"):
                tracker.mark_sent(
                    company_id=comp.id,
                    company_name=comp.company,
                    website=comp.website,
                    contact_name=comp.contacts[0].name,
                    role_type=comp.contacts[0].role_type,
                    email=comp.contacts[0].email,
                    subject="Day 1",
                    personalization_source="curated_draft",
                    message_id="<id@gmail.com>",
                )

            fake_discovered = [
                Company(
                    id=f"new-ai-{i}",
                    company=f"NewAI {i}",
                    location="Remote",
                    work_mode="remote_global",
                    website=f"https://newai{i}.ai",
                    focus_area="LLM evaluation and RAG pipelines",
                    target_roles=["AI Engineer"],
                    why_sampurna_fits="RAG + LLM-as-a-Judge",
                    contacts=[
                        Contact(
                            name=f"HR {i}",
                            title="Talent",
                            role_type="hr",
                            email=f"careers@newai{i}.ai",
                            source="test",
                        ),
                        Contact(
                            name=f"Alex Manager{i}",
                            title="Engineering Manager",
                            role_type="team_manager",
                            email=f"alex@newai{i}.ai",
                            source="test",
                        ),
                    ],
                )
                for i in range(1, 21)
            ]

            sent_messages: list[str] = []

            class FakeMailer:
                def __init__(self, **kwargs) -> None:
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args) -> None:
                    pass

                def send(self, msg) -> str:
                    sent_messages.append(msg["To"])
                    return msg["Message-ID"]

            with (
                patch.dict(
                    "os.environ",
                    {
                        "GMAIL_APP_PASSWORD": "test-app-password",
                        "GEMINI_API_KEY": "",
                        "GROQ_API_KEY": "",
                        "GITHUB_STEP_SUMMARY": "",
                    },
                ),
                patch("src.agent.discover_new_companies", return_value=fake_discovered),
                patch("src.agent.GmailMailer", FakeMailer),
            ):
                args = parse_args([
                    "--root",
                    str(tmp_root),
                    "--target-companies",
                    "20",
                    "--delay-min",
                    "0",
                    "--delay-max",
                    "0",
                ])
                rc = run_agent(args)

            self.assertEqual(rc, 0)
            self.assertEqual(len(sent_messages), 40)  # 20 new companies * 2 contacts each
            refreshed_tracker = SentTracker(tmp_root / "data" / "sent_log.json")
            self.assertEqual(refreshed_tracker.sent_companies_count(), 40)

    def test_once_per_day_skips_when_today_target_already_sent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "config").mkdir()
            (tmp_root / "drafts").mkdir()
            (tmp_root / "data").mkdir()
            (tmp_root / "assets").mkdir()
            (tmp_root / "assets" / "Sampurna_Roy_Resume.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * 2048)

            for rel in ("config/profile.json", "config/companies.json", "drafts/tailored_emails.json"):
                (tmp_root / rel).write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

            tracker = SentTracker(tmp_root / "data" / "sent_log.json")
            for comp in load_companies(tmp_root / "config" / "companies.json"):
                tracker.mark_sent(
                    company_id=comp.id,
                    company_name=comp.company,
                    website=comp.website,
                    contact_name=comp.contacts[0].name,
                    role_type=comp.contacts[0].role_type,
                    email=comp.contacts[0].email,
                    subject="Sent earlier today",
                    personalization_source="curated_draft",
                    message_id="<id@gmail.com>",
                )

            with (
                patch.dict("os.environ", {"GMAIL_APP_PASSWORD": "test-app-password", "GITHUB_STEP_SUMMARY": ""}),
                patch("src.agent.discover_new_companies") as mock_discover,
                patch("src.agent.GmailMailer") as mock_mailer,
            ):
                args = parse_args(["--root", str(tmp_root), "--target-companies", "20", "--once-per-day"])
                rc = run_agent(args)

            self.assertEqual(rc, 0)
            mock_discover.assert_not_called()
            mock_mailer.assert_not_called()

    def test_gmail_mailer_reconnects_on_disconnect_and_raises_on_daily_limit(self) -> None:
        import smtplib
        from unittest.mock import MagicMock

        msg = build_email_message(
            sender_name="Sampurna Roy",
            sender_email="connect.sampurnacs@gmail.com",
            recipient_email="careers@qure.ai",
            subject="Test Subject",
            body="Hello Qure.ai Team, please find my resume attached.",
            resume_bytes=None,
        )

        srv1 = MagicMock()
        srv1.send_message.side_effect = smtplib.SMTPServerDisconnected("Connection unexpectedly closed")
        srv2 = MagicMock()
        srv3 = MagicMock()
        srv3.send_message.side_effect = smtplib.SMTPResponseException(
            550, b"5.4.5 Daily user sending limit exceeded."
        )

        with patch("src.mailer.smtplib.SMTP_SSL", side_effect=[srv1, srv2, srv3]):
            with GmailMailer(sender_email="connect.sampurnacs@gmail.com", app_password="abcdefghijklmnop") as mailer:
                msg_id = mailer.send(msg)
                self.assertEqual(msg_id, str(msg["Message-ID"]))
                srv2.send_message.assert_called_once_with(msg)

            with GmailMailer(sender_email="connect.sampurnacs@gmail.com", app_password="abcdefghijklmnop") as mailer:
                with self.assertRaises(DailySendLimitExceededError):
                    mailer.send(msg)

    def test_run_agent_halts_remaining_queue_on_daily_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "config").mkdir()
            (tmp_root / "drafts").mkdir()
            (tmp_root / "data").mkdir()
            (tmp_root / "assets").mkdir()
            (tmp_root / "assets" / "Sampurna_Roy_Resume.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * 2048)

            for rel in ("config/profile.json", "config/companies.json", "drafts/tailored_emails.json"):
                (tmp_root / rel).write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

            attempts = 0

            class QuotaMailer:
                def __init__(self, **kwargs) -> None:
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args) -> None:
                    pass

                def send(self, msg) -> str:
                    nonlocal attempts
                    attempts += 1
                    if attempts == 2:
                        raise DailySendLimitExceededError("550 5.4.5 Daily user sending limit exceeded")
                    return msg["Message-ID"]

            with (
                patch.dict("os.environ", {"GMAIL_APP_PASSWORD": "test-app-password", "GITHUB_STEP_SUMMARY": ""}),
                patch("src.agent.GmailMailer", QuotaMailer),
            ):
                args = parse_args([
                    "--root",
                    str(tmp_root),
                    "--no-discover",
                    "--max-contacts-per-company",
                    "1",
                    "--delay-min",
                    "0",
                    "--delay-max",
                    "0",
                ])
                rc = run_agent(args)

            self.assertEqual(rc, 1)
            self.assertEqual(attempts, 2)
            tracker = SentTracker(tmp_root / "data" / "sent_log.json")
            self.assertEqual(tracker.sent_count(), 1)

    def test_whole_company_limit_and_once_per_day_email_headroom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "config").mkdir()
            (tmp_root / "drafts").mkdir()
            (tmp_root / "data").mkdir()
            (tmp_root / "assets").mkdir()
            (tmp_root / "assets" / "Sampurna_Roy_Resume.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * 2048)

            for rel in ("config/profile.json", "config/companies.json", "drafts/tailored_emails.json"):
                (tmp_root / rel).write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

            # Mark all curated companies sent so discovery supplies 6 companies with 4 contacts each
            tracker = SentTracker(tmp_root / "data" / "sent_log.json")
            for comp in load_companies(tmp_root / "config" / "companies.json"):
                tracker.mark_sent(
                    company_id=comp.id,
                    company_name=comp.company,
                    website=comp.website,
                    contact_name=comp.contacts[0].name,
                    role_type=comp.contacts[0].role_type,
                    email=comp.contacts[0].email,
                    subject="Old",
                    personalization_source="curated_draft",
                    message_id="<old@gmail.com>",
                )

            # Backdate old records so today's IST count starts at 0
            for rec in tracker._data["records"].values():
                rec["sent_at_ist"] = "2020-01-01T09:00:00+05:30"
                rec["sent_at_utc"] = "2020-01-01T03:30:00+00:00"
            tracker._save()

            discovered = [
                Company(
                    id=f"batch-{i}",
                    company=f"BatchAI {i}",
                    location="Remote",
                    work_mode="remote_global",
                    website=f"https://batch{i}.ai",
                    focus_area="AI Engineering",
                    target_roles=["AI Engineer"],
                    why_sampurna_fits="RAG + CV",
                    contacts=[
                        Contact(
                            name=f"Person {j}",
                            title="Engineer",
                            role_type="hr" if j == 1 else "team_manager",
                            email=f"p{j}@batch{i}.ai",
                            source="test",
                        )
                        for j in range(1, 5)
                    ],
                )
                for i in range(1, 7)
            ]

            sent_messages: list[str] = []

            class OkMailer:
                def __init__(self, **kwargs) -> None:
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args) -> None:
                    pass

                def send(self, msg) -> str:
                    sent_messages.append(msg["To"])
                    return msg["Message-ID"]

            with (
                patch.dict("os.environ", {"GMAIL_APP_PASSWORD": "test-app-password", "GITHUB_STEP_SUMMARY": ""}),
                patch("src.agent.discover_new_companies", return_value=discovered),
                patch("src.agent.GmailMailer", OkMailer),
            ):
                args = parse_args([
                    "--root",
                    str(tmp_root),
                    "--target-companies",
                    "6",
                    "--max-contacts-per-company",
                    "4",
                    "--limit",
                    "22",
                    "--once-per-day",
                    "--delay-min",
                    "0",
                    "--delay-max",
                    "0",
                ])
                rc = run_agent(args)

            self.assertEqual(rc, 0)
            # 5 whole companies * 4 contacts = 20 emails (6th company kept intact for next day)
            self.assertEqual(len(sent_messages), 20)
            # Round-robin order: 1st contact of each company first, then 2nd, etc.
            self.assertEqual(
                sent_messages[:6],
                [
                    "p1@batch1.ai",
                    "p1@batch2.ai",
                    "p1@batch3.ai",
                    "p1@batch4.ai",
                    "p1@batch5.ai",
                    "p2@batch1.ai",
                ],
            )

            # A backup scheduled run the same IST day sees 20 emails + 4 > 22 and skips cleanly
            with (
                patch.dict("os.environ", {"GMAIL_APP_PASSWORD": "test-app-password", "GITHUB_STEP_SUMMARY": ""}),
                patch("src.agent.discover_new_companies") as mock_discover,
                patch("src.agent.GmailMailer") as mock_mailer,
            ):
                rc2 = run_agent(args)
            self.assertEqual(rc2, 0)
            mock_discover.assert_not_called()
            mock_mailer.assert_not_called()

    def test_multi_wave_morning_batches_respect_daily_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "config").mkdir()
            (tmp_root / "drafts").mkdir()
            (tmp_root / "data").mkdir()
            (tmp_root / "assets").mkdir()
            (tmp_root / "assets" / "Sampurna_Roy_Resume.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * 2048)

            for rel in ("config/profile.json", "config/companies.json", "drafts/tailored_emails.json"):
                (tmp_root / rel).write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

            tracker = SentTracker(tmp_root / "data" / "sent_log.json")
            for comp in load_companies(tmp_root / "config" / "companies.json"):
                tracker.mark_sent(
                    company_id=comp.id,
                    company_name=comp.company,
                    website=comp.website,
                    contact_name=comp.contacts[0].name,
                    role_type=comp.contacts[0].role_type,
                    email=comp.contacts[0].email,
                    subject="Old",
                    personalization_source="curated_draft",
                    message_id="<old@gmail.com>",
                )
            for rec in tracker._data["records"].values():
                rec["sent_at_ist"] = "2020-01-01T09:00:00+05:30"
                rec["sent_at_utc"] = "2020-01-01T03:30:00+00:00"
            tracker._save()

            pool = [
                Company(
                    id=f"wave-{i}",
                    company=f"WaveAI {i}",
                    location="Remote",
                    work_mode="remote_global",
                    website=f"https://wave{i}.ai",
                    focus_area="AI Engineering",
                    target_roles=["AI Engineer"],
                    why_sampurna_fits="RAG + CV",
                    contacts=[
                        Contact(
                            name=f"Person {j}",
                            title="Engineer",
                            role_type="hr" if j == 1 else "team_manager",
                            email=f"p{j}@wave{i}.ai",
                            source="test",
                        )
                        for j in range(1, 5)
                    ],
                )
                for i in range(1, 8)
            ]

            wave_counts: list[int] = []

            class WaveMailer:
                def __init__(self, **kwargs) -> None:
                    self.count = 0

                def __enter__(self):
                    return self

                def __exit__(self, *args) -> None:
                    wave_counts.append(self.count)

                def send(self, msg) -> str:
                    self.count += 1
                    return msg["Message-ID"]

            def fake_discover(*, needed, already_known_ids, **kwargs):
                return [c for c in pool if c.id not in already_known_ids][:needed]

            args = parse_args([
                "--root",
                str(tmp_root),
                "--target-companies",
                "6",
                "--batch-companies",
                "2",
                "--max-contacts-per-company",
                "4",
                "--limit",
                "22",
                "--once-per-day",
                "--delay-min",
                "0",
                "--delay-max",
                "0",
            ])

            with (
                patch.dict("os.environ", {"GMAIL_APP_PASSWORD": "test-app-password", "GITHUB_STEP_SUMMARY": ""}),
                patch("src.agent.discover_new_companies", side_effect=fake_discover),
                patch("src.agent.GmailMailer", WaveMailer),
            ):
                for _ in range(4):
                    self.assertEqual(run_agent(args), 0)

            # Wave 1: 2 companies (8), Wave 2: 2 companies (8), Wave 3: 1 company (4 -> total 20), Wave 4: skipped
            self.assertEqual(wave_counts, [8, 8, 4])
            refreshed = SentTracker(tmp_root / "data" / "sent_log.json")
            self.assertEqual(refreshed.sent_companies_count(), 25)

    def test_deliverability_mode_strips_pdf_attachment_and_https_links(self) -> None:
        profile = load_json(REPO_ROOT / "config" / "profile.json")
        companies = load_companies(REPO_ROOT / "config" / "companies.json")
        drafts_map = load_json(REPO_ROOT / "drafts" / "tailored_emails.json")

        base = resolve_draft(profile=profile, drafts_map=drafts_map, company=companies[0], contact=companies[0].contacts[0])
        adapted_with_pdf = adapt_draft_for_deliverability(
            base,
            attach_resume=True,
            portfolio_url=profile["portfolio"],
            plain_links=False,
        )
        self.assertIn("attached", adapted_with_pdf.body.lower())
        self.assertNotIn("drive.google.com", adapted_with_pdf.body)
        self.assertIn("Portfolio: https://sampurna1524.github.io/ | LinkedIn:", adapted_with_pdf.body)

        adapted_plain = adapt_draft_for_deliverability(base, attach_resume=False, plain_links=True)
        self.assertNotIn("attached", adapted_plain.body.lower())
        self.assertNotIn("https://", adapted_plain.body)
        self.assertIn("linkedin.com/in/sampurna-roy", adapted_plain.body)

    def test_smtp_starttls_on_port_587(self) -> None:
        from unittest.mock import MagicMock

        srv = MagicMock()
        with patch("src.mailer.smtplib.SMTP", return_value=srv) as mock_smtp:
            with GmailMailer(
                sender_email="sampurna@custom.example.com",
                app_password="my secret pass",
                smtp_host="smtp.custom.example.com",
                smtp_port=587,
                smtp_username="smtp-user",
            ) as mailer:
                self.assertEqual(mailer.app_password, "my secret pass")
                mock_smtp.assert_called_once_with("smtp.custom.example.com", 587, timeout=30)
                srv.starttls.assert_called_once()
                srv.login.assert_called_once_with("smtp-user", "my secret pass")

    def test_apps_script_mailer_sends_payload_and_maps_quota_error(self) -> None:
        import io
        from unittest.mock import MagicMock

        msg = build_email_message(
            sender_name="Sampurna Roy",
            sender_email="connect.sampurnacs@gmail.com",
            recipient_email="careers@qure.ai",
            subject="Application for AI/ML Engineer",
            body="Hello Qure.ai team, here is my resume.",
            resume_bytes=b"%PDF-1.4\n" + b"0" * 2048,
            resume_filename="Sampurna_Roy_Resume.pdf",
        )

        ok_resp = MagicMock()
        ok_resp.__enter__.return_value = io.BytesIO(b'{"ok": true}')
        quota_resp = MagicMock()
        quota_resp.__enter__.return_value = io.BytesIO(b'{"ok": false, "error": "Service invoked too many times for one day: email."}')

        captured_requests = []

        def fake_urlopen(req, timeout=30):
            captured_requests.append(json.loads(req.data.decode("utf-8")))
            return ok_resp if len(captured_requests) == 1 else quota_resp

        with patch("src.mailer.urllib.request.urlopen", side_effect=fake_urlopen):
            with AppsScriptMailer(
                webhook_url="https://script.google.com/macros/s/test/exec",
                webhook_token="secret-token",
                sender_name="Sampurna Roy",
                sender_email="connect.sampurnacs@gmail.com",
            ) as mailer:
                msg_id = mailer.send(msg)
                self.assertEqual(msg_id, str(msg["Message-ID"]))
                self.assertEqual(captured_requests[0]["token"], "secret-token")
                self.assertEqual(captured_requests[0]["to"], "careers@qure.ai")
                self.assertIn("pdf_base64", captured_requests[0])

                with self.assertRaises(DailySendLimitExceededError):
                    mailer.send(msg)

    def test_test_recipient_sends_one_email_without_updating_sent_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "config").mkdir()
            (tmp_root / "drafts").mkdir()
            (tmp_root / "data").mkdir()
            (tmp_root / "assets").mkdir()
            (tmp_root / "assets" / "Sampurna_Roy_Resume.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * 2048)

            for rel in ("config/profile.json", "config/companies.json", "drafts/tailored_emails.json"):
                (tmp_root / rel).write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

            sent_to: list[str] = []

            class CaptureMailer:
                def __init__(self, **kwargs) -> None:
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args) -> None:
                    pass

                def send(self, msg) -> str:
                    sent_to.append(msg["To"])
                    return msg["Message-ID"]

            with (
                patch.dict("os.environ", {"GMAIL_APP_PASSWORD": "test-app-password", "GITHUB_STEP_SUMMARY": ""}),
                patch("src.agent.GmailMailer", CaptureMailer),
            ):
                args = parse_args([
                    "--root",
                    str(tmp_root),
                    "--test-recipient",
                    "sampurna.roycs@gmail.com",
                    "--delay-min",
                    "0",
                    "--delay-max",
                    "0",
                ])
                rc = run_agent(args)

            self.assertEqual(rc, 0)
            self.assertEqual(sent_to, ["sampurna.roycs@gmail.com"])
            self.assertEqual(SentTracker(tmp_root / "data" / "sent_log.json").sent_count(), 0)


if __name__ == "__main__":
    unittest.main()
