"""Gmail SMTP mailer with resume PDF validation and dry-run preview support."""

from __future__ import annotations

import base64
import json
import smtplib
import ssl
import urllib.error
import urllib.request
from email.message import EmailMessage
from email.utils import formataddr, make_msgid
from pathlib import Path

from .models import validate_email_content

DEFAULT_SMTP_HOST = "smtp.gmail.com"
DEFAULT_SMTP_PORT = 465


class DailySendLimitExceededError(RuntimeError):
    """Raised when Gmail SMTP rejects a message with 550 5.4.5 daily sending quota exceeded."""


def _is_daily_limit_error(exc: BaseException) -> bool:
    code = getattr(exc, "smtp_code", None)
    text = str(exc).lower()
    if code == 550 and ("5.4.5" in text or "daily" in text or "sending limit" in text):
        return True
    return "5.4.5" in text and "limit" in text


def validate_resume_pdf(resume_path: Path) -> bytes:
    """Ensure the resume PDF exists, is non-empty, and has a valid PDF header."""
    if not resume_path.exists() or not resume_path.is_file():
        raise FileNotFoundError(
            f"Resume PDF not found at '{resume_path}'. Place your PDF resume there before sending."
        )
    data = resume_path.read_bytes()
    if len(data) < 1024:
        raise ValueError(f"Resume PDF '{resume_path}' looks too small ({len(data)} bytes).")
    if not data.startswith(b"%PDF-"):
        raise ValueError(f"File '{resume_path}' is not a valid PDF (missing %PDF- header).")
    return data


def build_email_message(
    *,
    sender_name: str,
    sender_email: str,
    recipient_email: str,
    subject: str,
    body: str,
    resume_bytes: bytes | None,
    resume_filename: str = "Sampurna_Roy_Resume.pdf",
) -> EmailMessage:
    """Construct a MIME EmailMessage with the resume PDF attached."""
    validate_email_content(subject, body)
    msg = EmailMessage()
    msg["From"] = formataddr((sender_name, sender_email))
    msg["To"] = recipient_email
    msg["Reply-To"] = sender_email
    msg["Subject"] = subject
    msg["Message-ID"] = make_msgid(domain=sender_email.split("@")[-1])
    msg.set_content(body, charset="utf-8")

    if resume_bytes is not None:
        msg.add_attachment(
            resume_bytes,
            maintype="application",
            subtype="pdf",
            filename=resume_filename,
        )
    return msg


class GmailMailer:
    """Context-managed Gmail SMTP SSL sender."""

    def __init__(
        self,
        *,
        sender_email: str,
        app_password: str,
        smtp_host: str = DEFAULT_SMTP_HOST,
        smtp_port: int = DEFAULT_SMTP_PORT,
        smtp_username: str = "",
    ) -> None:
        self.sender_email = sender_email.strip()
        self.smtp_username = smtp_username.strip() or self.sender_email
        # Google displays 16-char App Passwords in 4-char space-separated groups; strip all whitespace
        # for Gmail while preserving arbitrary passwords for other SMTP providers.
        cleaned_pw = app_password.strip()
        self.app_password = "".join(cleaned_pw.split()) if "gmail.com" in smtp_host.lower() else cleaned_pw
        self.smtp_host = smtp_host.strip() or DEFAULT_SMTP_HOST
        self.smtp_port = smtp_port
        self._server: smtplib.SMTP | None = None

    def _connect(self) -> smtplib.SMTP:
        if not self.app_password:
            raise ValueError("GMAIL_APP_PASSWORD (or SMTP_PASSWORD) is required for live SMTP sending.")
        self._close()
        context = ssl.create_default_context()
        if self.smtp_port == 465:
            server: smtplib.SMTP = smtplib.SMTP_SSL(self.smtp_host, self.smtp_port, context=context, timeout=30)
        else:
            server = smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=30)
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
        server.login(self.smtp_username, self.app_password)
        self._server = server
        return server

    def _close(self) -> None:
        if self._server is not None:
            try:
                self._server.quit()
            except Exception:
                pass
            self._server = None

    def __enter__(self) -> "GmailMailer":
        self._connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._close()

    def send(self, msg: EmailMessage) -> str:
        """Send an EmailMessage over the authenticated SMTP session and return Message-ID."""
        if self._server is None:
            raise RuntimeError("GmailMailer must be used inside a 'with' block.")
        try:
            self._server.send_message(msg)
        except smtplib.SMTPServerDisconnected:
            # Reconnect once if Gmail closed an idle/long-lived SSL session mid-batch.
            self._connect()
            try:
                self._server.send_message(msg)
            except smtplib.SMTPResponseException as exc:
                if _is_daily_limit_error(exc):
                    raise DailySendLimitExceededError(str(exc)) from exc
                raise
        except smtplib.SMTPResponseException as exc:
            if _is_daily_limit_error(exc):
                raise DailySendLimitExceededError(str(exc)) from exc
            raise
        return str(msg["Message-ID"])


class AppsScriptMailer:
    """Context-managed sender via a deployed Google Apps Script Web App (GmailApp.sendEmail)."""

    def __init__(
        self,
        *,
        webhook_url: str,
        webhook_token: str,
        sender_name: str = "",
        sender_email: str = "",
        timeout: int = 30,
    ) -> None:
        self.webhook_url = webhook_url.strip()
        self.webhook_token = webhook_token.strip()
        self.sender_name = sender_name.strip()
        self.sender_email = sender_email.strip()
        self.timeout = timeout

    def __enter__(self) -> "AppsScriptMailer":
        if not self.webhook_url:
            raise ValueError("APPS_SCRIPT_URL is required for Google Apps Script sending.")
        if not self.webhook_token:
            raise ValueError("APPS_SCRIPT_TOKEN is required for Google Apps Script sending.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pass

    def send(self, msg: EmailMessage) -> str:
        """POST email payload to the Google Apps Script Web App and return Message-ID."""
        plain_part = msg.get_body(preferencelist=("plain",))
        body_text = plain_part.get_content() if plain_part is not None else str(msg.get_payload())

        payload: dict[str, str] = {
            "token": self.webhook_token,
            "to": str(msg["To"]),
            "subject": str(msg["Subject"]),
            "body": body_text,
            "reply_to": str(msg["Reply-To"] or self.sender_email),
            "sender_name": self.sender_name,
        }

        for part in msg.iter_attachments():
            raw = part.get_payload(decode=True)
            if raw:
                payload["pdf_base64"] = base64.b64encode(raw).decode("ascii")
                payload["pdf_filename"] = part.get_filename() or "Sampurna_Roy_Resume.pdf"
                break

        req = urllib.request.Request(
            self.webhook_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_resp = resp.read().decode("utf-8", errors="replace").strip()
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Apps Script HTTP {exc.code}: {err_body}") from exc

        try:
            parsed = json.loads(raw_resp)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Unexpected non-JSON response from Apps Script: {raw_resp[:200]}") from exc

        if not parsed.get("ok"):
            err = str(parsed.get("error", "Unknown Apps Script error"))
            lower_err = err.lower()
            if "too many times" in lower_err or "limit" in lower_err or "quota" in lower_err:
                raise DailySendLimitExceededError(err)
            raise RuntimeError(f"Apps Script send error: {err}")

        return str(msg["Message-ID"])
