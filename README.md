# Daily Tailored Job Outreach Email Agent

Automated, role-aware daily outreach agent for **Sampurna Roy** (`connect.sampurnacs@gmail.com`) that contacts **at least 20 AI/ML & Data Science companies every day** (targeting **HR**, **Hiring Managers**, and fitting **Engineering/AI Team Managers**) with tailored emails and your PDF resume attached, hosted on **GitHub Actions**.

## How the Daily 20-Company Loop Works
1. **Schedule (`47 2 * * *` -> 08:17 AM IST Daily):**
   - Runs every day between 8:00 and 9:00 AM IST at `:47` to avoid top-of-hour/half-hour GitHub Actions queue and inbox traffic spikes.
2. **Day 1 — Curated High-Precision Batch (`config/companies.json`):**
   - Starts with 20 curated AI/ML & Data Science companies (10 Mumbai/Pune + 10 Remote Global & India) with 43 verified HR, Hiring Manager, and Team Manager contacts.
3. **Day 2+ — Autonomous Daily Discovery (`src/discovery.py`):**
   - Once curated companies are contacted, the agent automatically discovers **20+ new, never-contacted companies** each day from safe public sources:
     - **Gemini Google Search Grounding** (when `GEMINI_API_KEY` is set — searches public company pages, GitHub, and LinkedIn-indexed snippets for HR, Hiring Manager, and Team Lead emails)
     - **Hacker News "Who is hiring?"** (Algolia JSON API — directly posted founder/manager emails for Remote/India AI/ML roles)
     - **Y Combinator Public Hiring Directory (`yc-oss`)** + safe public website inspection (`/careers`, `/jobs`, `/about`, `/team`, `/contact`)
     - **GitHub Organizations API** (authenticated via built-in `GITHUB_TOKEN`, searching Mumbai, Pune, India, and Remote AI/ML teams)
4. **Tailored Emails (`drafts/tailored_emails.json` + `src/llm_personalizer.py`):**
   - Uses curated drafts for known companies and generates domain- & role-tailored emails for newly discovered companies via **Gemini (`gemini-2.5-flash` / `2.0-flash`) -> Groq (`llama-3.3-70b-versatile`) failover**, with a smart domain-matched template fallback if no LLM key is set.
5. **Strict Deduplication & Resume Enforcement:**
   - Every contacted company (by ID + domain) and email is persisted to `data/sent_log.json` and committed back to the repository, so no company or person is emailed twice.
   - `assets/Sampurna_Roy_Resume.pdf` is validated (`%PDF-` check) before any live send.

## Setup Instructions (5 Minutes)

### 1. Add Your Resume PDF
Place your original PDF resume at:
```text
assets/Sampurna_Roy_Resume.pdf
```

### 2. Create a Gmail App Password
1. Ensure **2-Step Verification** is enabled on `connect.sampurnacs@gmail.com`.
2. Open Google Account -> **Security** -> **App passwords** (`https://myaccount.google.com/apppasswords`).
3. Create an App Password named `GitHub Outreach Agent` and copy the 16-character password.

### 3. Configure GitHub Repository Secrets
In your GitHub repo -> **Settings -> Secrets and variables -> Actions -> New repository secret**:

| Secret Name | Required? | Value |
|---|---|---|
| `GMAIL_APP_PASSWORD` | **Yes** | Your 16-character Gmail App Password |
| `GEMINI_API_KEY` | **Recommended** | Google Gemini API key (powers daily web search discovery + tailored email writing) |
| `GROQ_API_KEY` | Optional | Groq API key (automatic failover if Gemini hits quota) |
| `GMAIL_ADDRESS` | Optional | Defaults to `connect.sampurnacs@gmail.com` |

### 4. Enable Workflow Write Permissions
In **Settings -> Actions -> General -> Workflow permissions**, select **Read and write permissions** so the workflow can commit `data/sent_log.json` and `data/discovered_companies.json` after each run.

### 5. Dry-Run & Launch
1. Go to **Actions -> Tailored Job Outreach Agent -> Run workflow**.
2. Keep `dry_run = true` and inspect the `preview-outbox` artifact.
3. Once `assets/Sampurna_Roy_Resume.pdf` is committed and secrets are added, the daily **8:17 AM IST** schedule handles the rest automatically.

## Local Testing
```powershell
python -m unittest discover -s tests -v
python -m src.agent --dry-run --allow-missing-resume-dry-run --target-companies 20
```
