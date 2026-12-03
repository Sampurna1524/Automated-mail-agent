/**
 * Google Apps Script Web App relay for Sampurna's Automated Outreach Agent.
 *
 * Setup (takes ~2 minutes):
 * 1. Open https://script.google.com while signed into the Gmail account you want to send from
 *    (recommended: an older, regularly used Gmail account if your new one is temporarily flagged).
 * 2. Click "New project", paste this entire file into Code.gs, and Save.
 * 3. Click Project Settings (gear icon) -> Script Properties -> Add script property:
 *      Property: APPS_SCRIPT_TOKEN
 *      Value:    <any strong random secret string you choose>
 * 4. Click Deploy -> New deployment -> Select type: Web app:
 *      Execute as:      Me
 *      Who has access:  Anyone
 * 5. Authorize Gmail access when prompted, then copy the Web App URL (ends in /exec).
 * 6. Add two GitHub Repository Secrets (Settings -> Secrets and variables -> Actions):
 *      APPS_SCRIPT_URL   = <your Web App /exec URL>
 *      APPS_SCRIPT_TOKEN = <the exact secret string from step 3>
 */
function doPost(e) {
  try {
    var data = JSON.parse(e.postData.contents);
    var expectedToken = PropertiesService.getScriptProperties().getProperty("APPS_SCRIPT_TOKEN");
    if (!expectedToken || data.token !== expectedToken) {
      return ContentService
        .createTextOutput(JSON.stringify({ ok: false, error: "Unauthorized" }))
        .setMimeType(ContentService.MimeType.JSON);
    }

    var options = {};
    if (data.sender_name) {
      options.name = data.sender_name;
    }
    if (data.reply_to) {
      options.replyTo = data.reply_to;
    }
    if (data.pdf_base64 && data.pdf_filename) {
      var blob = Utilities.newBlob(
        Utilities.base64Decode(data.pdf_base64),
        "application/pdf",
        data.pdf_filename
      );
      options.attachments = [blob];
    }

    GmailApp.sendEmail(data.to, data.subject, data.body, options);

    return ContentService
      .createTextOutput(JSON.stringify({ ok: true }))
      .setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService
      .createTextOutput(JSON.stringify({ ok: false, error: String(err) }))
      .setMimeType(ContentService.MimeType.JSON);
  }
}
