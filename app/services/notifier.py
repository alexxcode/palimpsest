import httpx

from app.core.config import settings
from app.schemas.triage import TriageResponse


def send_triage_alert(triage: TriageResponse) -> bool:
    """Send a formatted claims-triage summary card to a Slack webhook if configured."""
    if not settings.slack_webhook_url:
        return False

    top_assets = "\n".join(
        f"• *{a.client_name}* (`{a.policy_number}`): {a.impact_pct}% impacted | "
        f"Est. exposure: ${a.estimated_exposure_usd:,.0f} | Severity: *{a.severity}*"
        for a in triage.impacted_assets[:5]
    ) or "• No portfolio assets intersected."

    ai_summary = ""
    if triage.ai_analysis:
        ai_summary = (
            f"\n*AI Context ({triage.ai_analysis.get('confidence', 'N/A')}):* "
            f"{triage.ai_analysis.get('summary', '')}"
        )

    payload = {
        "text": (
            f":satellite: *Palimpsest Claims Triage Alert* — `{triage.area_name or triage.detection_id}`\n"
            f"*Window:* {triage.date_before_actual} → {triage.date_after_actual}\n"
            f"*Impacted assets:* {triage.impacted_asset_count} | "
            f"*Est. exposure:* ${triage.total_estimated_exposure_usd:,.0f}\n\n"
            f"{top_assets}\n"
            f"{ai_summary}"
        )
    }

    resp = httpx.post(settings.slack_webhook_url, json=payload, timeout=15.0)
    resp.raise_for_status()
    return True
