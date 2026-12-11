"""Generate a realistic multi-page scanned (image-only) PDF handbook.

Every page is rendered as a raster image and compiled into a PDF with zero
embedded text layer, simulating a scanned physical document for OCR.
"""

from __future__ import annotations

import os
import random
import textwrap
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont

from src.config import PDF_PATH

PAGE_WIDTH = 1654  # A4 at ~200 DPI
PAGE_HEIGHT = 2339
MARGIN_X = 130

HEADER_TEXT = "MERIDIAN CLOUD SYSTEMS — INTERNAL OPERATIONS HANDBOOK (REV 4.2)"
FOOTER_TEXT = "CONFIDENTIAL | Document ID: MCS-OPS-2026 | Internal Engineering Use Only"
DUPLICATE_BANNER = (
    "NOTICE: All production changes require an approved Change Ticket (CHG-ID) "
    "and dual engineer sign-off before execution."
)

PAGES_CONTENT: List[Dict[str, Any]] = [
    {
        "page": 1,
        "title": "1. Environments, Deployments & Change Freeze Windows",
        "sections": [
            (
                "1.1 Production & Staging Environments",
                "Meridian Cloud Systems operates three isolated deployment tiers: dev-sandbox, "
                "staging-eu (Frankfurt), and prod-us-east (Virginia). All production workloads run "
                "behind the Envoy edge proxy with TLS 1.3 enforced. Feature flags are managed in "
                "LaunchControl and require at least 15 minutes of canary observation at 5% traffic "
                "before promoting to 100%.",
            ),
            (
                "1.2 Deployment Windows & Change Freeze Policy",
                "Standard production deployments are permitted Monday through Thursday between "
                "08:00 UTC and 18:00 UTC. A mandatory Change Freeze applies every Friday after "
                "14:00 UTC, during all public holidays, and during the last five business days of "
                "each quarter. Emergency hotfixes during a Change Freeze require explicit approval "
                "from both the VP of Infrastructure and the on-call Incident Commander.",
            ),
            (
                "1.3 Rollback Thresholds",
                "Automated rollback triggers immediately if HTTP 5xx error rates exceed 1.5% over "
                "any rolling 3-minute window or if p99 API latency rises above 850 ms for more than "
                "5 minutes post-deploy. Manual rollbacks must be completed within 10 minutes using "
                'the command “mcs-deploy rollback --env prod-us-east --revision previous”.',
            ),
        ],
        "include_banner": True,
        "extra_duplicate_line": True,
    },
    {
        "page": 2,
        "title": "2. Incident Severity Levels & Escalation SLAs",
        "sections": [
            (
                "2.1 Severity Classification Matrix",
                "SEV-1 (Critical): Complete production outage, data corruption risk, or core "
                "authentication failure affecting more than 25,000 users or causing over $50,000/hour "
                "in revenue impact. Required acknowledgement SLA is 15 minutes, with a live war room "
                "bridge opened within 30 minutes and external status page updates every 30 minutes.",
            ),
            (
                "2.2 SEV-2, SEV-3, and SEV-4 Standards",
                "SEV-2 (High): Partial service degradation or single-region latency spike with no "
                "full outage; acknowledgement SLA is 30 minutes and status updates are sent hourly. "
                "SEV-3 (Medium): Non-critical bug with an available workaround; target resolution "
                "is within 3 business days. SEV-4 (Low): Cosmetic UI defects or minor internal tooling "
                "issues resolved during normal sprint cycles.",
            ),
            (
                "2.3 On-Call Escalation & Postmortems",
                "Primary alerts page the #oncall-core PagerDuty rotation. If unacknowledged after "
                "15 minutes for SEV-1, escalation routes automatically to the Staff SRE Secondary "
                "and Engineering Director. Every SEV-1 and SEV-2 incident requires a blameless "
                "postmortem published in Confluence within 48 hours of incident resolution.",
            ),
        ],
        "include_banner": True,
    },
    {
        "page": 3,
        "title": "3. API Gateway Rate Limiting & Quota Errors",
        "sections": [
            (
                "3.1 Token Bucket Limits & Throttling Tiers",
                "The Meridian API Gateway enforces a token bucket rate limiter per tenant API key. "
                "Standard Enterprise tenants receive a sustained quota of 300 requests per second "
                "and a burst ceiling of 1,200 requests per minute. Requests exceeding the bucket "
                "receive HTTP 429 with error code ERR-429-QUOTA and a Retry-After header specifying "
                "the cooldown delay in seconds.",
            ),
            (
                "3.2 Diagnosing ERR-429-QUOTA vs ERR-503-POOL-EXHAUSTED",
                "Do not confuse ERR-429-QUOTA with ERR-503-POOL-EXHAUSTED. ERR-429-QUOTA originates "
                "at the Envoy edge tier due to client request volume exceeding tenant limits, whereas "
                "ERR-503-POOL-EXHAUSTED originates inside upstream application pods when database "
                "connection pools saturate. Check the X-Meridian-Origin header to confirm the source.",
            ),
            (
                "3.3 Emergency Tenant Quota Boost",
                "When a legitimate enterprise customer experiences unexpected traffic spikes during a "
                "product launch, the on-call engineer may grant a temporary 4-hour quota boost up to "
                "2x the baseline limit by running “mcs-cli quota boost --tenant <tenant_id> --ttl 4h”. "
                "Any boost lasting longer than 4 hours requires Finance and Capacity Planning sign-off.",
            ),
        ],
        "include_banner": False,
    },
    {
        "page": 4,
        "title": "4. Database Failover, Read Replicas & Connection Pooling",
        "sections": [
            (
                "4.1 PostgreSQL Primary-Standby Topology",
                "Core transactional state is stored in PostgreSQL 16 clusters deployed across three "
                "Availability Zones in us-east-1. Synchronous streaming replication maintains a "
                "hot standby with a Recovery Point Objective (RPO) of 5 seconds and a target Recovery "
                "Time Objective (RTO) of 90 seconds. Read-only analytics queries must target the "
                "read-replica endpoint db-ro.internal rather than the primary writer.",
            ),
            (
                "4.2 PgBouncer Connection Pool & Saturation Recovery",
                "Application microservices connect through PgBouncer in transaction pooling mode, "
                "capped at 80 server connections per pod and 2,400 total active connections per cluster. "
                "If ERR-503-POOL-EXHAUSTED spikes, inspect pg_stat_activity for idle-in-transaction "
                "sessions older than 60 seconds and terminate blocked queries before scaling pods.",
            ),
            (
                "4.3 Manual Failover Procedure",
                "If automated Patroni leader election fails during a primary AZ outage, promote the "
                "healthiest synchronous replica manually by verifying replication lag is under 10 MB "
                "and executing “pgctl promote --cluster prod-db-01 --confirm”. Immediately update "
                "the service discovery record and verify write health via synthetic canary probes.",
            ),
        ],
        "include_banner": True,
    },
    {
        "page": 5,
        "title": "5. Kubernetes Autoscaling & Pod OOM Troubleshooting",
        "sections": [
            (
                "5.1 Horizontal Pod Autoscaler (HPA) & Pod Disruption Budgets",
                "Production stateless services use Horizontal Pod Autoscaler targeting 65% average "
                "CPU utilization with a scale-up stabilization window of 30 seconds and a scale-down "
                "cooldown of 300 seconds. Every tier-1 deployment must define a PodDisruptionBudget "
                "with minAvailable set to 2 to prevent voluntary node drains from causing downtime.",
            ),
            (
                "5.2 Resolving OOMKilled (Exit Code 137) Crashes",
                "Pods terminated with reason OOMKilled and exit code 137 exceeded their cgroup memory "
                "limit. Engineers must capture a heap profile before increasing limits. Per Meridian "
                "cluster policy, container memory limits must never exceed 1.5x the memory request "
                "to prevent noisy-neighbor eviction cascades on shared worker nodes.",
            ),
            (
                "5.3 Critical Node Taints & Scheduling",
                "Dedicated payment and auth workloads run on high-memory nodes tainted with "
                "“workload=critical:NoSchedule”. Non-critical batch jobs and logging sidecars are "
                "prohibited from adding tolerations for this taint without Architecture Review approval.",
            ),
        ],
        "include_banner": False,
    },
    {
        "page": 6,
        "title": "6. Security, Secrets Rotation & Compromised Credentials",
        "sections": [
            (
                "6.1 HashiCorp Vault Leases & Key Rotation Cadence",
                "All database credentials are dynamically generated by HashiCorp Vault with a "
                "maximum lease TTL of 30 days. Service-to-service API keys rotate automatically every "
                "90 days, while root signing certificates rotate annually. Hardcoding static secrets "
                "in Git repositories or container environment files is strictly prohibited.",
            ),
            (
                "6.2 Compromised Credential & Breach Response Protocol",
                "If an API key with prefix mcs_live_ is suspected of leaking in public source code "
                "or logs, immediately revoke it using “vault-ops revoke --key-prefix mcs_live_” and "
                "rotate downstream webhook secrets. Any confirmed or suspected credential exposure "
                "must be reported to secops@meridian.internal within 45 minutes of discovery.",
            ),
            (
                "6.3 Privileged Access & Hardware MFA",
                "Production bastion SSH and AWS root console access require FIDO2 hardware security "
                "keys (YubiKey 5 series). SMS-based one-time passcodes are disabled across all "
                "engineering accounts, and temporary break-glass admin sessions auto-expire after 2 hours.",
            ),
        ],
        "include_banner": True,
    },
    {
        "page": 7,
        "title": "7. Backups, Disaster Recovery & Cold Archive Restores",
        "sections": [
            (
                "7.1 Backup Schedule & Retention Tiers",
                "Automated hourly incremental WAL snapshots stream continuously to the encrypted "
                "cross-region bucket s3://mcs-dr-vault-us-west using customer-managed KMS keys. "
                "Daily full database snapshots are retained in standard S3 for 35 days, after which "
                "monthly compliance snapshots transition to Glacier Deep Archive for 7 years.",
            ),
            (
                "7.2 Glacier Cold Archive Restore Timelines",
                "Restoring historical datasets from Glacier Deep Archive requires 12 hours using "
                "Standard retrieval or up to 48 hours using Bulk retrieval; Expedited retrieval is "
                "not supported for Deep Archive objects. Always verify archive integrity after "
                "staging by running “sha256sum --verify manifest.sha256” prior to database import.",
            ),
            (
                "7.3 Monthly Disaster Recovery Drills",
                "The Reliability Engineering team executes a full isolated DR restore drill on the "
                "second Tuesday of every month at 02:00 UTC. Restore metrics (actual RTO and RPO) "
                "are logged in the compliance ledger and audited quarterly by external SOC 2 assessors.",
            ),
        ],
        "include_banner": False,
    },
    {
        "page": 8,
        "title": "8. Customer SLA Guarantee & Credit Reimbursement Policy",
        "sections": [
            (
                "8.1 Monthly Uptime Guarantee & Credit Tiers",
                "Meridian Cloud Systems guarantees 99.95% monthly uptime for paid Enterprise API "
                "plans. If monthly availability falls below 99.95% but stays at or above 99.0%, "
                "affected customers qualify for a 10% service credit. Availability below 99.0% "
                "earns a 25% credit, and availability below 95.0% earns the maximum 50% credit.",
            ),
            (
                "8.2 SLA Credit Claim Process",
                "Customers must submit SLA credit requests through the billing portal within "
                "14 business days following official incident closure. Requests must include the "
                "incident reference ID and timestamped request logs. Approved credits apply "
                "exclusively to future monthly invoices and are never issued as cash refunds.",
            ),
            (
                "8.3 SLA Exclusions",
                "Downtime caused by scheduled maintenance windows announced at least 72 hours in "
                "advance, customer-side DNS misconfigurations, exceeded tenant rate limits "
                "(ERR-429-QUOTA), or force majeure upstream ISP failures is excluded from SLA "
                "uptime calculations.",
            ),
        ],
        "include_banner": False,
    },
]


def _load_fonts():
    """Load clean sans-serif fonts available on macOS with safe fallback."""
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    bold_candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    regular_path = next((p for p in candidates if os.path.exists(p)), None)
    bold_path = next((p for p in bold_candidates if os.path.exists(p)), regular_path)

    if regular_path:
        return {
            "header": ImageFont.truetype(regular_path, 22),
            "title": ImageFont.truetype(bold_path, 38),
            "heading": ImageFont.truetype(bold_path, 28),
            "body": ImageFont.truetype(regular_path, 26),
            "banner": ImageFont.truetype(bold_path, 23),
            "footer": ImageFont.truetype(regular_path, 21),
        }
    default = ImageFont.load_default()
    return {k: default for k in ("header", "title", "heading", "body", "banner", "footer")}


def _draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    font: ImageFont.FreeTypeFont,
    max_chars: int = 86,
    line_spacing: int = 12,
    fill: tuple = (25, 28, 34),
) -> int:
    lines = textwrap.wrap(text, width=max_chars)
    curr_y = y
    for line in lines:
        draw.text((x, curr_y), line, font=font, fill=fill)
        bbox = draw.textbbox((x, curr_y), line, font=font)
        curr_y += (bbox[3] - bbox[1]) + line_spacing
    return curr_y


def _render_page(
    page_spec: Dict[str, Any],
    total_pages: int,
    fonts: Dict[str, Any],
    rng: random.Random,
) -> Image.Image:
    # Subtle off-white scanned paper background
    img = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), color=(251, 250, 246))
    draw = ImageDraw.Draw(img)

    # Header
    draw.text((MARGIN_X, 75), HEADER_TEXT, font=fonts["header"], fill=(90, 96, 108))
    draw.line([(MARGIN_X, 118), (PAGE_WIDTH - MARGIN_X, 118)], fill=(170, 176, 188), width=2)

    y = 175
    y = _draw_wrapped_text(
        draw,
        page_spec["title"],
        MARGIN_X,
        y,
        fonts["title"],
        max_chars=54,
        line_spacing=14,
        fill=(18, 38, 72),
    )
    y += 30

    for heading, body in page_spec["sections"]:
        y = _draw_wrapped_text(
            draw,
            heading,
            MARGIN_X,
            y,
            fonts["heading"],
            max_chars=66,
            line_spacing=10,
            fill=(32, 66, 118),
        )
        y += 10
        y = _draw_wrapped_text(
            draw,
            body,
            MARGIN_X,
            y,
            fonts["body"],
            max_chars=82,
            line_spacing=14,
            fill=(28, 31, 37),
        )
        y += 34

    if page_spec.get("extra_duplicate_line"):
        dup_note = "Standard production deployments are permitted Monday through Thursday between 08:00 UTC and 18:00 UTC."
        y = _draw_wrapped_text(
            draw,
            dup_note,
            MARGIN_X,
            y,
            fonts["body"],
            max_chars=82,
            line_spacing=14,
            fill=(55, 60, 70),
        )
        y += 28

    if page_spec.get("include_banner"):
        box_top = y + 10
        box_bottom = box_top + 115
        draw.rectangle(
            [(MARGIN_X, box_top), (PAGE_WIDTH - MARGIN_X, box_bottom)],
            outline=(140, 100, 40),
            width=2,
            fill=(247, 242, 232),
        )
        _draw_wrapped_text(
            draw,
            DUPLICATE_BANNER,
            MARGIN_X + 22,
            box_top + 22,
            fonts["banner"],
            max_chars=78,
            line_spacing=10,
            fill=(95, 62, 18),
        )

    footer_y = PAGE_HEIGHT - 130
    draw.line([(MARGIN_X, footer_y - 18), (PAGE_WIDTH - MARGIN_X, footer_y - 18)], fill=(170, 176, 188), width=2)
    draw.text((MARGIN_X, footer_y), FOOTER_TEXT, font=fonts["footer"], fill=(95, 102, 114))

    page_num = page_spec["page"]
    page_label = f"Page {page_num} of {total_pages}"
    draw.text((PAGE_WIDTH - MARGIN_X - 140, footer_y), page_label, font=fonts["footer"], fill=(95, 102, 114))

    angle = rng.uniform(-0.22, 0.22)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(251, 250, 246))
    return img


def generate_scanned_pdf(output_path: Path = PDF_PATH, force: bool = False) -> Path:
    """Create the multi-page image-only scanned PDF if missing or forced."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        return output_path

    fonts = _load_fonts()
    rng = random.Random(42)
    total_pages = len(PAGES_CONTENT)
    rendered_pages = [_render_page(spec, total_pages, fonts, rng) for spec in PAGES_CONTENT]

    first_page, rest = rendered_pages[0], rendered_pages[1:]
    first_page.save(
        output_path,
        "PDF",
        resolution=200.0,
        save_all=True,
        append_images=rest,
    )
    return output_path


if __name__ == "__main__":
    path = generate_scanned_pdf(force=True)
    print(f"Generated image-only scanned PDF at: {path} ({len(PAGES_CONTENT)} pages)")
