"""Feature names, raw-log layouts and scenario knowledge shared across the package."""

from __future__ import annotations

# 21 behavioral user-day features built from the raw CERT logs.
FEATURES: list[str] = [
    "n_logon", "n_logon_ah", "n_pc", "n_usb", "n_usb_ah",
    "n_file", "n_file_ah", "n_file_usb",
    "n_email", "n_email_ah", "n_email_ext", "n_email_att", "email_kb",
    "n_http", "n_http_ah", "n_upload", "n_job", "n_cloud",
    "first_hour", "last_hour", "work_span",
]

# Time-of-day features: missing (no logon that day) is imputed, not zero-filled.
HOUR_FEATURES: list[str] = ["first_hour", "last_hour", "work_span"]
COUNT_FEATURES: list[str] = [f for f in FEATURES if f not in HOUR_FEATURES]

# Columns that must never be used as model input.
ID_COLUMNS: list[str] = ["user", "day"]
LABEL_COLUMNS: list[str] = ["label", "scenario"]

# Human-readable names, used in explanations and the UI.
NICE: dict[str, str] = {
    "n_logon": "logons",
    "n_logon_ah": "after-hours logons",
    "n_pc": "different PCs",
    "n_usb": "USB connections",
    "n_usb_ah": "after-hours USB connections",
    "n_file": "file operations",
    "n_file_ah": "after-hours file operations",
    "n_file_usb": "files copied to USB",
    "n_email": "emails sent",
    "n_email_ah": "after-hours emails",
    "n_email_ext": "emails to external addresses",
    "n_email_att": "emails with attachments",
    "email_kb": "email volume (KB)",
    "n_http": "web visits",
    "n_http_ah": "after-hours web visits",
    "n_upload": "web uploads",
    "n_job": "job-search site visits",
    "n_cloud": "cloud-storage / leak site visits",
    "first_hour": "first activity hour",
    "last_hour": "last activity hour",
    "work_span": "working-day length (h)",
}

# Activity domain of each feature (UI grouping, "log" label on reason cards).
DOMAIN: dict[str, str] = {
    "n_logon": "Logon", "n_logon_ah": "Logon", "n_pc": "Logon",
    "n_usb": "Device", "n_usb_ah": "Device",
    "n_file": "File", "n_file_ah": "File", "n_file_usb": "File",
    "n_email": "Email", "n_email_ah": "Email", "n_email_ext": "Email", "n_email_att": "Email", "email_kb": "Email",
    "n_http": "Web", "n_http_ah": "Web", "n_upload": "Web", "n_job": "Web", "n_cloud": "Web",
    "first_hour": "Logon", "last_hour": "Logon", "work_span": "Logon",
}

# Features that are characteristic of each CERT insider scenario (r4.2–r6.2 descriptions).
# Used to measure whether an explanation matches the true scenario (hypothesis H3).
SCENARIO_FEATURES: dict[int, set[str]] = {
    1: {"n_logon_ah", "n_usb", "n_usb_ah", "n_upload", "n_cloud", "last_hour", "n_http_ah", "work_span"},
    2: {"n_job", "n_usb", "n_file_usb", "n_usb_ah", "n_file"},
    3: {"n_pc", "n_logon_ah", "n_email_ext", "n_email", "n_email_att", "last_hour"},
    4: {"n_pc", "n_file", "n_email_ext", "n_email_att", "email_kb"},
    5: {"n_upload", "n_cloud", "n_file_usb", "n_usb"},
}

SCENARIO_NAMES: dict[int, str] = {
    1: "After-hours USB use and data upload before leaving",
    2: "Job search, then data theft via USB",
    3: "Disgruntled admin: keylogger and mass email from another PC",
    4: "Logs into other PCs and emails data to a personal address",
    5: "Data exfiltration to cloud storage after layoffs",
}

# Raw CSV layouts, used when a file has no header row.
RAW_COLUMNS: dict[str, list[str]] = {
    "logon": ["id", "date", "user", "pc", "activity"],
    "device": ["id", "date", "user", "pc", "file_tree", "activity"],
    "file": ["id", "date", "user", "pc", "filename", "activity", "to_removable_media",
             "from_removable_media", "content"],
    "email": ["id", "date", "user", "pc", "to", "cc", "bcc", "from", "activity", "size", "attachments", "content"],
    "http": ["id", "date", "user", "pc", "url", "activity", "content"],
}

DATE_FORMAT = "%m/%d/%Y %H:%M:%S"
JOB_PATTERN = r"job|career|indeed|monster|linkedin|glassdoor|hire|recruit"
CLOUD_PATTERN = r"dropbox|drive\.google|onedrive|box\.com|mega\.|wikileaks|mediafire|4shared"
