"""Small synthetic dataset in the raw CERT format, with injected insiders.

Used by the tests, by CI and for a quick demo without the real (licensed) data.
Every file has the same columns as the CERT release, so the real pipeline runs on it unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import RAW_COLUMNS

ROLES = [("ITAdmin", "Information Technology", "IT Support"), ("Engineer", "Research and Engineering", "Software"),
         ("Salesman", "Sales and Marketing", "Sales"), ("Accountant", "Finance", "Accounting"),
         ("HR Specialist", "Administration", "Human Resources"), ("Technician", "Manufacturing", "Assembly")]

# insider behaviour -> CERT scenario number it imitates
KINDS: dict[str, int] = {"usb_leak": 1, "job_usb": 2, "email_leak": 4}


def make_demo_data(path: str | Path, n_users: int = 120, n_days: int = 200, seed: int = 0) -> Path:
    """Write logon/device/file/email/http CSVs plus answers/ for a fake organisation.

    Four users are insiders; each acts maliciously on 4 days inside the last 30% of the period,
    so malicious days fall into the validation/test part of a chronological split.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    users = [f"U{i:04d}" for i in range(n_users)]
    start = pd.Timestamp("2010-01-04")
    insiders = {users[5]: "usb_leak", users[17]: "job_usb", users[33]: "email_leak", users[60 % n_users]: "usb_leak"}
    late = np.arange(int(n_days * 0.7), n_days)
    mal_days = {u: set(rng.choice(late, 4, replace=False).tolist()) for u in insiders}

    rows: dict[str, list[list[str]]] = {k: [] for k in RAW_COLUMNS}
    answers: dict[str, list[str]] = {}
    eid = 0

    def ts(day: int, hour: float) -> str:
        hour = min(max(hour, 0.0), 23.99)
        return (start + pd.Timedelta(days=int(day), hours=float(hour))).strftime("%m/%d/%Y %H:%M:%S")

    for ui, u in enumerate(users):
        habit = rng.uniform(0.5, 2.0)
        pc = f"PC-{ui:04d}"
        for d in range(n_days):
            if (start + pd.Timedelta(days=d)).weekday() >= 5 and rng.random() < 0.9:
                continue
            kind = insiders.get(u)
            mal = kind is not None and d in mal_days[u]
            today: list[tuple[str, list[str]]] = []
            h0 = rng.normal(8.5, 0.5)
            # benign but unusual days (backups, deadlines, trips) make the task realistic: they are false alarms
            spike = None if mal or rng.random() > 0.03 else rng.choice(["usb", "late", "mail"])
            if spike == "late":
                today.append(("logon", ["", ts(d, 20.5), u, pc, "Logon"]))
            today.append(("logon", ["", ts(d, h0), u, pc, "Logon"]))
            today.append(("logon", ["", ts(d, h0 + 9), u, pc, "Logoff"]))
            if mal and kind in ("usb_leak", "email_leak"):
                other = f"PC-{(ui + 7) % n_users:04d}"
                today.append(("logon", ["", ts(d, 23.5), u, other, "Logon"]))
            n_usb = rng.poisson(0.2 * habit + (6 if mal and kind in ("usb_leak", "job_usb") else 0)
                                + (4 if spike == "usb" else 0))
            for _ in range(n_usb):
                h = 23.6 if mal and kind == "usb_leak" else h0 + rng.uniform(0, 8)
                today.append(("device", ["", ts(d, h), u, pc, "R:\\", "Connect"]))
            n_file = rng.poisson(3 * habit + (40 if mal and kind in ("usb_leak", "job_usb") else 0)
                                 + (25 if spike == "usb" else 0))
            for _ in range(n_file):
                to_usb = (mal and kind in ("usb_leak", "job_usb")) or spike == "usb" or rng.random() < 0.03
                today.append(("file", ["", ts(d, h0 + rng.uniform(0, 8)), u, pc, "C:\\doc.docx",
                                       "File Copy" if to_usb else "File Open", str(to_usb), "False", "x"]))
            for _ in range(rng.poisson(5 * habit + (10 if mal and kind == "email_leak" else 0)
                                       + (12 if spike == "mail" else 0))):
                ext = (mal and kind == "email_leak") or (spike == "mail" and rng.random() < 0.7) or rng.random() < 0.15
                att = "C:\\f.zip(2000)" if (ext and mal) or rng.random() < 0.1 else ""
                today.append(("email", ["", ts(d, h0 + rng.uniform(0, 8)), u, pc,
                                        "x@gmail.com" if ext else "a@dtaa.com", "", "", f"{u}@dtaa.com", "Send",
                                        str(int(rng.integers(1_000, 50_000))), att, "x"]))
            for _ in range(rng.poisson(20 * habit)):
                today.append(("http", ["", ts(d, h0 + rng.uniform(0, 8)), u, pc, "http://news.com/a", "WWW Visit", "x"]))
            if mal and kind == "job_usb":
                for _ in range(8):
                    today.append(("http", ["", ts(d, 12), u, pc, "http://www.indeed.com/jobs", "WWW Visit", "x"]))
            if mal and kind == "usb_leak":
                for _ in range(5):
                    today.append(("http", ["", ts(d, 23.7), u, pc, "http://wikileaks.org/up", "WWW Upload", "x"]))
            for table, r in today:
                eid += 1
                r[0] = f"{{E{eid:07d}}}"
                rows[table].append(r)
                if mal and rng.random() < 0.6:
                    answers.setdefault(u, []).append(",".join([table, *r]))

    for table, cols in RAW_COLUMNS.items():
        pd.DataFrame(rows[table], columns=cols).to_csv(path / f"{table}.csv", index=False)

    ans_dir = path / "answers"
    ins = []
    for u, lines in answers.items():
        scenario = KINDS[insiders[u]]
        sdir = ans_dir / f"demo-{scenario}"
        sdir.mkdir(parents=True, exist_ok=True)
        details = f"demo-{scenario}-{u}.csv"
        (sdir / details).write_text("\n".join(lines) + "\n", encoding="utf-8")
        ins.append({"dataset": "demo", "scenario": scenario, "details": details, "user": u, "start": "", "end": ""})
    pd.DataFrame(ins).to_csv(ans_dir / "insiders.csv", index=False)

    ldap_dir = path / "LDAP"
    ldap_dir.mkdir(exist_ok=True)
    ldap = pd.DataFrame([{"employee_name": f"Employee {i}", "user_id": u, "email": f"{u}@dtaa.com",
                          "role": ROLES[i % len(ROLES)][0], "business_unit": "1",
                          "functional_unit": ROLES[i % len(ROLES)][1], "department": ROLES[i % len(ROLES)][2],
                          "team": f"Team {i % 9 + 1}", "supervisor": "Manager"} for i, u in enumerate(users)])
    ldap.to_csv(ldap_dir / f"{start:%Y-%m}.csv", index=False)
    return path
