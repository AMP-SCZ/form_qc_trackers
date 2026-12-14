"""Load combined (wide) form data straight from the forms DB.

load_combined(tp, network) returns the same table that
pd.read_csv(AMPSCZ-combined-redcap_<tp>_<network>-day1to1.csv,
            keep_default_na=False) used to return.
"""
import io
import os
import re
import json
import warnings
from collections import OrderedDict

import pandas as pd
import psycopg2

warnings.filterwarnings('ignore', message='pandas only support SQLAlchemy')

BOOL_COLS = ['recruited', 'removed', 'converted']


def _connect():
    """DB URL lookup order:
    1. QC_DB_URI environment variable
    2. file qc_db_uri.txt in paths.dependencies_path (from config.json)
    3. "db_uri" in config.json (avoid: config.json is tracked by git)"""
    uri = os.environ.get('QC_DB_URI')
    config = {}
    if not uri:
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        config_path = os.path.join(root, 'config.json')
        if os.path.exists(config_path):
            with open(config_path) as f:
                config = json.load(f)
        dep_dir = config.get('paths', {}).get('dependencies_path', '')
        path = os.path.join(dep_dir, 'qc_db_uri.txt')
        if dep_dir and os.path.exists(path):
            with open(path) as f:
                uri = f.read().strip()
    if not uri:
        uri = config.get('db_uri')
    if not uri:
        raise RuntimeError("DB URL not found: put it in "
                           "<dependencies_path>/qc_db_uri.txt")
    return psycopg2.connect(uri)


def _to_text(df):
    """NULL -> '', everything else -> str, whole-number floats lose '.0'."""
    df = df.astype(object).where(df.notna(), '').astype(str)
    return df.replace(r'^(-?\d+)\.0+$', r'\1', regex=True)


# Formatting rules per REDCap validation type, matching the combined CSVs.
# Only values that match a pattern are changed; anything else is left as is.
_TYPE_RULES = {
    'date_ymd': [
        (r'^(\d{4}-\d{2}-\d{2})T00:00:00$', r'\1'),
    ],
    'datetime_ymd': [
        (r'^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}):00$', r'\1 \2'),
        (r'^(\d{4}-\d{2}-\d{2})$', r'\1 00:00'),
    ],
    'time': [
        (r'^\d{4}-\d{2}-\d{2}T(\d{2}:\d{2}):00$', r'\1'),
        (r'^(\d{2}:\d{2}):00$', r'\1'),
    ],
}

_FIELD_TYPES = None


def _field_types(conn):
    """{validation type: set of field names}, read once per run."""
    global _FIELD_TYPES
    if _FIELD_TYPES is None:
        cur = conn.cursor()
        cur.execute("""
            SELECT field_name, field_type,
                   text_validation_type_or_show_slider_number
            FROM forms.data_dictionary
        """)
        types = {t: set() for t in _TYPE_RULES}
        types['calc'] = set()
        for field, ftype, vtype in cur.fetchall():
            if vtype in _TYPE_RULES:
                types[vtype].add(field)
            if ftype == 'calc':
                types['calc'].add(field)
        _FIELD_TYPES = types
    return _FIELD_TYPES


def _clean_float(v):
    """'7.3999999999999995' -> '7.4' (15 significant digits, like the CSV).
    Values that need all 15+ digits (e.g. 1/3) are left unchanged."""
    if len(v) < 16:
        return v
    try:
        f = float(v)
    except ValueError:
        return v
    t = format(f, '.15g')
    if 'e' in t or 'n' in t:
        return v
    digits = t.replace('-', '').replace('.', '').lstrip('0')
    return t if len(digits) < 15 else v


def _format_by_type(df, field_types):
    for vtype, rules in _TYPE_RULES.items():
        cols = [c for c in df.columns if c in field_types[vtype]]
        for pattern, repl in rules:
            if cols:
                df[cols] = df[cols].replace(pattern, repl, regex=True)
    return df


def _form_data(conn, net_db, tp_db):
    cur = conn.cursor()
    # Same query as Dheshan's export_combined_csv_v2.py, so rows come back
    # in the same order
    cur.execute("""
        SELECT f.subject_id, f.form_data
        FROM forms.forms f
        INNER JOIN subjects s ON f.subject_id = s.id
        INNER JOIN site ON s.site_id = site.id
        WHERE f.event_name LIKE %s
          AND site.network_id = %s
    """, (f'%%{tp_db}_arm%%', net_db))
    per_subject = {}
    for sub, data in cur.fetchall():
        if isinstance(data, str):
            data = json.loads(data)
        merged = per_subject.setdefault(sub, {})
        # Dheshan's rule: the first non-empty value wins
        for key, value in data.items():
            if merged.get(key) is None:
                merged[key] = value
    if not per_subject:
        return None
    df = _to_text(pd.DataFrame.from_dict(per_subject, orient='index'))
    df = df.replace({'True': '1', 'False': '0', 'None': ''})
    return _format_by_type(df, _field_types(conn))


def _subject_columns(conn, tp_db):
    def q(sql, params=None):
        return (pd.read_sql(sql, conn, params=params)
                .drop_duplicates('subject_id').set_index('subject_id'))

    arms = (f'{tp_db}_arm_1', f'{tp_db}_arm_2')
    parts = [
        q("""SELECT subject_id, recruited, recruitment_status,
                    recruitment_status_v2
             FROM forms_derived.recruitment_status"""),
        q("""SELECT subject_id, removed, removed_date,
                    removed_event AS removed_visit, removed_info_source
             FROM forms_derived.subject_removed"""),
        q("""SELECT subject_id, converted, converted_visit, conversion_date
             FROM forms_derived.conversion_status"""),
        q("""SELECT subject AS subject_id, cohort, age AS age_at_consent, gender
             FROM forms_derived.filters"""),
        q("""SELECT subject_id, timepoint AS visit_status
             FROM forms_derived.subject_visit_status"""),
        q("""SELECT subject_id, completed_timepoint AS visit_completed
             FROM forms_derived.subject_visit_completed"""),
        q("""SELECT subject_id, saliva_vial_count, blood_vial_count
             FROM forms_derived.subject_vials_count
             WHERE timepoint IN (%s, %s, %s)""", (tp_db,) + arms),
        q("""SELECT subject_id, time_fasting
             FROM forms_derived.subject_time_fasting
             WHERE event_name = %s""", (tp_db,)),
    ]
    parts = [p for p in parts if not p.empty]   # skip tables with no rows for this tp
    out = pd.concat(parts, axis=1)

    removed = out['removed'] == True
    converted = out['converted'] == True

    # visit_status_string: removed > converted > short visit name (verified)
    short = (out['visit_status'].fillna('')
             .replace({'screening': 'screen', 'baseline': 'baseln'})
             .str.replace('_', '', regex=False))
    out['visit_status_string'] = short.where(~converted, 'converted') \
                                      .where(~removed, 'removed')
    out['visit_started'] = out['visit_status']

    bools = out[BOOL_COLS].apply(
        lambda s: s.map({True: 'true', False: 'false'}))
    out = _to_text(out.drop(columns=BOOL_COLS))
    for c in BOOL_COLS:
        out[c] = bools[c].fillna('')
    return out


def load_combined(tp, network):
    """Return the same table pd.read_csv(combined csv) used to give."""
    tp_db = tp.replace('month', 'month_').replace('floating', 'floating_forms')
    net_db = network.replace('PRONET', 'ProNET')

    conn = _connect()
    try:
        df = _form_data(conn, net_db, tp_db)
        if df is None:
            # Fail loudly: an empty load would mark open flags as resolved.
            raise RuntimeError(f"No DB rows for {tp} / {network}")
        derived = _subject_columns(conn, tp_db)
    finally:
        conn.close()

    # Subject-level columns win over same-named form fields (e.g. gender)
    form_gender = df['gender'] if 'gender' in df.columns else None
    df = df.drop(columns=[c for c in derived.columns if c in df.columns])
    df = df.join(derived, how='left')
    df[derived.columns] = df[derived.columns].fillna('')
    # gender: filters.gender if present, otherwise the form's own value
    if form_gender is not None and 'gender' in df.columns:
        df['gender'] = df['gender'].where(df['gender'] != '', form_gender)
    for c in ['saliva_vial_count', 'blood_vial_count']:
        if c in df.columns:
            df[c] = df[c].replace('', '0')
    df = df.sort_index()          # same row order as the CSV: sorted by subject ID
    df = df.copy()
    df.insert(0, 'subjectid', df.index)
    df['subject_id'] = df['subjectid']
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Drop-in replacement for pd.read_csv on combined CSV paths
# ---------------------------------------------------------------------------
_PATTERNS = [
    # AMPSCZ-combined-redcap_month_1_ProNET-day1to1.csv
    re.compile(r'AMPSCZ-combined-redcap_(?P<tp>.+)_(?P<net>ProNET|PRONET|PRESCIENT)'
               r'-day1to1\.csv$'),
    # combined-PRONET-month_1-day1to1.csv (older naming)
    re.compile(r'combined-(?P<net>ProNET|PRONET|PRESCIENT)-(?P<tp>.+)-day1to1\.csv$'),
]
_CACHE = OrderedDict()
_CACHE_SIZE = 4


def _parse_combined_path(path):
    name = os.path.basename(str(path))
    for pat in _PATTERNS:
        m = pat.search(name)
        if m:
            tp = m.group('tp').replace('floating_forms', 'floating')
            tp = tp.replace('month_', 'month')
            net = 'PRONET' if m.group('net').upper() == 'PRONET' else 'PRESCIENT'
            return tp, net
    return None


def _combined_csv_text(tp, network):
    key = (tp, network)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    buf = io.StringIO()
    load_combined(tp, network).to_csv(buf, index=False)
    text = buf.getvalue()
    _CACHE[key] = text
    if len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return text


def _use_csv():
    """Set QC_DATA_SOURCE=csv to read the old combined CSVs from disk
    instead of the DB (for comparison runs or as an emergency fallback)."""
    return os.environ.get('QC_DATA_SOURCE', 'db').strip().lower() == 'csv'


def read_combined(path, *args, **kwargs):
    """Use exactly like pd.read_csv. Combined-CSV paths are served from the
    DB (same columns, same values); any other path is read from disk."""
    parsed = _parse_combined_path(path)
    if parsed is None or _use_csv():
        return pd.read_csv(path, *args, **kwargs)
    tp, network = parsed
    return pd.read_csv(io.StringIO(_combined_csv_text(tp, network)),
                       *args, **kwargs)


def combined_exists(path):
    """Replacement for os.path.exists on combined-CSV paths: those are
    served from the DB, so they always 'exist'. Other paths are checked
    on disk as usual."""
    if _parse_combined_path(path) is not None and not _use_csv():
        return True
    return os.path.exists(path)