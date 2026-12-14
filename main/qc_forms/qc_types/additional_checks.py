
import re
import pandas as pd

from qc_forms.form_check import FormCheck


REPORT_NAME = "Additional QC Checks"


class ImmigrationChecks(FormCheck):
    """PRESCIENT baseline immigration consistency review."""

    REQUIRED_VARS = [
        "chrdemo_country_situation",
        "chrpps_fres",
        "chrpps_mres",
        "chrdemo_cob",
        "chrdemo_current_country",
    ]

    MESSAGES = {
        "A1": (
            "Participant is coded as non-immigrant, but was born "
            "in the current country and at least one parent appears "
            "to have been born abroad. Please review the coding."
        ),
        "A2": (
            "Participant is coded as non-immigrant, but their "
            "country of birth differs from the current country "
            "and at least one parent appears to have been born abroad. "
            "Please review the coding."
        ),
        "B1": (
            "Participant is coded as second-generation, but both "
            "parents appear to be local and the participant was "
            "born in the current country. Please review the coding."
        ),
        "B2": (
            "Participant is coded as second-generation, but both "
            "parents appear to be local and the participant was "
            "born outside the current country. Please review the coding."
        ),
        "C": (
            "Participant is coded as an immigrant, but both "
            "parents appear to be local. Please confirm whether "
            "this represents an expatriate situation or a coding error."
        ),
    }

    def __init__(self, df, timepoint, network, form_check_info):
        super().__init__(timepoint, network, form_check_info)
        self._run(df)

    def __call__(self):
        return self.final_output_list

    def _run(self, df):
        if self.network != "PRESCIENT" or self.timepoint != "baseline":
            return

        required = [
            "subjectid",
            "visit_status_string",
            "recruitment_status_v2",
        ] + self.REQUIRED_VARS

        missing = [v for v in required if v not in df.columns]
        if missing:
            raise ValueError(f"Immigration QC missing columns: {missing}")

        numeric = df[self.REQUIRED_VARS[:3]].apply(
            pd.to_numeric, errors="coerce"
        )

        situation = numeric["chrdemo_country_situation"]
        father = numeric["chrpps_fres"]
        mother = numeric["chrpps_mres"]

        condition_a = (
            (situation == 1)
            & ((father == 1) | (mother == 1))
        )

        condition_b = (
            (situation == 4)
            & (father == 0)
            & (mother == 0)
        )

        condition_c = (
            situation.isin([2, 3])
            & (father == 0)
            & (mother == 0)
        )

        var_forms = self.grouped_vars.get("var_forms", {})

        forms = list(dict.fromkeys(
            var_forms.get(v)
            for v in self.REQUIRED_VARS
            if var_forms.get(v)
        ))

        if not forms:
            raise ValueError("Immigration QC: source forms not found")

        flagged_count = 0

        for position, row in enumerate(df.itertuples(index=False)):
            if not (
                condition_a.iloc[position]
                or condition_b.iloc[position]
                or condition_c.iloc[position]
            ):
                continue

            subject = str(row.subjectid).strip()
            info = self.subject_info.get(subject)

            if info is None:
                raise ValueError(
                    f"Immigration QC: {subject} missing from subject_info"
                )

            if str(info.get("inclusion_status", "")).lower() != "included":
                continue

            cob = str(getattr(row, "chrdemo_cob", "")).strip()
            current = str(
                getattr(row, "chrdemo_current_country", "")
            ).strip()

            missing_country = (
                cob.lower() in {"", "nan", "none", "null"}
                or current.lower() in {"", "nan", "none", "null"}
            )

            if condition_a.iloc[position]:
                category = "A1" if cob == current else "A2"
            elif condition_b.iloc[position]:
                category = "B1" if cob == current else "B2"
            else:
                category = "C"

            if missing_country and category in {"A1", "A2", "B1", "B2"}:
                message = (
                    "Potential immigration/generation inconsistency: "
                    f"country situation = {row.chrdemo_country_situation}, "
                    f"father code = {row.chrpps_fres}, "
                    f"mother code = {row.chrpps_mres}. "
                    "Country of birth or current country is missing. "
                    "Please review the coding."
                )
            else:
                message = self.MESSAGES[category]

            output = self.create_row_output(
                row,
                forms,
                self.REQUIRED_VARS,
                message,
                {
                    "reports": [REPORT_NAME],
                    "nda_excluder": False,
                    "priority": False,
                },
            )

            if output["reports"]:
                self.final_output_list.append(output)
                flagged_count += 1

        print(
            f"[Additional QC] Immigration: "
            f"{flagged_count} tracker flags"
        )


class FloatingFormGapChecks(FormCheck):
    """PRESCIENT floating-form interval gap review."""

    FORMS = {
        "Resource Use Log": (
            "chrrul_resource", "_on", "_off"
        ),
        "Psychosocial Treatment": (
            "chrpsychsoc_treat", "_onset", "_offset"
        ),
    }

    UNKNOWN_DATE = "1903-03-03"

    def __init__(self, df, timepoint, network, form_check_info):
        super().__init__(timepoint, network, form_check_info)
        self._run(df)

    def __call__(self):
        return self.final_output_list

    @staticmethod
    def _has_value(value):
        if pd.isna(value):
            return False
        return str(value).strip().lower() not in {
            "", "nan", "null", "na", "n/a", "nat"
        }

    @staticmethod
    def _parse_date(value):
        if not FloatingFormGapChecks._has_value(value):
            return pd.NaT

        return pd.to_datetime(
            str(value).strip(),
            errors="coerce",
            utc=True,
        )

    @staticmethod
    def _discover_slots(columns, prefix):
        pattern = re.compile(
            rf"^{re.escape(prefix)}(\d+)_",
            re.IGNORECASE,
        )
        return sorted({
            int(match.group(1))
            for col in columns
            if (match := pattern.match(str(col)))
        })

    def _extract_entries(
        self, row, columns, prefix,
        start_suffix, end_suffix, numbers
    ):
        entries = []
        count = 0

        for number in numbers:
            slot_prefix = f"{prefix}{number}_"
            slot_columns = [
                col for col in columns
                if col.startswith(slot_prefix)
            ]

            if any(self._has_value(row[col]) for col in slot_columns):
                count += 1

            start_var = f"{prefix}{number}{start_suffix}"
            end_var = f"{prefix}{number}{end_suffix}"

            start = self._parse_date(row.get(start_var, ""))
            end = self._parse_date(row.get(end_var, ""))

            if pd.isna(start):
                continue

            entries.append({
                "number": number,
                "start": start,
                "end": end,
                "start_var": start_var,
                "end_var": end_var,
            })

        return entries, count

    @staticmethod
    def _find_gaps(entries):
        if len(entries) < 2:
            return []

        today = pd.Timestamp.now(tz="UTC").normalize()
        prepared = []

        for entry in entries:
            item = entry.copy()
            if pd.isna(item["end"]):
                item["end"] = today
            prepared.append(item)

        prepared.sort(key=lambda item: item["start"])
        merged = []

        for entry in prepared:
            if not merged:
                merged.append(entry.copy())
                continue

            previous = merged[-1]

            if entry["start"] <= previous["end"]:
                if entry["end"] > previous["end"]:
                    previous["end"] = entry["end"]
                    previous["end_var"] = entry["end_var"]
                    previous["number"] = entry["number"]
            else:
                merged.append(entry.copy())

        gaps = []

        for previous, following in zip(merged, merged[1:]):
            gap_days = (
                following["start"] - previous["end"]
            ).days

            # Original condition remains unchanged.
            if gap_days > 1:
                gaps.append({
                    "start": previous["end"].strftime("%Y-%m-%d"),
                    "end": following["start"].strftime("%Y-%m-%d"),
                    "days": gap_days,
                    "previous_var": previous["end_var"],
                    "next_var": following["start_var"],
                })

        return gaps

    # -------------------------------------------------------
    # NEW: Message instruction for unknown boundary dates.
    # Does not modify the gap detection condition.
    # -------------------------------------------------------

    @staticmethod
    def _date_instruction(variable, date_type, prefix):
        match = re.match(
            rf"^{re.escape(prefix)}(\d+)_",
            variable
        )

        if match:
            record_number = match.group(1)
            record_text = f"record {record_number}"
        else:
            record_text = "the affected record"

        return (
            f"Please verify and update the correct {date_type} "
            f"date for {record_text}. "
            "If the date is genuinely unknown, please confirm."
        )

    def _gap_instruction(
        self, gaps, prefix, start_suffix, end_suffix
    ):
        unknown_fields = []

        for gap in gaps:
            if gap["start"] == self.UNKNOWN_DATE:
                unknown_fields.append(
                    (gap["previous_var"], "offset")
                )

            if gap["end"] == self.UNKNOWN_DATE:
                unknown_fields.append(
                    (gap["next_var"], "onset")
                )

        # If no unknown boundary dates exist, use original text.
        if not unknown_fields:
            return "Please review whether any records are missing."

        # Remove duplicate variables while preserving order.
        unknown_fields = list(dict.fromkeys(unknown_fields))

        instructions = [
            self._date_instruction(
                variable,
                date_type,
                prefix
            )
            for variable, date_type in unknown_fields
        ]

        return " ".join(instructions)

    def _run(self, df):
        if self.network != "PRESCIENT" or self.timepoint != "floating":
            return

        required = [
            "subjectid",
            "visit_status_string",
            "recruitment_status_v2",
        ]

        missing = [v for v in required if v not in df.columns]

        if missing:
            raise ValueError(f"Floating Gap QC missing columns: {missing}")

        columns = list(df.columns)
        var_forms = self.grouped_vars.get("var_forms", {})

        for form_label, (
            prefix, start_suffix, end_suffix
        ) in self.FORMS.items():

            numbers = self._discover_slots(columns, prefix)

            if not numbers:
                raise ValueError(
                    f"Floating Gap QC: no {form_label} slots found"
                )

            candidates = {}

            for position, source_row in df.iterrows():
                subject = str(source_row["subjectid"]).strip()

                if subject.lower() in {"", "nan", "none", "null"}:
                    continue

                entries, count = self._extract_entries(
                    source_row,
                    columns,
                    prefix,
                    start_suffix,
                    end_suffix,
                    numbers,
                )

                if count == 0:
                    continue

                gaps = self._find_gaps(entries)

                candidate = {
                    "position": position,
                    "entries_count": count,
                    "gaps": gaps,
                }

                old = candidates.get(subject)

                if old is None or (
                    count, len(gaps)
                ) > (
                    old["entries_count"], len(old["gaps"])
                ):
                    candidates[subject] = candidate

            for subject, candidate in candidates.items():
                gaps = candidate["gaps"]

                if not gaps:
                    continue

                info = self.subject_info.get(subject)

                if info is None:
                    raise ValueError(
                        f"Floating Gap QC: {subject} missing "
                        "from subject_info"
                    )

                if str(
                    info.get("inclusion_status", "")
                ).lower() != "included":
                    continue

                position = candidate["position"]

                source_row = df.loc[position]
                row = next(
                    pd.DataFrame([source_row]).itertuples(index=False)
                )

                details = "; ".join(
                    (
                        f"{gap['previous_var']} = {gap['start']} "
                        f"to {gap['next_var']} = {gap['end']} "
                        f"({gap['days']} days)"
                    )
                    for gap in gaps
                )

                # NEW: Only the instruction changes.
                instruction = self._gap_instruction(
                    gaps,
                    prefix,
                    start_suffix,
                    end_suffix,
                )

                message = (
                    f"{form_label}: {len(gaps)} gap(s) detected "
                    f"between recorded periods: {details}. "
                    f"{instruction}"
                )

                # Original variable selection remains unchanged.
                variables = list(dict.fromkeys(
                    variable
                    for gap in gaps
                    for variable in (
                        gap["previous_var"],
                        gap["next_var"],
                    )
                ))

                first_var = f"{prefix}{numbers[0]}{start_suffix}"

                source_form = var_forms.get(first_var)

                if not source_form:
                    raise ValueError(
                        f"Floating Gap QC: no source form mapping "
                        f"for {first_var}"
                    )

                output = self.create_row_output(
                    row,
                    [source_form],
                    variables,
                    message,
                    {
                        "reports": [REPORT_NAME],
                        "nda_excluder": False,
                        "priority": False,
                    },
                )

                if output["reports"]:
                    self.final_output_list.append(output)

            print(
                f"[Additional QC] {form_label}: "
                f"{sum(bool(c['gaps']) for c in candidates.values())} "
                "candidate records with gaps"
            )

        print(
            f"[Additional QC] Floating gaps: "
            f"{len(self.final_output_list)} tracker flags"
        )
