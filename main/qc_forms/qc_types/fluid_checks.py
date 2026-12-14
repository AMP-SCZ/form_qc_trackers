import pandas as pd
import math

import os
import sys
import json
parent_dir = "/".join(os.path.realpath(__file__).split("/")[0:-3])
sys.path.insert(1, parent_dir)

from utils.utils import Utils
from qc_forms.form_check import FormCheck
from analyze_flags.qc_dashboard.canonicalize import escape_specific_flag_value
from datetime import datetime

class FluidChecks(FormCheck):
    """
    QC Checks related to
    fluid biomarker forms
    """

    # Class-level registries persist across per-row instances so that
    # duplicate blood IDs / barcodes can be detected across subjects.
    # Maps value -> list of (subject, var, timepoint).
    _seen_blood_id_vals = {}
    _seen_blood_barcode_vals = {}

    def __init__(self, row, timepoint, network, form_check_info):
        super().__init__(timepoint, network, form_check_info)
        self.test_val = 0
        self.call_checks(row)
               
    def __call__(self):
        return self.final_output_list

    def call_checks(self, row):
        self.call_blood_checks(row)
        self.current_health_status_checks(row)
        
    def call_blood_checks(self,row):
        form = 'blood_sample_preanalytic_quality_assurance'
        blood_reports =  ['Main Report','Blood Report','Fluids Report']
        all_vol_vars = self.grouped_vars['blood_vars']['volume_variables']
        for vol_var in all_vol_vars:
            self.blood_vol_check(row,[form],[vol_var],{"reports":blood_reports})
        proc_time_vars = ['chrblood_wholeblood_freeze','chrblood_serum_freeze',
        'chrblood_plasma_freeze','chrblood_buffy_freeze']
        for proc_time_var in proc_time_vars:
            self.check_blood_freeze(row, [form], [proc_time_var],{"reports":blood_reports})
        self.cbc_differential_check(row)
        self.check_blood_date(row,[form],
        ['chrblood_drawdate','chrblood_labdate'], {"reports":blood_reports})
        self.check_blood_interview_date_gap(row)
        self.barcode_format_check(row)
        # PRESCIENT disabled per operator request 2026-04-30. PRONET
        # rows still run the cross-subject duplicate detector. To
        # re-enable PRESCIENT, remove the network guard.
        if self.network != 'PRESCIENT':
            self.cross_subject_blood_duplicate_check(row)

    # def cbc_differential_check(self,row):
    #     """Checks for additional errors in
    #     CBC with differntial form"""
    #     forms = ['cbc_with_differential']
    #     blood_reports = ['Main Report','Blood Report','Fluids Report']

    #     self.white_bc_check(row,forms,['chrcbc_wbcinrange',
    #     'chrcbc_wbcsum','chrcbc_wbc'],{"reports":blood_reports})
    #     self.cbc_compl_check(row,['cbc_with_differential'],
    #     ['cbc_with_differential_complete','chrblood_cbc'],
    #     {"reports":blood_reports,"affected_forms":
    #     ['cbc_with_differential','blood_sample_preanalytic_quality_assurance']})

    #     if self.network != 'PRESCIENT':
    #         self.cbc_unit_checks(row)

    
    def cbc_differential_check(self, row):
        """Check CBC values without site-specific conversions."""

        forms = ['cbc_with_differential']
        blood_reports = [
            'Main Report', 'Blood Report', 'Fluids Report'
        ]
        output_changes = {'reports': blood_reports}

        # Existing WBC differential consistency check
        self.white_bc_check(
            row, forms,
            ['chrcbc_wbcsum', 'chrcbc_wbc'],
            output_changes
        )

        # Existing CBC completion check
        self.cbc_compl_check(
            row, forms,
            ['cbc_with_differential_complete', 'chrblood_cbc'],
            {
                'reports': blood_reports,
                'affected_forms': [
                    'cbc_with_differential',
                    'blood_sample_preanalytic_quality_assurance'
                ]
            }
        )

        
        # CBC plausibility checks using original REDCap values.
        # No site-specific rules, conversions, or recalculations.

        if str(self.network).upper() == 'PRESCIENT':
            cbc_plausible_ranges = {
                # ENABLED FOR PRESCIENT
                'chrcbc_rbc': (2, 13),
                'chrcbc_mcv': (55, 110),
                'chrcbc_mpv': (4, 14),
                'chrcbc_platelets': (50, 700),
                'chrcbc_mch': (15, 40),  

            
                # DISABLED FOR PRESCIENT - pending review
                # 'chrcbc_hgb': (70, 200),     # 421 flags
                # 'chrcbc_hct': (20, 58),      # 1277 flags
                # 'chrcbc_mchc': (250, 370),   # 260 flags
            }

        elif str(self.network).upper() == 'PRONET':
            cbc_plausible_ranges = {
                # ENABLED FOR PRONET
                'chrcbc_hct': (20, 58),
                'chrcbc_mch': (15, 40),
                'chrcbc_rbc': (2, 13),
                'chrcbc_mcv': (55, 110),
                'chrcbc_mpv': (4, 14),
                'chrcbc_platelets': (50, 700),

                # DISABLED FOR PRONET - pending review
                # 'chrcbc_hgb': (70, 200),     # 1275 flags
                # 'chrcbc_mchc': (250, 370),   # 1297 flags
            }

        else:
            cbc_plausible_ranges = {}

        for var, (min_val, max_val) in cbc_plausible_ranges.items():
            self.cbc_plausible_range_check(
                row, forms, [var], output_changes,
                min_val=min_val,
                max_val=max_val
            )


    
    def _cbc_number(self, row, variable):
        """Read a valid number without treating missing codes as data."""
        raw = getattr(row, variable, None)

        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None

        if not math.isfinite(value):
            return None

        missing = {
            float(x) for x in self.missing_code_list
            if self.utils.can_be_float(x)
        }

        return None if value in missing else value




    def cbc_unit_checks(self, row):
        forms = ['cbc_with_differential']
        reports =  ['Main Report','Blood Report','Fluids Report']
        gt_unit_ranges = {'chrcbc_wbc':30,'chrcbc_neut':20,\
        'chrcbc_lymph':20,'chrcbc_eos':5,'chrcbc_monos':5,'chrcbc_baso':5}
        lt_unit_ranges = {'chrcbc_monos':0.1,
        #'chrcbc_hct':1
        }

        for var, value_range in gt_unit_ranges.items():
            self.cbc_range_check(row,forms, [var],
            {'reports':reports},[],True,gt = True, threshold=value_range)
        for var, value_range in lt_unit_ranges.items():
            self.cbc_range_check(row,forms, [var],
             {'reports':reports},[],True, gt = False, threshold=value_range)
    
    @FormCheck.standard_qc_check_filter 
    def check_blood_date(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=True
    ):
        """
        Function to check if the blood
        draw date is later than the date
        sent to lab.
        """

        drawdate = row.chrblood_drawdate
        labdate = row.chrblood_labdate
        if any((date in (self.missing_code_list +['']) or
        not self.utils.check_if_val_date_format(date, "%Y-%m-%d %H:%M")) for\
        date in [drawdate,labdate]):
            return
        if (datetime.strptime(drawdate,"%Y-%m-%d %H:%M") > 
        datetime.strptime(labdate,"%Y-%m-%d %H:%M")):
            return  f"Blood draw date ({drawdate}) is later than date sent to lab ({labdate})."

    @FormCheck.standard_qc_check_filter    
    def cbc_range_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=True, gt = True, threshold = 0
    ):
        cbc_var = all_vars[0]
        cbc_val = getattr(row, cbc_var)
        if (self.utils.can_be_float(cbc_val)
        and cbc_val not in self.utils.missing_code_set):            
            if ((gt == True and float(cbc_val) > threshold) or 
            (gt == False and float(cbc_val) < threshold)):
                return f'Incorrect units used ({cbc_var} = {cbc_val})'

   
    @FormCheck.standard_qc_check_filter
    def cbc_plausible_range_check(
        self, row, filtered_forms,
        all_vars, changed_output_vals,
        bl_filtered_vars=[],
        filter_excl_vars=True,
        min_val=None, max_val=None
    ):
        """
        Flag original CBC values outside the specified range.
        No site rules, conversions, or recalculations.
        """

        variable = all_vars[0]
        value = self._cbc_number(row, variable)

        if value is None:
            return

        if min_val <= value <= max_val:
            return

        return (
            f'Implausible CBC value '
            f'({variable} = {value:g}). '
            f'Expected range: {min_val}–{max_val}. '
            'Verify the original laboratory value and units.'
        )

        
    @FormCheck.standard_qc_check_filter    
    def blood_vol_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=True
    ):  
        vol_var = all_vars[0]
        if hasattr(row ,vol_var):
            vol = getattr(row,vol_var)
            if vol not in (self.missing_code_list+['']) and\
            self.utils.can_be_float(vol):
                if float(vol) <= 0:
                    return  f'Volume ({vol_var} = {vol}) is less than or equal to 0'
                elif float(vol) > 2:
                    return  f'Volume ({vol_var} = {vol}) is greater than 2'
            
    @FormCheck.standard_qc_check_filter 
    def check_blood_freeze(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=True
    ):    
        proc_time_var = all_vars[0]
        proc_time = getattr(row, proc_time_var)
        if (proc_time not in (self.missing_code_list+[''])
        and self.utils.can_be_float(proc_time) and float(proc_time) > 480):
            return  f'Processing time ({proc_time_var} = {proc_time}) is greater than 480'

    @FormCheck.standard_qc_check_filter 
    def white_bc_check(self,row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=True
    ): 
        if not any(x in (self.missing_code_list+[''])
        for x in [row.chrcbc_wbcsum,row.chrcbc_wbc]):
            if (self.utils.can_be_float(row.chrcbc_wbcsum)
            and self.utils.can_be_float(row.chrcbc_wbc)):
                wbc_sum = float(row.chrcbc_wbcsum)
                wbc = float(row.chrcbc_wbc)
                if abs(wbc_sum - wbc) > 0.25:
                    return (
                        f"WBC differential sum ({wbc_sum}) differs "
                        f"from total WBC ({wbc}) by more than "
                        f"0.25 K/µL."
                    )

    @FormCheck.standard_qc_check_filter
    def cbc_compl_check(self,row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=True
    ): 
        # First branch: CBC form NOT marked complete + EDTA tube WAS
        # sent + blood draw >5 days ago → missing CBC follow-up.
        if getattr(row, 'cbc_with_differential_complete') not in self.utils.all_dtype([2]):
            if (row.chrblood_cbc in self.utils.all_dtype([1]) and
            row.chrblood_interview_date not in (self.missing_code_list+[''])):
                time_since_blood = self.utils.find_days_between(str(row.chrblood_interview_date),
                str(datetime.today()))
                if time_since_blood > 5:
                    return ('Blood form indicates EDTA tube was sent to lab for CBC'
                    f', but CBC form has not been completed.')
        # Second branch: CBC form IS marked complete + not flagged
        # missing + blood form says tube NOT sent → contradictory
        # state. Release-hardening (RH-3): the outer condition
        # previously was a verbatim copy of the first branch
        # (`not in self.utils.all_dtype([2])`), making this elif
        # unreachable and silently suppressing this clinical-QC flag.
        # Corrected to `in self.utils.all_dtype([2])` to match the
        # error message text and the inner-clause logic.
        elif getattr(row, 'cbc_with_differential_complete') in self.utils.all_dtype([2]):
            if self.check_if_missing(row,'cbc_with_differential') != True:
                if row.chrblood_cbc not in self.utils.all_dtype([1]):
                    return ('Blood form indicates EDTA tube was not sent to lab for CBC'
                    f', but CBC form has been completed and not marked as missing.')
                
    def barcode_format_check(self, row):
        """
        Makes sure blood barcodes are in
        proper format
        """

        forms = ['blood_sample_preanalytic_quality_assurance']
        reports = ['Main Report', 'Blood Report', 'Fluids Report']
        barcode_vars = self.grouped_vars['blood_vars']['barcode_variables']
        output_changes = {'reports' : reports}

        for barcode_var in barcode_vars:
            if (hasattr(row, barcode_var) 
            and getattr(row, barcode_var) not in
            (self.utils.missing_code_list + ['','NA'])):
                barcode_val = str(getattr(row,barcode_var))
                # blood team said to ignore these 
                if 'pronet' in barcode_val.lower():
                    continue
                rendered_barcode_val = escape_specific_flag_value(barcode_val)
                if len(barcode_val) != 10:
                    error_message = (
                        f"Barcode ({rendered_barcode_val}) length is not "
                        "10 characters.")
                    error_output = self.create_row_output(
                    row,forms,[barcode_var], error_message, output_changes)
                    self.final_output_list.append(error_output)
                if any(not char.isdigit() for char in barcode_val):
                    error_message = (
                        f"Barcode ({rendered_barcode_val}) contains "
                        "non-numeric characters.")
                    error_output = self.create_row_output(
                    row,forms,[barcode_var], error_message, output_changes)
                    self.final_output_list.append(error_output)

    # Storage-location identifiers — these are SHARED across many subjects
    # by design (a single freezer / rack / box holds many subjects' samples),
    # so they will always produce false-positive cross-subject "duplicates"
    # if checked. Confirmed directly from grouped_variables.json: this list
    # is what was causing the check to flag essentially every subject.
    _SHARED_LOCATION_VARS = frozenset({
        'chrblood_freezerid',
        'chrblood_rack_barcode',
        'chrblood_bc1box',
    })

    # Hot-path constants for cross_subject_blood_duplicate_check. Both were
    # being rebuilt from scratch on every per-row call (~280K calls × 2
    # networks). Cache both at class level. `_PER_SUBJECT_VARS_CACHE` is
    # populated lazily on first call; the key is `id(grouped_vars)` so a
    # different grouped_vars dict (e.g., test harness) recomputes correctly.
    _EXTRA_SKIP_STRINGS = frozenset({'', 'na', 'n/a', 'nan', 'nat', 'none', 'null'})
    _PER_SUBJECT_VARS_CACHE = None
    _PER_SUBJECT_VARS_KEY = None

    def cross_subject_blood_duplicate_check(self, row):
        """
        Flags per-vial blood ID / barcode values that appear on more than
        one subject. Uses class-level registries (`_seen_blood_id_vals`,
        `_seen_blood_barcode_vals`) that accumulate across per-row
        FluidChecks instances so a value on the current row can be compared
        against values already seen on prior subjects. Storage-location IDs
        (freezer / rack / box) are excluded — those are intentionally shared
        across many subjects' samples and would all collide.
        """
        forms = ['blood_sample_preanalytic_quality_assurance']
        output_changes = {"reports":
            ['Main Report', 'Blood Report', 'Fluids Report']}

        # `id_variables` and `barcode_variables` overlap heavily (most
        # per-vial vars appear in BOTH). Without dedup, every cross-subject
        # collision produces TWO error rows (one labeled "blood ID", one
        # "blood barcode") with different error_message text — which then
        # become two separate merge keys in calculate_resolved_errors, so
        # reviewer comments split across them. Take the union and use a
        # single label. Cached per process — see class-level
        # `_PER_SUBJECT_VARS_CACHE` comment for cache invalidation rules.
        cls = FluidChecks
        if cls._PER_SUBJECT_VARS_KEY != id(self.grouped_vars):
            blood_var_groups = self.grouped_vars['blood_vars']
            id_vars = blood_var_groups.get('id_variables', [])
            barcode_vars = blood_var_groups.get('barcode_variables', [])
            cls._PER_SUBJECT_VARS_CACHE = tuple(sorted(
                (set(id_vars) | set(barcode_vars)) - cls._SHARED_LOCATION_VARS
            ))
            cls._PER_SUBJECT_VARS_KEY = id(self.grouped_vars)
        per_subject_vars = cls._PER_SUBJECT_VARS_CACHE

        # Single registry for the unioned set (was two; the split was
        # producing the double-flag issue described above). The legacy
        # `_seen_blood_barcode_vals` class attribute is left in place but
        # unused so any external introspection code doesn't break.
        registry = cls._seen_blood_id_vals
        label = 'blood ID/barcode'

        # Class-level frozenset (was rebuilt on every call).
        extra_skip_strings = cls._EXTRA_SKIP_STRINGS

        for var in per_subject_vars:
            if not hasattr(row, var):
                continue
            val = getattr(row, var)
            if val in self.utils.missing_code_set:
                continue
            # Normalize to a canonical key so 12345 / "12345" / "12345.0"
            # / " 12345 " all hash to the same registry slot. Without
            # this, the same blood ID exported as int in one row and as
            # string in another would not be detected as a duplicate.
            val_str = str(val).strip()
            if val_str.lower() in extra_skip_strings:
                continue
            if self.utils.can_be_float(val_str):
                # Integer-shaped IDs: collapse "12345.0" -> "12345".
                try:
                    as_float = float(val_str)
                    if as_float.is_integer():
                        val_str = str(int(as_float))
                except (ValueError, OverflowError):
                    pass
            # Blood team treats PRONET-prefixed values as non-IDs (see
            # barcode_format_check).
            if 'pronet' in val_str.lower():
                continue

            prior_entries = registry.get(val_str, [])
            conflicts = [(s, v, tp) for (s, v, tp) in prior_entries
                         if s != row.subjectid]
            if conflicts:
                # Sort for determinism — registry insertion order
                # depends on row processing order, which depends on
                # network ordering and CSV row order. Without sorting,
                # the same conflict produces a different error_message
                # across runs, breaking the merge-key match in
                # calculate_resolved_errors and losing reviewer comments.
                conflicts_sorted = sorted(set(conflicts))
                conflict_str = ', '.join(
                    f"{escape_specific_flag_value(s)} "
                    f"({escape_specific_flag_value(v)} at "
                    f"{escape_specific_flag_value(tp)})"
                    for (s, v, tp) in conflicts_sorted)
                rendered_var = escape_specific_flag_value(var)
                rendered_val = escape_specific_flag_value(val_str)
                error_message = (
                    f"Duplicate {label} value ({rendered_var} = "
                    f"{rendered_val})"
                    f" also found on other subject(s): {conflict_str}.")
                error_output = self.create_row_output(
                    row, forms, [var], error_message, output_changes)
                self.final_output_list.append(error_output)

            # ALWAYS register (outside the conflicts branch), so the first
            # occurrence of any value is recorded for subsequent rows to
            # match against. Previously this was nested inside `if conflicts`
            # after a refactor, which silently broke the entire check by
            # never recording first occurrences.
            registry.setdefault(val_str, []).append(
                (row.subjectid, var, self.timepoint))

    def check_blood_interview_date_gap(self, row):
        """
        Cross-timepoint check: the baseline and month 2 blood-draw form
        interview dates should be within 365 days of each other, with the
        month 2 date falling after the baseline date. Both dates are collected
        per subject in process_variables/collect_subject_info.py
        (blood_interview_date_baseline / blood_interview_date_month2), and are
        only stored there when the blood form is not marked missing, so this
        reads them off subject_info rather than the current row and does not
        depend on which timepoint is being processed. Gated to the baseline
        row so the flag is emitted once per subject (not at every timepoint).
        """
        if self.timepoint != 'baseline':
            return
        sub_info = self.subject_info.get(row.subjectid, {})
        bl_date = sub_info.get('blood_interview_date_baseline', '')
        m2_date = sub_info.get('blood_interview_date_month2', '')

        # Strip any time component, then require both to be real,
        # non-missing-code Y-M-D dates (drops blanks, -9/999, and the
        # 1909-09-09 sentinel family, with or without a trailing time).
        bl_day = str(bl_date).split(' ')[0]
        m2_day = str(m2_date).split(' ')[0]
        excluded = self.missing_code_list + ['']
        if any(d in excluded for d in [bl_day, m2_day]):
            return
        if not all(self.utils.check_if_val_date_format(d)
                   for d in [bl_day, m2_day]):
            return

        days_apart = (datetime.strptime(m2_day, '%Y-%m-%d')
                      - datetime.strptime(bl_day, '%Y-%m-%d')).days
        if days_apart < 0:
            error_message = (
                f"Month 2 blood interview date ({m2_day}) is before the "
                f"baseline blood interview date ({bl_day}).")
        elif days_apart > 365:
            error_message = (
                f"Baseline ({bl_day}) and month 2 ({m2_day}) blood interview "
                f"dates are {days_apart} days apart (should be within 365 days).")
        else:
            return

        forms = ['blood_sample_preanalytic_quality_assurance']
        output_changes = {'reports':
            ['Main Report', 'Blood Report', 'Fluids Report']}
        error_output = self.create_row_output(
            row, forms, ['chrblood_interview_date'], error_message,
            output_changes)
        self.final_output_list.append(error_output)

    

    
    
    def current_health_status_checks(self, row):
        """Flag raw vital-sign entries; do not modify source values."""
        forms = ['current_health_status']
        output = {'reports': ['Main Report']}

        checks = {
            'height': ['chrchs_height', 'chrchs_heightunits'],
            'weight': ['chrchs_weight', 'chrchs_weightunits'],
            'temperature': ['chrchs_bodytemp', 'chrchs_bodytempunits'],
            'bmi': ['chrchs_height', 'chrchs_heightunits',
                    'chrchs_weight', 'chrchs_weightunits', 'chrchs_bmi'],
            'blood_pressure': ['chrchs_systolic', 'chrchs_diastolic'],
        }

        for check_type, variables in checks.items():
            self.health_status_check(
                row, forms, variables, output, check_type=check_type
            )

    def _health_number(self, row, variable):
        """Parse numeric values, excluding study missing codes."""
        raw = getattr(row, variable, None)

        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None

        if not math.isfinite(value):
            return None

        if (raw in self.utils.missing_code_set
                or value in self.utils.missing_code_set
                or str(value) in self.utils.missing_code_set):
            return None

        return value

    @FormCheck.standard_qc_check_filter
    def health_status_check(
        self, row, filtered_forms, all_vars, changed_output_vals,
        bl_filtered_vars=[], filter_excl_vars=True, check_type=None
    ):
        get = lambda var: self._health_number(row, var)

        # HEIGHT, WEIGHT, BODY TEMPERATURE
        if check_type in ('height', 'weight', 'temperature'):
            specs = {
                'height': ('chrchs_height', 'chrchs_heightunits',
                           (107, 241), (42, 95), 'cm', 'inches'),
                'weight': ('chrchs_weight', 'chrchs_weightunits',
                           (29, 191), (63, 420), 'kg', 'pounds'),
                'temperature': ('chrchs_bodytemp', 'chrchs_bodytempunits',
                                (21, 42), (70, 107), 'Celsius', 'Fahrenheit'),
            }

            value_var, unit_var, first, second, first_name, second_name = specs[check_type]
            value, units = get(value_var), get(unit_var)

            if value is None or units is None:
                return

            if units not in (1, 2):
                return (
                    f'{check_type.title()} has invalid unit code '
                    f'({units:g}); expected 1 or 2.'
                )

            if units == 1:
                current_range, other_range = first, second
                current_name, other_name = first_name, second_name
            else:
                current_range, other_range = second, first
                current_name, other_name = second_name, first_name

            if current_range[0] <= value <= current_range[1]:
                return

            message = (
                f'{check_type.title()} ({value:g}) is outside the '
                f'{current_name} range '
                f'({current_range[0]}–{current_range[1]}).'
            )

            if other_range[0] <= value <= other_range[1]:
                return (
                    message +
                    f' Value falls within the {other_name} range; '
                    'verify units.'
                )

            if check_type == 'height':
                if 1.1 <= value <= 2.4:
                    return message + ' Possible value entered in meters.'

                if 3.5 <= value <= 7.9:
                    return message + ' Possible value entered in feet.'

            return (
                message +
                f' Value is outside both {first_name} '
                f'and {second_name} ranges.'
            )

        # BMI
        if check_type == 'bmi':
            height = get('chrchs_height')
            hu = get('chrchs_heightunits')
            weight = get('chrchs_weight')
            wu = get('chrchs_weightunits')
            bmi = get('chrchs_bmi')

            if any(x is None for x in (height, hu, weight, wu, bmi)):
                return

            if hu == 1 and 107 <= height <= 241:
                height_m = height / 100
            elif hu == 2 and 42 <= height <= 95:
                height_m = height * 0.0254
            else:
                return

            if wu == 1 and 29 <= weight <= 191:
                weight_kg = weight
            elif wu == 2 and 63 <= weight <= 420:
                weight_kg = weight / 2.2046226218
            else:
                return

            calculated_bmi = weight_kg / height_m**2

            # Provisional threshold; not specified by data dictionary.
            if abs(bmi - calculated_bmi) > 0.5:
                return (
                    f'BMI ({bmi:g}) differs from calculated BMI '
                    f'({calculated_bmi:.2f}) by more than 0.5.'
                )

        # SYSTOLIC AND DIASTOLIC BLOOD PRESSURE
        if check_type == 'blood_pressure':
            systolic = get('chrchs_systolic')
            diastolic = get('chrchs_diastolic')

            if systolic is None or diastolic is None:
                return

            if systolic > diastolic:
                return

            if (
                systolic < diastolic
                and 40 < systolic < 110
                and 70 < diastolic < 180
            ):
                return (
                    f'Possible reversed blood pressure: '
                    f'systolic={systolic:g}, '
                    f'diastolic={diastolic:g}; verify entry.'
                )

            return (
                f'Blood pressure inconsistency: systolic '
                f'({systolic:g}) is not greater than '
                f'diastolic ({diastolic:g}).'
            )


    def height_weight_unit_checks(self):
        height_val = getattr(row, 'chrchs_height') 
        height_units = getattr(row,'chrchs_height_units')
        if all(self.utils.can_be_float(var_val) and var_val not
        in self.utils.missing_code_set for
        var_val in [height_val, height_units]):
            if float(height_val) < 10 and float(height_units) in [1,2]:
                print('error')

    def height_bmi_check(self):
        bmi_var = 'chrchs_bmi' 
        



