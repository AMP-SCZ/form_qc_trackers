import pandas as pd

import os
import sys
import json
import re
from datetime import datetime
parent_dir = "/".join(os.path.realpath(__file__).split("/")[0:-2])
sys.path.insert(1, parent_dir)

from utils.utils import Utils
from utils.branching_logic_eval import (
    compile_branching_logic,
    evaluate_branching_logic,
)

# Module-level cache: branching-logic source string → compiled code object.
# Each unique string is parsed by Python exactly once per process. Without
# this cache, `eval(bl)` below re-parses the same string on every check
# call. With ~280K subject-rows × ~10 bl-gated checks per row, that's ~2.8M
# parse+compile cycles per run — measured in minutes. The compiled object
# evaluates in microseconds.
_compile_bl = compile_branching_logic

# New wording of SCID flags, from flag_categories.xlsx (same file and code
# the dashboard uses for priorities). If it can't be loaded, flags keep
# their old wording - said loudly, because that changes every SCID flag.
try:
    from analyze_flags.qc_dashboard import flag_categories as _flag_wording
except Exception as _error:      # pragma: no cover
    _flag_wording = None
    print("[form_check] WARNING: SCID flag wording file could not be loaded "
          f"({_error}); SCID flags keep their old wording.")


# config.json is loaded read-only at runtime and is identical across every
# FormCheck subclass instantiation. Without this cache, the file is opened
# and JSON-parsed once per per-row checker construction (~5 × N rows per
# run). Keyed by absolute_path so test environments with a different
# project root don't get crossed.
_CONFIG_CACHE = {}


def _load_config(absolute_path):
    cached = _CONFIG_CACHE.get(absolute_path)
    if cached is None:
        with open(f'{absolute_path}/config.json', 'r') as file:
            cached = json.load(file)
        _CONFIG_CACHE[absolute_path] = cached
    return cached


class FormCheck():

    # Process-wide cache of the canonical timepoint list. create_timepoint_list
    # returns a constant 16-element sequence; rebuilding it on every per-row
    # FormCheck construction (~8 per row × N rows) is wasted allocation. Cached
    # the first time any FormCheck is built and shared thereafter. self.tp_list
    # is read-only here (only .index() in check_if_next_tp), so sharing the same
    # object is safe; callers that need a mutable copy must not mutate self.tp_list.
    _tp_list_cache = None

    def __init__(self, timepoint : str,
        network : str, form_check_info : str
    ):
        self.utils = Utils()
        self.timepoint = timepoint
        self.network = network   
        self.absolute_path = self.utils.absolute_path
        self.final_output_list = []
        if FormCheck._tp_list_cache is None:
            FormCheck._tp_list_cache = self.utils.create_timepoint_list()
        self.tp_list = FormCheck._tp_list_cache
        self.subject_info = form_check_info['subject_info'] 
        self.general_check_vars = form_check_info['general_check_vars'] 
        self.important_form_vars = form_check_info['important_form_vars'] 
        self.forms_per_tp = form_check_info['forms_per_timepoint'] 
        self.conv_bl = form_check_info['converted_branching_logic']
        self.excl_bl = form_check_info['excluded_branching_logic_vars']
        self.forms_per_report = form_check_info['team_report_forms']
        self.grouped_vars = form_check_info['grouped_variables']
        self.vars_added_later = form_check_info['variables_added_later']
        self.variable_exclusions = form_check_info['variable_exclusions']
        self.raw_csv_converters = form_check_info['raw_csv_conversions']
        self.variable_ranges = form_check_info['variable_ranges']
        self.tp_date_ranges = form_check_info['earliest_latest_dates_per_tp']
        self.missingness_domain_forms = form_check_info.get(
            'missingness_domain_forms', {})
        self.cognition_csvs = form_check_info['cognition_csvs']
        self.missing_code_list = self.utils.missing_code_list

        
        self.prescient_forms_no_compl_status = [
        'family_interview_for_genetic_studies_figs']

        self.priority_forms = ['guid_form','bprs','psychs_p1p8','psychs_p9ac32',
        'psychs_p1p8_fu','psychs_p9ac32_fu','psychs_p1p8_fu_hc','psychs_p9ac32_fu_hc',
        'sociodemographics','scid5_psychosis_mood_substance_abuse']

        self.priority_timepoints = ['screening']
        self.module_b_vars = self.grouped_vars['scid_vars']['module_b_vars']
        self.module_c_vars = self.grouped_vars['scid_vars']['module_c_vars']

        # QCFormsMain supplies the freshly loaded configuration snapshot for
        # this run. Keep the loader fallback for standalone checks/tests, but
        # do not let a separate FormCheck cache make recruited_only or other
        # routing options stale during same-process reruns.
        self.config_info = form_check_info.get('config_info')
        if self.config_info is None:
            self.config_info = _load_config(self.absolute_path)

        # form -> True/False: "only admin fields filled" for the row this
        # checker was built for (see only_admin_fields_filled).
        self._admin_only_by_form = {}


    def call_checks(self):
        pass
    
    @classmethod
    def standard_qc_check_filter(cls, func):
        def qc_check(instance, curr_row, filtered_forms,
        all_vars,changed_output_vals={}, bl_filtered_vars=[],
        filter_excl_vars=True, *args, **kwargs
    ):
            cohort = instance.subject_info[curr_row.subjectid]['cohort']
            # excludes subjects with no cohort
            if cohort.lower() not in ["hc", "chr"]:
                return

            # excludes forms not in timepoint
            if instance.timepoint != 'multiple_timepoints':
                curr_tp_forms = instance.forms_per_tp[cohort.lower()][instance.timepoint]
                if not (all(form in curr_tp_forms for form in filtered_forms)):
                    return

            # filters out forms with standard_form_filter function
            if not (all(instance.standard_form_filter(
            curr_row, form) for form in filtered_forms)):
                return

            # filters out forms where only admin fields are filled
            # (username, entry date ...): the form is not really started,
            # so no check of any kind runs on it.
            # A check whose own variable is filled always runs (e.g.
            # chrpenn_complete = 2 "not completed" on an otherwise empty form).
            if (any(instance.form_only_admin_filled(curr_row, form)
                    for form in filtered_forms)
                    and not instance.check_vars_filled(curr_row, all_vars)):
                return
                
            # filters out form if variables not in dataframe
            if not all(hasattr(curr_row, var) for var in all_vars):
                return
            # filters out form if variables in excluded variables 
            if filter_excl_vars:
                excl_vars = instance.general_check_vars['excluded_vars'][instance.network]
                if any(var in excl_vars for var in all_vars):
                    return

            # filters variables excluded for a specific network/form/timepoint
            network_exclusions = instance.variable_exclusions.get(instance.network, {})

            for form in filtered_forms:
                tp_exclusions = network_exclusions.get(form, {}).get(
                    instance.timepoint, {}
                )
                excluded_vars = tp_exclusions.get('variables', [])

                if any(var in excluded_vars for var in all_vars):
                    return

            # error message set to what the QC function returns
            error_message = func(instance, curr_row,
            filtered_forms, all_vars,
            changed_output_vals=changed_output_vals,
            bl_filtered_vars=bl_filtered_vars,
            filter_excl_vars=filter_excl_vars, *args, **kwargs)
            if error_message == None:
                return

            # filtered out variables if branching logic is false
            if bl_filtered_vars != []:
                for var in bl_filtered_vars:
                    if var in instance.excl_bl.keys():
                        return
                    bl = instance.conv_bl[var]["converted_branching_logic"]
                    if (bl != "" and not evaluate_branching_logic(
                            bl, curr_row=curr_row, instance=instance)):
                        return
            error_output = instance.create_row_output(
            curr_row,filtered_forms,all_vars,error_message, changed_output_vals)
            instance.final_output_list.append(error_output)

        return qc_check

    # ------------------------------------------------------------------
    # Forms where only admin fields are filled count as "not started"
    # ------------------------------------------------------------------
    # Admin fields are filled for bookkeeping (username, entry date), not
    # real answers. They are read once from <dependencies>/admin_fields.json
    # ({"PRONET": [...], "PRESCIENT": [...]}). If that file is missing,
    # these name patterns are used instead.
    _ADMIN_FIELD_RE = re.compile(
        r'_(entry_date|redcap_users?|redacp_user|username)(_fu)?$')
    _admin_fields_cache = {}
    # (network, form) -> (admin fields, answer fields) of that form
    _admin_split_cache = {}

    def _admin_fields(self):
        """Admin field names for this network (read once per run)."""
        if self.network not in FormCheck._admin_fields_cache:
            try:
                fields = set(self.utils.load_dependency_json(
                    'admin_fields.json').get(self.network, []))
            except (OSError, ValueError):
                fields = set()
            if not fields:
                print("[form_check] admin_fields.json not found or "
                      f"empty for {self.network}; using name patterns.")
            FormCheck._admin_fields_cache[self.network] = fields
        return FormCheck._admin_fields_cache[self.network]

    def _is_admin_field(self, var):
        fields = self._admin_fields()
        if fields:
            return var in fields
        return bool(self._ADMIN_FIELD_RE.search(var))

    # Fields REDCap fills in automatically. Read once from the data
    # dictionary; these are always included in case it can't be read.
    _AUTO_FILL_TAGS = re.compile(
        r'@(DEFAULT|CALCTEXT|CALCDATE|NOW|TODAY|SETVALUE)\b', re.I)
    _AUTO_FILLED_FALLBACK = {'chrscid_scid_type', 'chrscid_lifechart_check',
                             'chrscid_s_skip'}
    _auto_filled_cache = None

    def _auto_filled_fields(self):
        if FormCheck._auto_filled_cache is None:
            fields = set(self._AUTO_FILLED_FALLBACK)
            try:
                dd = self.utils.read_data_dictionary()
                cols = {c.lower(): c for c in dd.columns}
                name = next(cols[c] for c in cols
                            if 'field' in c and 'name' in c
                            or c.startswith('variable'))
                ftype = next(cols[c] for c in cols
                             if 'type' in c and 'valid' not in c)
                note = next((cols[c] for c in cols if 'annotation' in c), None)
                for _, r in dd.iterrows():
                    annotation = str(r[note]) if note else ''
                    if (str(r[ftype]).strip().lower() == 'calc'
                            or self._AUTO_FILL_TAGS.search(annotation)):
                        fields.add(str(r[name]).strip())
            except Exception as exc:
                print("[form_check] could not read the data dictionary for "
                      f"auto-filled fields ({exc}); using the built-in list.")
            print(f"[form_check] {len(fields)} auto-filled fields are not "
                  "counted as answers when deciding if a form was started.")
            FormCheck._auto_filled_cache = fields
        return FormCheck._auto_filled_cache

    def _is_auto_filled(self, var):
        base = re.sub(r'___\w+$', '', var)       # checkbox columns: x___1
        return base in self._auto_filled_fields()

    def _admin_split(self, form):
        """(admin fields, answer fields) of a form, worked out once."""
        key = (self.network, form)
        if key not in FormCheck._admin_split_cache:
            form_info = self.important_form_vars.get(form, {})
            # Status fields are set even when nothing was entered
            # (missing button, completion status, missing reason).
            status_vars = {form_info.get('missing_var', ''),
                           form_info.get('completion_var', ''),
                           form_info.get('missing_spec_var', '')}
            # Every field of this form that the QC looks at
            form_vars = set(form_info.get('non_branch_logic_vars', []))
            for report_forms in self.general_check_vars['blank_check_vars'][
                    self.network].values():
                form_vars.update(report_forms.get(form, []))
            form_vars = {
                var for var in form_vars
                if var and var not in status_vars
                # only the REDCap status field <form>_complete is bookkeeping;
                # questions like chrpenn_complete are real answers
                and var != f'{form}_complete'
                and not re.search(r'_missing_spec(_fu)?$', var)
                and not re.search(r'_missing(_\w+)?$', var)}
            admin = [var for var in form_vars if self._is_admin_field(var)]
            # Fields REDCap fills in by itself (@DEFAULT, calculations ...)
            # are neither admin nor answers: they don't show the form was
            # started (e.g. SCID chrscid_scid_type @DEFAULT='6').
            answers = [var for var in form_vars
                       if not self._is_admin_field(var)
                       and not self._is_auto_filled(var)]
            FormCheck._admin_split_cache[key] = (admin, answers)
        return FormCheck._admin_split_cache[key]

    def only_admin_fields_filled(self, row, form):
        """
        True if at least one admin field of this form is filled (e.g.
        username, entry date) and none of its real fields are.
        Such a form counts as not started: no QC check runs on it.
        If any real field is filled, this is False and every check runs
        as usual (including blank flags for a missing entry date or
        interview date).
        """
        def filled(var):
            return str(getattr(row, var, '')).strip() not in (
                '', 'nan', 'None')

        admin, answers = self._admin_split(form)
        if not admin or not answers:
            return False
        return (any(filled(var) for var in admin)
                and not any(filled(var) for var in answers))

    def check_vars_filled(self, row, all_vars):
        """True if any non-admin variable this check looks at is filled."""
        if isinstance(all_vars, str):
            all_vars = [all_vars]
        for var in all_vars or []:
            if (not isinstance(var, str) or self._is_admin_field(var)
                    or self._is_auto_filled(var)):
                continue
            # status fields are always set, so they don't show the form
            # was started: REDCap's <form>_complete and missing buttons/reasons
            if (var.endswith('_complete')
                    and var[:-len('_complete')] in self.important_form_vars):
                continue
            if re.search(r'_missing(_spec)?(_fu)?(_\d+)?$', var):
                continue
            if str(getattr(row, var, '')).strip() not in ('', 'nan', 'None'):
                return True
        return False

    def form_only_admin_filled(self, row, form):
        """only_admin_fields_filled, remembered per form for this row."""
        if form not in self._admin_only_by_form:
            self._admin_only_by_form[form] = self.only_admin_fields_filled(
                row, form)
        return self._admin_only_by_form[form]

    def check_if_next_tp(self,
        curr_row : tuple
    ) -> bool:
        # checks if subject has moved to next timepoint
        if self.timepoint in ['floating','conversion']:
            return False
        formatted_visit_status = (curr_row.visit_status).replace('_','')
        if self.tp_list.index(formatted_visit_status) > self.tp_list.index(self.timepoint):
            return True
        
        return False

    def standard_form_filter(self,
        curr_row : tuple, form : str
    ) -> bool:
        compl_var = self.important_form_vars[form]["completion_var"]
        if self.network == 'PRESCIENT':
            compl_var += '_rpms'
            compl_var = compl_var.replace('_hc','').replace('onboarding','checkin') 
        missing_var = self.important_form_vars[form]["missing_var"]
        non_bl_vars = self.important_form_vars[form]["non_branch_logic_vars"]
        formatted_visit_status = (curr_row.visit_status).replace('_','')
        completion_filter = False

        if (compl_var == "" or not hasattr(curr_row, compl_var)):
            completion_filter = False
        # will not check the form if it is not marked as complete
        # or the subject has not moved onto the next timepoint (prescient only)        
        if ((self.network == 'PRESCIENT' and self.check_if_next_tp(curr_row) == True)
        or (hasattr(curr_row, compl_var) and
        getattr(curr_row, compl_var) in self.utils.all_dtype([2]))):
            completion_filter = True

        if (self.network == 'PRESCIENT' and form
        in self.prescient_forms_no_compl_status 
        and self.check_if_next_tp(curr_row) == False):
            completion_filter = False
        if self.network == 'PRESCIENT' and self.timepoint == 'floating':
            completion_filter = True
        if completion_filter == False:
            return False
        if self.check_if_missing(curr_row, form) == True:
            return False
        if self.extra_form_conditions(curr_row, form) == False:
            return False
            
        return True

    def extra_form_conditions(
        self,curr_row : tuple, form : str
    ) -> bool:
        if curr_row.subjectid in self.subject_info.keys():
            sub_info = self.subject_info[curr_row.subjectid]
            if form == 'pubertal_developmental_scale':
                if "age" not in sub_info.keys():
                    return False
                age = sub_info["age"]
                if not self.utils.can_be_float(age) or float(age) > 18:
                    return False
                return True
            elif 'axivity' in form:
                if "axivity_opt" not in sub_info.keys():
                    return False
                opt_in = sub_info["axivity_opt"]
                if opt_in in self.utils.all_dtype([1]):
                    return True      
                return False
            elif 'mindlamp' in form:
                if "mindlamp_opt" not in sub_info.keys():
                    return False
                opt_in = sub_info["mindlamp_opt"]
                if opt_in in self.utils.all_dtype([1,2]):
                    return True      
                return False
            else: 
                return True
        return True
    
    def check_if_missing(self,
        curr_row : tuple, form : str
    ):
        """
        Checks if a form is marked as missing 

        Parameters 
        ------------
        curr_row : tuple
            current row of dataframe
        form : str
            current form
        """
        # floating forms do not need to 
        # be marked missing
        if self.timepoint == 'floating':
            return False
        compl_var = self.important_form_vars[form]["completion_var"]
        date_var = self.important_form_vars[form]["interview_date_var"]
        if self.network == 'PRESCIENT':
            compl_var += '_rpms'
            # rpms compl variables same for both cohorts
            compl_var = compl_var.replace('_hc','').replace('onboarding','checkin') 
        missing_var = self.important_form_vars[form]["missing_var"]
        non_bl_vars = self.important_form_vars[form]["non_branch_logic_vars"]
        non_bl_vars_filled_out = 0        
        if missing_var != "" and not (form in self.vars_added_later.keys()
        and missing_var in self.vars_added_later[form].keys() and
        self.utils.check_if_after_date(curr_row, form, date_var) == False):                
            if not hasattr(curr_row, missing_var):
                return False
            # prescient missingness can also be indicated by the completion var
            if (self.network == 'PRESCIENT' and
            hasattr(curr_row, compl_var) and 
            getattr(curr_row, compl_var) in self.utils.all_dtype([3,4])):
                return True
            if getattr(curr_row, missing_var) not in self.utils.all_dtype([1]):
                return False
            else:
                return True

        elif missing_var == "" or (form in self.vars_added_later.keys() and missing_var
        in self.vars_added_later[form].keys() and
        self.utils.check_if_after_date(curr_row, form, date_var) == False):
            for non_bl_var in non_bl_vars:
                if (hasattr(curr_row,non_bl_var)
                and getattr(curr_row,non_bl_var) != ''):
                    non_bl_vars_filled_out +=1
            if non_bl_vars_filled_out < (len(non_bl_vars)/2):
                return True
            else:
                return False
              
    def create_row_output(
        self, curr_row : tuple, forms: list,
        variables : list, error_message : str,
        output_changes : dict = {}
    ) -> dict:
        """
        Creates row for combined output 
        for a single error

        Parameters
        -------------
        curr_row : tuple
            current row from dataframe
        forms : list 
            list of all forms 
            involved in error
        varaibles : list
            list of all variables 
            involved in error

        Returns 
        ----------
        row_output : dict
            dictionary of current row in
            output
        """
        
        subject = curr_row.subjectid
        if curr_row.visit_status_string == 'removed':
            removed_status = True
        else:
            removed_status = False

        incl_status = self.subject_info[subject]["inclusion_status"]

        row_output = {
            "network" : self.network,
            "subject" : subject,
            # HC vs CHR (or 'unknown' when chrcrit_part didn't translate).
            # Collected in lockstep with inclusion_status in
            # collect_subject_info.collect_screening_info, so it is present
            # for any subject that reaches create_row_output; .get keeps a
            # safe default. See generate_reports for how it is surfaced.
            "cohort" : self.subject_info[subject].get("cohort", "unknown"),
            "affected_timepoints" : [self.timepoint],
            "subject_current_timepoint" : self.subject_info[subject]["visit_status"],
            "affected_forms": forms,
            "affected_variables" : variables,
            "displayed_form" : forms[0],
            "displayed_timepoint" : self.timepoint,
            "displayed_variable" : variables[0],
            "var_translations" : [],
            "error_message" : error_message,
            "error_removed" : False,
            "reports" : ["Main Report"],
            "withdrawn_status" : removed_status,
            "inclusion_status" : incl_status,
            "excluded_enabled" : False,
            "withdrawn_enabled" : False,
            "nda_excluder" : False,
            "priority" : False,
            "priority_item" : False,
            "dates_detected" : str(datetime.today().date()).split(' ')[0],
            "time_since_last_detection":"",
            "dates_resolved" : "",
            "currently_resolved": False,
            "manually_resolved" : "",
            "comments" : "",
            "site_comments" : ""
        }

        if "Main Report" in row_output["reports"]:
            row_output["nda_excluder"] = True

        var_translations = self.grouped_vars['var_translations']

        for var in variables:
            if var in var_translations.keys():
                row_output["var_translations"].append(
                self.grouped_vars['var_translations'][var]) 

        if self.timepoint == 'screening':
            row_output["priority"] = True
        
        # SCID flags use the team's new wording (flag_categories.xlsx).
        if _flag_wording is not None and (
                str(row_output['displayed_variable']).startswith(
                    ('chrscid', 'hcscid'))
                or str(row_output['displayed_form']).startswith('scid5')):
            row_output['error_message'] = _flag_wording.reword(
                row_output['displayed_variable'], row_output['error_message'])

        row_output['error_message'] = row_output[
        'displayed_variable'] + ' : ' + row_output['error_message']

        if output_changes != {}:
            for key, val in output_changes.items():
                row_output[key] = val

        # if priority form or tp set priority_item to True 
        if (any(form in self.priority_forms
        for form in row_output['affected_forms'])
        or any(tp in self.priority_timepoints
        for tp in row_output['affected_timepoints'])):
            row_output['priority_item'] = True

        if (row_output['withdrawn_enabled'] == False
        and removed_status == True and
        self.config_info["withdrawn_enabled"] == False):
            row_output['reports'] = []
        
        # ``recruited_only=True`` means keep tracker routes only for recruited
        # participants. The old condition did the inverse: it blanked reports
        # for recruited participants while leaving every raw QC row in the
        # parquet output. That made True/False appear to produce the same raw
        # output even though recruited flags silently disappeared from Excel.
        recruitment_status = str(
            curr_row.recruitment_status_v2).strip().lower()
        if (self.config_info["recruited_only"] is True
                and recruitment_status != 'recruited'):
            row_output['reports'] = []

        if (row_output['excluded_enabled'] == False
        and (incl_status.lower() != 'included' or
        recruitment_status == 'negative_screen')):
            row_output['reports'] = []
                
        for key in row_output.keys():
            if isinstance(row_output[key], list): 
                row_output[key] = ' | '.join(row_output[key]) 

        return row_output
    
    def format_lists(self, 
        dict_to_format : dict
    ):
        """
        formats dictionary to
        convert list to string
        separated by pipe

        Parameters 
        ---------
        dict_to_format : dict 
            output dictionary being formatted
        """
        for key in dict_to_format.keys():
            if isinstance(dict_to_format[key], list):
                if len(dict_to_format[key]) > 0:
                    dict_to_format[key] = self.list_to_string(
                    dict_to_format[key])
                else:
                    dict_to_format[key] =''

        return dict_to_format

    def list_to_string(self, 
        inp_list : list
    ):
        """
        Converts list to string separated 
        by pipe

        Parameters 
        ---------
        inp_list : list
            list being converted
            to string

        Returns
        ------------
        output_str : string
            formatted string
        """

        output_str = '|'.join(str(item) for item in inp_list)

        return output_str