import pandas as pd
import os
import sys
import json
parent_dir = "/".join(os.path.realpath(__file__).split("/")[0:-4])
sys.path.insert(1, parent_dir)
from utils.utils import Utils
from qc_forms.form_check import FormCheck
from utils.branching_logic_eval import evaluate_branching_logic
from datetime import datetime

class ScidChecks(FormCheck):
    """
    Class with all checks for Scid Form
    """
    def __init__(self, row, timepoint, network, form_check_info):
        super().__init__(timepoint, network, form_check_info)
        self.scid_diagnosis_dict = self.utils.load_dependency_json(
        'scid_diagnosis_vars.json')
        self.approved_psychosis_flags = self.utils.load_dependency_json(
        'approved_scid_psychosis_flags.json')
        # Set to True when mania_not_fulfilled_check flags this row
        # ("chrscid_d28 has to be 3 ..."), so the two overlapping d28 checks
        # below do not flag the same problem again.
        self._d28_must_be_3_flagged = False
        self.call_checks(row)

    def call_checks(self, row):
        self.call_scid_checks(row)

    def __call__(self):
        return self.final_output_list

    def call_scid_checks(self, row):
        changed_output = {'reports': ['Main Report', 'Scid Report', 'Non Team Forms']}
        form = 'scid5_psychosis_mood_substance_abuse'
        self.call_scid_diagnosis_check(row)
        #self.depressed_mood_check(row, [form], 
        #['chrscid_a27','chrscid_a28','chrscid_a48_1'],
        #changed_output) 
        # Manually reviewed and approved psychosis diagnosis QC cases
        self.approved_psychosis_diagnosis_check(row, [form], changed_output)
        self.major_depressive_check(row, [form], 
        ['chrscid_a26_53','chrscid_a25','chrscid_a51'],
        changed_output)  
        self.mood_episode_check(row, [form], 
        ['chrscid_a25','chrscid_a22','chrscid_a22_1','chrscid_a23','chrscid_a24'],
        changed_output)  
        self.mood_symptoms_check(row, [form], 
        ['chrscid_d1','chrscid_a25','chrscid_a51','chrscid_a70',
        'chrscid_a91','chrscid_a108','chrscid_a129',
        'chrscid_a138','chrscid_a153','chrscid_a170'],
        changed_output)   
        self.curr_major_depressive_threshold_check(row, [form], 
        ['chrscid_a1','chrscid_a2','chrscid_a25'],
        changed_output)  
        self.past_major_depressive_threshold_check(row, [form], 
        ['chrscid_a27','chrscid_a28','chrscid_a51'],
        changed_output)       
        flags_before = len(self.final_output_list)
        self.mania_not_fulfilled_check(row, [form], 
        ['chrscid_d28','chrscid_a70','chrscid_a91','chrscid_a108',
        'chrscid_a129','chrscid_a138'],
        changed_output, bl_filtered_vars=['chrscid_d28'],filter_excl_vars=False)  
        # Did it actually add a flag? (only then the other d28 checks skip)
        self._d28_must_be_3_flagged = len(self.final_output_list) > flags_before
        self.chrscid_d28_more_advanced_check(row, [form],
         ['chrscid_a70','chrscid_a91','chrscid_a108',
        'chrscid_a138'],
        changed_output, bl_filtered_vars=['chrscid_d28'],filter_excl_vars=False)

        self.major_depressive_episode_check(row, [form], 
        ['chrscid_d26','chrscid_a51','chrscid_a25',
        'chrscid_d3','chrscid_d9','chrscid_d11','chrscid_d23'],
        changed_output, bl_filtered_vars=[],filter_excl_vars=False) 
        #self.scid_module_ad_mismatch_check(row,[form],changed_output)
        self.scid_module_ad_mismatch_check(
            row,
            [form],
            ['chrscid_a25', 'chrscid_a51', 'chrscid_d28'],
            changed_output,
            bl_filtered_vars=[],
            filter_excl_vars=False
        )
        self.manic_episode_check(row, [form], 
        ['chrscid_a108','chrscid_a70','chrscid_d2'],
        changed_output, bl_filtered_vars=[],filter_excl_vars=False)
        self.hypomanic_episode_check(row, [form], 
        ['chrscid_d5','chrscid_a91','chrscid_a129'],
        changed_output, bl_filtered_vars=[],filter_excl_vars=False)  
        self.depressive_manic_check(row, [form], 
        ['chrscid_d28','chrscid_a54','chrscid_a92','chrscid_a132'],
        changed_output, bl_filtered_vars=[], filter_excl_vars=False)


    def call_scid_diagnosis_check(self,row):
        for checked_variable,conditions in self.scid_diagnosis_dict.items(): 
            self.scid_diagnosis_check(
            row,checked_variable, conditions['diagnosis_variables'],
            conditions['disorder'], True, conditions['extra_conditionals'])
            self.scid_diagnosis_check(row,checked_variable,conditions[
            'diagnosis_variables'], conditions['disorder'],
            False, conditions['extra_conditionals'])

    def scid_diagnosis_check(
        self, curr_row, variable, conditional_variables,
        disorder, fulfilled, extra_conditionals
    ):
        form = 'scid5_psychosis_mood_substance_abuse'
        # copy: conditional_variables comes from a cached JSON dict and is
        # passed back in for both fulfilled=True and fulfilled=False, so
        # appending in place duplicated `variable` on every subsequent call.
        affected_vars = list(conditional_variables) + [variable]
        changed_output = {'reports': ['Main Report','Scid Report', 'Non Team Forms']}
        if fulfilled == True:
            for condition in conditional_variables:
                if (hasattr(curr_row,condition) and 
                getattr(curr_row, condition) not in [3,3.0,'3','3.0']):
                    return 
            if extra_conditionals != '':
                for conditional in extra_conditionals:
                    if not evaluate_branching_logic(
                            conditional, curr_row=curr_row, instance=self):
                        return 
            self.scid_diagnostic_criteria_check(curr_row, [form],
            affected_vars,changed_output, bl_filtered_vars=[],filter_excl_vars=False, 
            diagnostic_variable=variable, disorder=disorder, fulfilled=fulfilled)                    
        else:
            # Symmetric to the fulfilled=True branch above (which short-
            # circuits and flags exactly once if all conditions pass): the
            # not-fulfilled branch should flag exactly once if ANY
            # conditional variable is non-3 OR any extra conditional is
            # false. Previously this loop fired one flag per non-3 / per
            # false-extra, producing N+M duplicate flags with the same
            # error message.
            should_flag = False
            for condition in conditional_variables:
                if (hasattr(curr_row, condition) and
                getattr(curr_row, condition) not in [3,3.0,'3','3.0']):
                    should_flag = True
                    break
            if not should_flag and extra_conditionals != '':
                for conditional in extra_conditionals:
                    if not evaluate_branching_logic(
                            conditional, curr_row=curr_row, instance=self):
                        should_flag = True
                        break
            if should_flag:
                self.scid_diagnostic_criteria_check(curr_row, [form],
                affected_vars, changed_output, bl_filtered_vars=[], filter_excl_vars=False,
                diagnostic_variable=variable, disorder=disorder, fulfilled=fulfilled)


    @FormCheck.standard_qc_check_filter 
    def scid_diagnostic_criteria_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False, diagnostic_variable = '',
        disorder = '', fulfilled = True
    ):
        if fulfilled and getattr(row, diagnostic_variable) not in self.utils.all_dtype([3]):
            return f'{disorder} criteria are fulfilled, but it is not indicated.'
        elif not fulfilled and getattr(row, diagnostic_variable) in self.utils.all_dtype([3]):
            return f'{disorder} criteria are NOT fulfilled, but it is indicated.'
    
    @FormCheck.standard_qc_check_filter 
    def depressive_manic_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):
        # Same d28 problem already flagged as "chrscid_d28 has to be 3 since
        # no manic or hypomanic episode was fulfilled." -> don't flag twice.
        if self._d28_must_be_3_flagged:
            return
        var_list = ['chrscid_a54','chrscid_a92','chrscid_a132']
        if (all(getattr(row,var) in self.utils.all_dtype([1]) for var in var_list)
        and all(getattr(row,var) in self.utils.all_dtype([3])
        for var in ['chrscid_d26','chrscid_d27'])):
            if getattr(row,'chrscid_d28') not in self.utils.all_dtype([3]):
                return ('subject does not fulfill any'
                ' manic or hypomanic episode but depression is excluded due to this symptom.')
        
    @FormCheck.standard_qc_check_filter 
    def major_depressive_episode_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):
        error_message = (f"Contradiction between variables"
                        " related to major depressive episode"
                        f" (chrscid_a25 = {row.chrscid_a25},"
                        f" chrscid_a51 = {row.chrscid_a51}, chrscid_d26 = {row.chrscid_d26})")
        
        if (row.chrscid_a25 not in self.utils.all_dtype([3])
        and row.chrscid_a51 not in self.utils.all_dtype([3])):
            if row.chrscid_d26 in self.utils.all_dtype([3]):
                return error_message
        elif (row.chrscid_a25 in self.utils.all_dtype([3])
        or row.chrscid_a51 in self.utils.all_dtype([3])):
            if (not any(getattr(row,var) in self.utils.all_dtype([3])
            for var in ['chrscid_d3','chrscid_d9','chrscid_d11','chrscid_d23'])):
                if row.chrscid_d26 not in self.utils.all_dtype([3]):
                    return error_message

    @FormCheck.standard_qc_check_filter
    def scid_module_ad_mismatch_check(
        self, row, filtered_forms, all_vars,
        changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):
        error_message = (
            "Module A/Module D mismatch: "
            f"chrscid_a25 = {row.chrscid_a25}, "
            f"chrscid_a51 = {row.chrscid_a51}, "
            f"chrscid_d28 = {row.chrscid_d28}. "
            "Please review the Module A and Module D coding for consistency."
        )

        def below_3_or_nan(value):
            if pd.isna(value) or value == "":
                return True
            try:
                return float(value) < 3
            except (TypeError, ValueError):
                return False

        if (
            below_3_or_nan(row.chrscid_a25)
            and below_3_or_nan(row.chrscid_a51)
            and row.chrscid_d28 in self.utils.all_dtype([3])
        ):
            return error_message


    @FormCheck.standard_qc_check_filter 
    def manic_episode_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):
        error_message = (f"Contradiction between variables"
                        " related to manic episode"
                        f" (chrscid_a108 = {row.chrscid_a108},"
                        f" chrscid_a70 = {row.chrscid_a70}, chrscid_d2 = {row.chrscid_d2})")
        
        if (row.chrscid_a70 not in self.utils.all_dtype([3])
        and row.chrscid_a108 not in self.utils.all_dtype([3])):
            if row.chrscid_d2 in self.utils.all_dtype([3]):
                return error_message
        elif (row.chrscid_a70 in self.utils.all_dtype([3])
        or row.chrscid_a108 in self.utils.all_dtype([3])):
            if row.chrscid_d2 not in self.utils.all_dtype([3]):
                return error_message

    @FormCheck.standard_qc_check_filter 
    def hypomanic_episode_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):
        error_message = (f"Contradiction between variables"
                        " related to hypomanic episode"
                        f" (chrscid_a91 = {row.chrscid_a91},"
                        f" chrscid_a129 = {row.chrscid_a129}, chrscid_d5 = {row.chrscid_d5})")
        
        if (row.chrscid_a91 not in self.utils.all_dtype([3])
        and row.chrscid_a129 not in self.utils.all_dtype([3])):
            if row.chrscid_d5 in self.utils.all_dtype([3]):
                return error_message
        elif (row.chrscid_a91 in self.utils.all_dtype([3])
        or row.chrscid_a129 in self.utils.all_dtype([3])):
            if row.chrscid_d5 not in self.utils.all_dtype([3]):
                return error_message
            
    @FormCheck.standard_qc_check_filter 
    def mania_not_fulfilled_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):  
        for var in ['chrscid_a70','chrscid_a91','chrscid_a108',
        'chrscid_a129','chrscid_a138']:
            if getattr(row,var) in self.utils.all_dtype([3]):
                return
            
        if row.chrscid_d28 not in self.utils.all_dtype([3]):
            return 'chrscid_d28 has to be 3 since no manic or hypomanic episode was fulfilled.'

    @FormCheck.standard_qc_check_filter 
    def chrscid_d28_more_advanced_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):  
        # d28 = 1 with no episode at all is already flagged as
        # "chrscid_d28 has to be 3 ..." -> don't flag twice.
        if self._d28_must_be_3_flagged:
            return
        for var in ['chrscid_a70','chrscid_a91','chrscid_a108',
        'chrscid_a138']:
            if getattr(row,var) in self.utils.all_dtype([3]):
                return

        if row.chrscid_d28 in self.utils.all_dtype([1]):
            return 'chrscid_d28 cannot be 1 since no manic or hypomanic episode was fulfilled.'

    @FormCheck.standard_qc_check_filter 
    def depressed_mood_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):
        if row.chrscid_a27 in [3,3.0,'3','3.0'] and row.chrscid_a28 in [3,3.0,'3','3.0'] and\
        (row.chrscid_a48_1 not in [2,2.0,'2','2.0']): 
            return 'Fulfills both main criteria but was counted incorrectly, a27, a28, a48_1'
        elif ((row.chrscid_a27 in [3,3.0,'3','3.0'] and (row.chrscid_a28 in
        [2,2.0,'2','2.0'] or row.chrscid_a28 in [1,1.0,'1','1.0'])) or
        ((row.chrscid_a28 in [3,3.0,'3','3.0'] and (row.chrscid_a27
        in [2,2.0,'2','2.0'] or row.chrscid_a27 in [1,1.0,'1','1.0']))) and
        (row.chrscid_a48_1 not in [1,1.0,'1','1.0'])):
            return 'Fulfills main criteria but further value was wrong, a27, a28, a48_1'
        
    @FormCheck.standard_qc_check_filter 
    def major_depressive_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):
        if (self.utils.can_be_float(row.chrscid_a26_53) and row.chrscid_a26_53
        not in self.utils.missing_code_set and
        float(row.chrscid_a26_53) < 1 and (row.chrscid_a25
        in [3,3.0,'3','3.0'] or row.chrscid_a51 in [3,3.0,'3','3.0'])):
            return ('has no indication of total mde episodes'
            ' fulfilled in life even though fulfills current major depression. a26_53, a51')
        elif (self.utils.can_be_float(row.chrscid_a26_53) and row.chrscid_a26_53
        not in self.utils.missing_code_set and float(row.chrscid_a26_53) > 0
        and (row.chrscid_a25 not in [3,3.0,'3','3.0']
        and row.chrscid_a51 not in [3,3.0,'3','3.0'])):
            return ('fulfills more manic episodes than 0 but there'
            ' is no indication of past or current depressive episode. a26_53, a25')
        
    @FormCheck.standard_qc_check_filter 
    def curr_major_depressive_threshold_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):
        if (row.chrscid_a1 not in self.utils.all_dtype([3]) 
        and row.chrscid_a2 not in self.utils.all_dtype([3])):
            if row.chrscid_a25 in self.utils.all_dtype([3]):
                return ('main criteria for major depressive episode'
                ' both below threshold but major depressive episode fulfilled.')
            
    @FormCheck.standard_qc_check_filter 
    def past_major_depressive_threshold_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):  
        if (row.chrscid_a27 not in self.utils.all_dtype([3]) 
        and row.chrscid_a28 not in self.utils.all_dtype([3])):
            if row.chrscid_a51 in self.utils.all_dtype([3]):
                return ('main criteria for past major depressive episode'
                ' both below threshold but past major depressive episode fulfilled.')

    @FormCheck.standard_qc_check_filter
    def mood_symptoms_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):  
        if ((any(getattr(row,var) in self.utils.all_dtype([3]) for var in ['chrscid_a25',
        'chrscid_a51','chrscid_a70','chrscid_a91','chrscid_a108','chrscid_a129',
        'chrscid_a138','chrscid_a153','chrscid_a170'])) 
        and row.chrscid_c26 not in self.utils.all_dtype([3])):
            if row.chrscid_d1 not in self.utils.all_dtype([1]):
                return ('chrscid_d1 needs to be checked'
                ' if there are any clinically significant mood symptoms.')
        
    @FormCheck.standard_qc_check_filter  
    def mood_episode_check(self, row, filtered_forms,
        all_vars, changed_output_vals, bl_filtered_vars=[],
        filter_excl_vars=False
    ):
        # a25 = 3 only if a22, a23 and a24 are all 3 (SCID-5-RV A.4).
        # If a23 (distress/impairment) or a24 (primary vs substance/medical)
        # already rules out MDD, a25 should be 1, so a blank a25 is not
        # a missing follow-up.
        if (getattr(row, 'chrscid_a23', '') in self.utils.all_dtype([1, 2])
                or getattr(row, 'chrscid_a24', '') in self.utils.all_dtype([1])):
            return
        if (row.chrscid_a22 not in (self.utils.missing_code_list+['']) and
        row.chrscid_a22_1 not in (self.utils.missing_code_list+[''])):
            if (self.utils.can_be_float(row.chrscid_a22) and float(row.chrscid_a22) > 4 and
            self.utils.can_be_float(row.chrscid_a22_1) and float(row.chrscid_a22_1) > 0  and 
            row.chrscid_a25 in (self.utils.missing_code_list+[''])):
                return ('A. MOOD EPISODES: subject fulfills more than 4'
                ' criteria of depression but further questions are not asked: start checking a22, a22_1, a25')



    def approved_psychosis_diagnosis_check(
        self,
        row,
        forms,
        changed_output_vals
    ):
        """
        Generate QC flags for subject-specific psychosis diagnosis errors
        that were manually reviewed and approved for correction.
        """

        if self.timepoint != "baseline":
            return

        subject_id = str(row.subjectid).strip()

        if subject_id not in self.approved_psychosis_flags:
            return

        case = self.approved_psychosis_flags[subject_id]

        error_message = case.get("message", "")
        affected_variables = case.get("affected_variables", [])

        if not error_message or not affected_variables:
            return

        error_output = self.create_row_output(
            row,
            forms,
            affected_variables,
            error_message,
            changed_output_vals
        )

        self.final_output_list.append(error_output)