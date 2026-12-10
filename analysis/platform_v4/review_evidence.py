"""Report independent facts about delivery integrity, reconciliation and study design."""
import collections
import json
from pathlib import Path


def reconciliation(mode, planned, exported, differences):
    numeric = [r for r in differences if r['status'] == r['upstream_status'] == 'ok']
    failed = [r for r in differences if r['status'] != 'ok' and r['upstream_status'] != 'ok']
    nonpositive_raw = [r['raw_numerical_match'] for r in differences
                       if r['status']=='physical_nonpositive' and r.get('raw_numerical_match') is not None]
    mismatches = sum(not r['matched'] for r in differences)
    if mode == 'existing':
        state = 'recompute_not_requested'
    elif not differences:
        state = 'no_common_records'
    elif mismatches:
        state = 'mismatch'
    elif not numeric:
        state = 'failure_classification_only'
    else:
        state = 'numerically_consistent_on_common_success'
    return dict(integrity='hash_verified', recomputation=state,
                exported_predictions=exported, planned_predictions=planned,
                numeric_comparisons=len(numeric), failure_comparisons=len(failed),
                nonpositive_raw_comparisons=len(nonpositive_raw),
                nonpositive_raw_mismatches=nonpositive_raw.count(False),
                comparison_count=len(differences), mismatches=mismatches)


def research_scope(manifest, protocol, observations, card):
    design = manifest.get('research_design') or {}
    by_partition = collections.defaultdict(set)
    for row in observations:
        by_partition[row['partition']].add(row['fluid'])
    selected = sorted({r['fluid'] for r in observations})
    registered=set(protocol.get('fluids') or [])|set(design.get('target_fluids',[]))|set(design.get('family_by_fluid',{}))|set(design.get('heldout_fluids',[]))|set(design.get('calibration_fluids',[]))
    for members in protocol.get('fluid_families',{}).values():
        registered.update([members] if isinstance(members,str) else members)
    targets=sorted(registered or set(selected))
    synthetic = any('synthetic' in (r.get('doi','')+' '+r.get('data_kind','')).lower() for r in observations)
    data_kinds = dict(collections.Counter(r.get('data_kind','unknown') for r in observations))
    unit = design.get('holdout_unit', protocol.get('split','unknown'))
    heldout = sorted(by_partition['test'] - by_partition['train'] - by_partition['calibration'])
    return dict(target_fluids=targets, selected_fluids=selected,selected_outside_registered_targets=sorted(set(selected)-registered) if registered else [],fluid_observation_counts=dict(collections.Counter(r['fluid'] for r in observations)),registered_without_selected_observations=sorted(set(targets)-set(selected)), research_design=design, split=protocol.get('split'),
                holdout_unit=unit, training_fluids=sorted(by_partition['train']),
                calibration_fluids=sorted(by_partition['calibration']),
                test_fluids=sorted(by_partition['test']), wholly_heldout_fluids=heldout,
                family_by_fluid=design.get('family_by_fluid',{}),
                fluid_families=protocol.get('fluid_families',{}), data_kinds=data_kinds,
                synthetic_fixture=synthetic, independent_physical_evidence='not_established',
                design_execution='heldout_fluids_present' if heldout else 'within_fluid_evaluation',
                scientific_representativeness='requires_source_and_domain_review',
                source_independence='unknown', descriptor_metadata=card.get('descriptor_metadata',{}), parameter_scopes=card.get('parameter_records',{}),
                parameter_source=card.get('parameter_source'), source_run=manifest['run_id'])


def diagnostic_tables(out, differences):
    from report import csvout
    grouped = collections.defaultdict(list)
    for row in differences:
        grouped[row['model'],row['property'],row['phase'],row['status'],row['upstream_status'],row.get('discrepancy_class',classify_discrepancy(row))].append(row)
    summary=[]
    for key, rows in grouped.items():
        summary.append(dict(zip(['model','property','phase','status','upstream_status','discrepancy_class'],key),
                            records=len(rows), mismatches=sum(not r['matched'] for r in rows),
                            numerical_mismatches=sum(r['numerical_match'] is False for r in rows),
                            uncertainty_defined=sum(r['difference_over_reported_uncertainty'] is not None for r in rows)))
    csvout(Path(out)/'reconciliation_groups.csv',summary)
    return summary


def classify_discrepancy(row):
    if row['status']=='physical_nonpositive':
        agreement = row.get('raw_numerical_match')
        if agreement is not None:
            return 'nonpositive_raw_values_match' if agreement else 'nonpositive_raw_values_exceed_tolerance'
        if 'raw_value_exported_upstream' in row:
            return 'nonpositive_raw_value_not_exported_upstream' if not row['raw_value_exported_upstream'] else 'nonpositive_raw_value_not_comparable'
    if row['matched']:return 'matched_numeric_or_failure_classification'
    if row['status']=='physical_nonpositive':return 'finite_value_with_positive_property_filter; upstream_raw_value_may_be_unavailable'
    if row['status']==row['upstream_status']=='ok':return 'numeric_tolerance_exceeded'
    detail=row.get('recomputed_reason','')
    if 'density not unique' in detail:return 'density_branch_ambiguity_near_coexistence'
    if row['status']=='outside_domain':return 'declared_domain_difference'
    if row['status']=='ok' and 'saturation bracket' in row.get('upstream_reason',''):return 'upstream_coexistence_bracket_failure'
    if row['property'] in ['p_sat','rho_sat_l','rho_sat_l_molar']:return 'unresolved_coexistence_solver_difference'
    return 'unresolved_one_sided_failure'
