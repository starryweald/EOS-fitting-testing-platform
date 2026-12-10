"""Observation-level metrology for frozen runs. Blank fields mean unknown."""
import gzip
import json
import re
import tarfile
from collections import defaultdict

FIELDS = ("cross_source_exact_match", "collection", "input_release", "member", "line", "source_table",
          "source_block", "source_property_number", "source_member_sha256", "pdf_page", "native_property",
          "native_values", "native_coordinates", "method", "source_url", "license", "attribution", "measurement_identity",
          "input_transform", "native_uncertainty", "uncertainty_kind", "coverage_factor", "confidence_percent",
          "uncertainty_unknown_reason", "coverage_unknown_reason", "coordinate_uncertainty",
          "coordinate_uncertainty_unknown_reason", "correlation_group", "source_family",
          "experiment_batch", "reference_domain_status", "previously_viewed", "density_uncertainty_upper_bound", "check_PV", "composition_type",
          "composition_component", "fraction", "other_component")
THERMOML_ID = re.compile(r"^NIST:(.+):POMD(\d+):row(\d+):prop(\d+)$")
RAW_UNITS = {"rho_mass":"kg/m³","rho_sat_l":"kg/m³","rho_molar":"mol/m³","rho_sat_l_molar":"mol/m³",
             "p_sat":"kPa","cv":"J/(mol·K)","cp":"J/(mol·K)","speed_sound":"m/s"}


def capture(row):
    data = {field: row.get(field) or None for field in FIELDS}
    role = row.get("role")
    if not data["measurement_identity"]:
        data["measurement_identity"] = {
            "primary_purpose_archive":"direct_reported_thermoml",
            "author_adjusted_experimental_isotherms":"author_adjusted",
            "20K_equilibrium_hydrogen":"measured_equilibrium_composition",
            "paper_measurement":"paper_reported_measurement",
            "historical_vapor_pressure":"archive_transcription",
            "R1132E_sample_99.6_percent":"measured_composition_reported",
        }.get(role,"unknown")
    if role=="author_adjusted_experimental_isotherms":
        data["source_table"]="I"
        data["input_transform"]="T = °C + 273.15; p / Pa = atm × 101325; ρ / (mol/m³) = amagat × 44.738"
    elif role=="20K_equilibrium_hydrogen":
        data["source_table"]="1"
        data["input_transform"]="T as reported on NBS 1955 scale; p / Pa = atm × 101325; ρ / (mol/m³) = g mol/cm³ × 10⁶"
    elif role=="primary_purpose_archive":
        data["input_transform"]="T: K; p_input: kPa × 1000; property: " + (
            "kPa × 1000 to Pa" if row["property"]=="p_sat" else "native value in SI molar convention")
    if row.get("uncertainty") and not data["uncertainty_kind"]:
        data["uncertainty_kind"]="expanded" if role=="primary_purpose_archive" or data["coverage_factor"] or data["confidence_percent"] else "reported_unspecified"
    if role=="paper_measurement" and (match:=re.search(r"U95=\s*([\d.]+)\s*(.+)$",row.get("native_values",""))):
        value,unit=match.groups()
        data.update(native_uncertainty=json.dumps(dict(value=float(value),unit=unit,notation="U95"),ensure_ascii=False),
                    uncertainty_kind="expanded",confidence_percent="95")
    data["uncertainty_unknown_reason"] = data["uncertainty_unknown_reason"] or (
        "not_in_release" if not row.get("uncertainty") else None)
    data["coverage_unknown_reason"]=data["coverage_unknown_reason"] or (
        "not_reported_for_observation" if row.get("uncertainty") and not data["coverage_factor"] else None)
    data["coordinate_uncertainty_unknown_reason"]=data["coordinate_uncertainty_unknown_reason"] or (
        "not_registered_for_observation" if not data["coordinate_uncertainty"] else None)
    return data


def enrich_archive(rows, release_root):
    """Join only by the pinned ThermoML member/block/row/property key."""
    requested = defaultdict(lambda: defaultdict(list))
    for point in rows:
        match = THERMOML_ID.match(point["id"])
        if point["collection"]=="NIST_ThermoML" and point["member"] and match:
            doi, block, line, prop = match.groups()
            point.update(source_block=f"POMD{block}",source_property_number=prop)
            requested[point["member"]][int(block)].append((int(line),int(prop),point))
    if not requested:
        return []
    archive = release_root.parent/"raw"/"ThermoML.v2020-09-30.tgz"
    if not archive.is_file():
        return []
    import hashlib
    with archive.open("rb") as source:
        archive_hash = hashlib.file_digest(source,"sha256").hexdigest()
    if archive_hash!="231161b5e443dc1ae0e5da8429d86a88474cb722016e5b790817bb31c58d7ec2":
        raise ValueError("ThermoML 原始归档指纹与固定版本不一致")
    with tarfile.open(archive,"r|gz") as stream:
        for member in stream:
            if member.name not in requested:
                continue
            blocks=requested.pop(member.name)
            content=stream.extractfile(member).read()
            member_hash=hashlib.sha256(content).hexdigest()
            for block in json.loads(content).get("PureOrMixtureData",[]):
                selected=blocks.get(block.get("nPureOrMixtureDataNumber"),[])
                definitions={p["nPropNumber"]:p for p in block.get("Property",[])}
                variable_units={v["nVarNumber"]:v.get("VariableID",{}).get("VariableType",{})
                                for v in block.get("Variable",[])}
                for line,prop,point in selected:
                    raw=block["NumValues"][line-1]
                    value=next(v for v in raw["PropertyValue"] if v["nPropNumber"]==prop)
                    unc=value.get("CombinedUncertainty",{})
                    definition=definitions[prop].get("CombinedUncertainty",{})
                    if not isinstance(unc,dict): unc={}
                    if not isinstance(definition,dict): definition={}
                    expanded=unc.get("nCombExpandUncertValue")
                    point["source_member_sha256"]=member_hash
                    point["native_coordinates"]=json.dumps(dict(
                        variables=[dict(id=v["nVarNumber"],value=v.get("nVarValue"),definition=variable_units.get(v["nVarNumber"]))
                                   for v in raw.get("VariableValue",[])],
                        constraints=[dict(value=v.get("nConstraintValue"),definition=v.get("ConstraintID"))
                                     for v in block.get("Constraint",[])]),ensure_ascii=False,separators=(",",":"))
                    if expanded is not None:
                        point["native_uncertainty"]=json.dumps(dict(value=expanded,unit=RAW_UNITS.get(point["property"]),
                            assessment=unc,definition=definition),ensure_ascii=False,separators=(",",":"))
                        point["confidence_percent"]=definition.get("nCombUncertLevOfConfid")
                        point["coverage_factor"]=definition.get("nCombUncertCoverageFactor") or definition.get("nCombUncertFactor")
                        if not point["coverage_factor"] and (factor:=re.search(r"(?:^|:)UFactor:(\d+(?:\.\d+)?)(?:$|:)",point.get("method") or "",re.I)):
                            point["coverage_factor"]=factor.group(1)
                        if point["coverage_factor"]:
                            point["coverage_unknown_reason"]=None
                    coordinates={field:[v for v in nodes if any("uncert" in k.lower() for k in v)]
                                 for field,nodes in (("variable",raw.get("VariableValue",[])),("constraint",block.get("Constraint",[])))}
                    if any(coordinates.values()):
                        point["coordinate_uncertainty"]=json.dumps(coordinates,ensure_ascii=False,separators=(",",":"))
                        point["coordinate_uncertainty_unknown_reason"]=None
            if not requested:
                break
    return [dict(path=str(archive),sha256=archive_hash)]
