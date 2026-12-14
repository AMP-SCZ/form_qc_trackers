
"""Export SCID outcome calculation dependencies from the REDCap data dictionary."""

import csv
import json
import re
from pathlib import Path
import ast


# --------------------------------------------------
# Load input files
# --------------------------------------------------
SCID_FUNCTIONS = {
    "create_scid5",
    "create_scid5_affective",
    "create_scid5_bipolar_diff",
    "create_scid5_mdd_diff",
    "create_scid5_substance",
}


def extract_scid_outcome_variables(source_path):
    """Extract SCID outcome inputs without running clinical calculations."""

    tree = ast.parse(
        Path(source_path).read_text(encoding="utf-8")
    )

    variables = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if not isinstance(node.func, ast.Name):
            continue

        if node.func.id not in SCID_FUNCTIONS:
            continue

        # First argument is the calculated outcome name.
        for argument in node.args[1:]:
            for item in ast.walk(argument):
                if (
                    isinstance(item, ast.Constant)
                    and isinstance(item.value, str)
                    and item.value.startswith("chrscid_")
                ):
                    variables.add(item.value)

    if not variables:
        raise ValueError("No SCID outcome inputs found.")

    return sorted(variables)

def load_scid_outcome_variables(json_path):
    """Load the existing SCID outcome input variables."""

    with open(json_path, "r", encoding="utf-8") as file:
        variables = json.load(file)

    if not isinstance(variables, list):
        raise ValueError("Expected a list of SCID outcome variables.")

    return variables


def load_data_dictionary(csv_path):
    """Load REDCap data dictionary indexed by field name."""

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        return {
            row["Variable / Field Name"]: row
            for row in reader
            if row.get("Variable / Field Name")
        }


# --------------------------------------------------
# Extract calculation dependencies
# --------------------------------------------------

def extract_calculated_dependencies(variable, data_dictionary):
    """Return fields referenced in a REDCap calculated field."""

    field = data_dictionary.get(variable)

    if not field or field["Field Type"].strip().lower() != "calc":
        return []

    formula = field["Choices, Calculations, OR Slider Labels"]

    return sorted(set(re.findall(r"\[([^\[\]]+)\]", formula)))


def get_all_dependencies(variable, data_dictionary, visited=None):
    """Recursively collect direct and nested calculation dependencies."""

    if visited is None:
        visited = set()

    if variable in visited:
        return set()

    visited.add(variable)

    dependencies = set(
        extract_calculated_dependencies(variable, data_dictionary)
    )

    for dependency in list(dependencies):
        dependencies.update(
            get_all_dependencies(dependency, data_dictionary, visited)
        )

    return dependencies


# --------------------------------------------------
# Generate dependency JSON
# --------------------------------------------------

def export_scid_dependencies(variables, data_dictionary, output_path):
    """Validate and export dependencies for all SCID outcome inputs."""

    dependency_mapping = {}
    all_dependencies = set()

    for variable in variables:
        parent = variable.split("___")[0]

        if parent not in data_dictionary:
            raise ValueError(
                f"SCID input missing from data dictionary: {variable}"
            )

        if parent != variable:
            field_type = data_dictionary[parent]["Field Type"].strip().lower()

            if field_type != "checkbox":
                raise ValueError(
                    f"Expected checkbox field for: {variable}"
                )

        dependencies = get_all_dependencies(parent, data_dictionary)

        dependency_mapping[variable] = {
            "dependencies": sorted(dependencies)
        }

        all_dependencies.update(dependencies)

    # Validate every referenced field.
    missing = [
        dependency
        for dependency in sorted(all_dependencies)
        if dependency.split("___")[0] not in data_dictionary
    ]

    if missing:
        raise ValueError(
            "Dependencies missing from data dictionary: "
            + ", ".join(missing)
        )

    # Write the output only after validation succeeds.
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(dependency_mapping, file, indent=2)

    print(f"SCID outcome inputs: {len(variables)}")
    print(f"Unique calculation dependencies: {len(all_dependencies)}")
    print(f"Dependency JSON created: {output_path}")

def refresh_scid_dependencies(
    source_path,
    variables_path,
    dictionary_path,
    output_path,
):
    """Refresh SCID inputs and REDCap calculation dependencies."""

    variables = extract_scid_outcome_variables(source_path)
    data_dictionary = load_data_dictionary(dictionary_path)

    # Validate and generate dependency mapping first.
    export_scid_dependencies(
        variables,
        data_dictionary,
        output_path,
    )

    # Update direct inputs only after dependency validation succeeds.
    Path(variables_path).write_text(
        json.dumps(variables, indent=4) + "\n",
        encoding="utf-8",
    )

    return variables


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[3]
    dependencies_dir = project_root / "dependencies"

    refresh_scid_dependencies(
        source_path=Path(__file__).with_name("outcome_calculations.py"),
        variables_path=dependencies_dir / "scid_outcome_variables.json",
        dictionary_path=dependencies_dir / "data_dictionary" / "current_data_dictionary.csv",
        output_path=dependencies_dir / "scid_outcome_dependencies.json",
    )