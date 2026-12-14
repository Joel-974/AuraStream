"""
Input validation and quality checks for AuraStream disaster reports.
Distinguishes invalid records from valid records that simply lack optional fields.
"""

from typing import Any, List, Optional, Tuple
from pydantic import ValidationError

from classification.schemas import DisasterReportInput


def validate_report(raw_data: Any) -> Tuple[bool, List[str], Optional[DisasterReportInput]]:
    """
    Validate an incoming disaster report dictionary or DisasterReportInput.

    Returns:
        (is_valid, validation_errors, parsed_report)
    """
    errors: List[str] = []

    if isinstance(raw_data, DisasterReportInput):
        data_dict = raw_data.model_dump()
    elif isinstance(raw_data, dict):
        data_dict = raw_data
    else:
        return False, [f"Invalid input type: expected dict or DisasterReportInput, got {type(raw_data).__name__}"], None

    # Check report_id
    report_id = data_dict.get("report_id")
    if not isinstance(report_id, str) or not report_id.strip():
        errors.append("Missing or empty 'report_id'.")

    # Check text
    text = data_dict.get("text")
    if text is None or not isinstance(text, str) or not text.strip():
        errors.append("Missing, non-string, or empty 'text'.")

    if errors:
        return False, errors, None

    try:
        parsed = DisasterReportInput(**data_dict)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(x) for x in err.get("loc", []))
            msg = err.get("msg", "Validation error")
            errors.append(f"{loc}: {msg}" if loc else msg)
        return False, errors, None

    return True, [], parsed
