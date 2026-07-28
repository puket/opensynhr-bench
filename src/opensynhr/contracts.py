from __future__ import annotations

from enum import StrEnum


class ContractType(StrEnum):
    PERMANENT = "PERMANENT"
    FIXED_TERM = "FIXED_TERM"


class LaborType(StrEnum):
    DIRECT = "DIRECT"
    INDIRECT = "INDIRECT"


class SeparationType(StrEnum):
    VOLUNTARY_RESIGNATION = "VOLUNTARY_RESIGNATION"
    TERMINATION_EMPLOYER = "TERMINATION_EMPLOYER"
    RETIREMENT = "RETIREMENT"
    CONTRACT_END = "CONTRACT_END"
    INTERNAL_TRANSFER = "INTERNAL_TRANSFER"
    DEATH = "DEATH"
    MUTUAL_SEPARATION = "MUTUAL_SEPARATION"
    ABANDONMENT = "ABANDONMENT"
    OTHER_NON_TARGET = "OTHER_NON_TARGET"


class OfficialSplit(StrEnum):
    TRAIN = "train"
    EMBARGO = "embargo"
    VALIDATION = "validation"
    TEST = "test"
    FOLLOWUP = "followup"


TARGET_SEPARATION_TYPE = SeparationType.VOLUNTARY_RESIGNATION

COMPETING_SEPARATION_TYPES: frozenset[SeparationType] = frozenset(
    {
        SeparationType.TERMINATION_EMPLOYER,
        SeparationType.RETIREMENT,
        SeparationType.CONTRACT_END,
        SeparationType.INTERNAL_TRANSFER,
        SeparationType.DEATH,
        SeparationType.MUTUAL_SEPARATION,
        SeparationType.ABANDONMENT,
        SeparationType.OTHER_NON_TARGET,
    }
)

PROHIBITED_CLEAN_FEATURE_FIELDS: frozenset[str] = frozenset(
    {
        "notice_date",
        "last_working_date",
        "separation_type",
        "reason_code",
        "resignation_request_status",
        "exit_interview_status",
        "offboarding_status",
        "replacement_requisition",
        "final_pay_amount",
        "severance_amount",
        "badge_deactivation_date",
        "account_disable_date",
        "clearance_status",
        "voluntary_attrition_90d",
    }
)
