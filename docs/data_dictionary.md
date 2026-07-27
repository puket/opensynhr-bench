# Data Dictionary v0.1

## employee_master
| Field | Type | Description |
|---|---|---|
| synthetic_person_id | string | Stable synthetic person identifier |
| employment_episode_id | string | One employment episode |
| hire_date | date | Episode start date |
| birth_year | integer | Synthetic year of birth |
| sex_group | category | Protected audit variable |
| education_level | category | Synthetic education level |
| distance_band | category | Coarsened commuting-distance band |
| contract_type | category | Permanent or fixed-term |
| labor_type | category | Direct or indirect labor |

## organization_history
| Field | Type | Description |
|---|---|---|
| employment_episode_id | string | Employment episode |
| effective_start | datetime | Start of business validity |
| effective_end | datetime/null | End of business validity |
| recorded_at | datetime | When the record became available |
| department_code | category | Synthetic department |
| production_line | category/null | Synthetic line |
| job_level | category | Synthetic job level |
| salary_band | category | Synthetic compensation band |
| shift_code | category | Shift assignment |
| supervisor_cluster | category | Synthetic supervisor cluster |

## attendance_daily
| Field | Type | Description |
|---|---|---|
| employment_episode_id | string | Employment episode |
| work_date | date | Calendar date |
| scheduled_hours | float | Planned hours |
| actual_hours | float | Actual hours |
| overtime_hours | float | Overtime hours |
| late_minutes | integer | Minutes late |
| early_leave_minutes | integer | Minutes leaving early |
| absence_code | category/null | Synthetic absence category |
| shift_code | category | Daily shift |

## separation_events
| Field | Type | Description |
|---|---|---|
| employment_episode_id | string | Employment episode |
| notice_date | date/null | Synthetic notice date |
| last_working_date | date | Synthetic final working date |
| separation_type | category | Voluntary, termination, retirement, contract end, transfer |
| reason_code | category | Synthetic reason |
| recorded_at | datetime | Event availability time |

## employee_month_features
| Field | Type | Description |
|---|---|---|
| employment_episode_id | string | Episode identifier |
| reference_date | date | Month-end reference date |
| tenure_months | integer | Tenure at reference date |
| overtime_hours_1m | float | Prior 1-month OT |
| overtime_hours_3m | float | Prior 3-month OT |
| overtime_hours_6m | float | Prior 6-month OT |
| absence_days_1m | float | Prior 1-month absence |
| absence_days_3m | float | Prior 3-month absence |
| absence_days_6m | float | Prior 6-month absence |
| shift_rotation_3m | integer | Shift changes in prior 3 months |
| complete_followup_90d | boolean | Whether 90-day outcome is observable |
| competing_event_90d | boolean | Competing event within horizon |
| voluntary_attrition_90d | integer/null | Official label |
| official_split | category | train, embargo, validation, test, followup |
