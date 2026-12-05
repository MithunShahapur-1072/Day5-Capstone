# HIPAA / DISHA Privacy Operations Manual (HIPAA-DISHA-2024)

_Synthetic demonstration content for the EHCR hackathon platform. Not legal advice._

## Breach Notification
HIPAA-BREACH-006 is governed by HIPAA.
Covered entities must notify affected individuals without unreasonable delay and no later than 60 calendar days after discovery of a breach, as set out in HIPAA-BREACH-006.
Breaches affecting 500 or more individuals also require notice to the regulator and to prominent media outlets.

## Minimum Necessary
HIPAA-MINNEC-008 is governed by HIPAA.
Under HIPAA-MINNEC-008 staff may access only the minimum PHI needed for the task. All AI prompts, logs and traces must be redacted of PHI before storage.
The Safe Harbor de-identification method removes 18 categories of identifiers, including names, geographic subdivisions smaller than a state, dates, phone numbers, SSNs and medical record numbers.

## Digital Health Data Consent
DISHA-CONSENT-009 is governed by DISHA.
DISHA-CONSENT-009 requires explicit, purpose-specific patient consent before digital health data is shared with another entity.
Tenant isolation: every record is partitioned by hospital_tenant_id and must never be returned to another tenant.
