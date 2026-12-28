# Security Remediation Report: P0 Findings F-01 & F-02

**Date:** 2026-12-28  
**Scope:** Strictly P0 security findings **F-01** (Cross-Tenant Global Model Promotion) and **F-02** (RBAC Privilege Escalation, Cross-Tenant User Co-option, Account Enumeration, and Ownership Lifecycle) identified in `docs/INDEPENDENT_AUDIT_REPORT.md`.  
**Out-of-Scope (Unchanged):** F-03 through F-23 (ML data leakage, Dockerfiles, general DB concurrency outside F-02, Celery/Redis failover, frontend refresh stampede, Model B feature skew, MLflow Windows URI handling, standalone inference server auth, resume scanner/parser, CrossAttention gradients).

---

## A. Executive Summary

| Finding | Severity | Status | Summary |
|---|---|---|---|
| **F-01** — Cross-Tenant Global Model Promotion | P0 | **RESOLVED** | Decoupled global model promotion from tenant-scoped `Permission.ML_MANAGE`. Introduced explicit server-side `User.is_platform_admin` flag and `PlatformPermission.PLATFORM_MODEL_PROMOTE` capability enforced at both API (`require_platform_permission`) and service (`MLOpsService.promote_model`) boundaries with live DB verification, denial/success auditing, and out-of-band CLI bootstrapping (`scripts/bootstrap_platform_admin.py`). |
| **F-02** — RBAC Privilege Escalation & Cross-Tenant User Co-option | P0 | **RESOLVED** | Extracted all organization membership, invitation, role-update, removal, and ownership logic into `OrganizationService`. Enforced centralized server-side role hierarchy (`ROLE_HIERARCHY_RANK`, `ASSIGNABLE_ROLES_BY_ACTOR`, `assert_can_assign_role`, `can_manage_target_member`). Disabled legacy direct user attachment (`POST /api/v1/organizations/members` -> `403` + audit). Implemented privacy-preserving, single-use, expiring, SHA-256 hashed, recipient-bound consent invitations (`organization_invitations`) and atomic owner-only ownership transfer. |

- **Verdict for F-01 & F-02:** **BOTH P0 FINDINGS RESOLVED.**
- **Platform Production Readiness:** **NOT YET PRODUCTION READY.** Resolving F-01 and F-02 closes the two backend authorization P0 vulnerabilities, but other audit blockers — notably **F-03** (P0 ML data leakage / synthetic production stage) and P1 blockers **F-04..F-12** — remain intentionally untouched in this scoped remediation.
- **Remaining Verification Limitations:** Concurrency and migration tests were verified on local SQLite (with `CELERY_TASK_ALWAYS_EAGER=true`); live **PostgreSQL 16** multi-connection concurrency verification and production email delivery hookup for invitation tokens remain required before staging/production launch.

---

## B. Root Cause Analysis

### F-01: Cross-Tenant Global Model Promotion

- **Original Vulnerability:** `POST /api/v1/ml/models/promote` authorized mutations of the global filesystem `ModelRegistry` (`models_store/registry_index.json`) using tenant-scoped `Permission.ML_MANAGE`.
- **Root Cause:** Authorization scope mismatch. Every self-registered organization's `owner`, `admin`, and `ml_engineer` possessed `Permission.ML_MANAGE` within their own tenant, while `ModelRegistry` is a singleton global resource shared across all tenants. Additionally, `MLOpsService.promote_model()` performed no independent authorization check at the service layer.
- **Exploitation Scenario:** An attacker registers a free account via `POST /api/v1/auth/register` (becoming `owner` of a new tenant with `ML_MANAGE`), then calls `POST /api/v1/ml/models/promote` to change the global active `production` model version served to every competing organization on the platform.
- **Affected Endpoints & Internal Services:**
  - `POST /api/v1/ml/models/promote` (`backend/app/api/v1/ml_ops.py`)
  - `MLOpsService.promote_model()` (`backend/app/services/mlops_service.py`)
  - Verified via full repository symbol scan that no other backend endpoint, service, or standalone inference route (`ml/inference/server.py`) mutates `ModelRegistry`.
- **Security Impact:** Complete cross-tenant ML integrity compromise; any tenant could degrade or manipulate candidate matching/ranking across all organizations.

### F-02: RBAC Privilege Escalation & Cross-Tenant User Co-option / Enumeration

- **Original Vulnerability:** `POST /api/v1/organizations/members` performed raw ORM queries inside the route handler, accepted `role="owner"` from any actor with `Permission.MEMBERS_MANAGE` (including `admin`), validated `email` as plain `str`, and silently looked up existing `User` rows across all tenants to attach them without consent and return their private `full_name`.
- **Root Cause:**
  1. Missing centralized role hierarchy policy — having `MEMBERS_MANAGE` was conflated with authority to grant any role (including `owner`).
  2. Missing consent/invitation boundary — direct email lookup against the global `users` table enabled cross-tenant account co-option and PII/account-existence enumeration.
  3. Missing controlled ownership lifecycle — no owner-only transfer flow or ownerless-organization invariant protection.
  4. Violation of API -> Service -> Repository -> ORM layering in `organizations.py`.
- **Exploitation Scenario:**
  1. An organization `admin` submits `POST /api/v1/organizations/members` with `role="owner"` to create an attacker-controlled `owner` account, escalating vertically above their authorized scope.
  2. An `admin` in Org A submits arbitrary victim email addresses belonging to Org B (`bob@orgb.ai`); the API silently attaches Bob to Org A without consent and returns Bob's private `full_name` in `MemberOut`, disclosing account existence and PII across tenant boundaries.
- **Affected Endpoints & Internal Services:**
  - `POST /api/v1/organizations/members` (`backend/app/api/v1/organizations.py`)
  - `MemberInviteRequest` (`backend/app/schemas/common.py`)
  - `Membership` creation paths audited across `backend/app/` (`auth_service.py`, `organization_service.py`).
- **Security Impact:** Vertical privilege escalation (`admin` -> `owner`), unauthorized cross-tenant membership attachment, and cross-tenant user PII disclosure / enumeration.

---

## C. Implemented Fixes

### Changed & Added Files

| File | Purpose |
|---|---|
| `backend/app/core/security.py` | Added `PlatformPermission` (`PLATFORM_MODEL_PROMOTE`, `PLATFORM_ADMIN_MANAGE`), `get_platform_permissions()`, centralized `ROLE_HIERARCHY_RANK`, `ASSIGNABLE_ROLES_BY_ACTOR`, `INVITABLE_ROLES`, `can_assign_role()`, `assert_can_assign_role()`, `can_manage_target_member()`, and `generate_invitation_token()` (256-bit `secrets.token_urlsafe(32)` + SHA-256 digest). |
| `backend/app/models/__init__.py` | Added server-controlled `User.is_platform_admin` (`Boolean`, default `False`, `server_default="false"`) and `OrganizationInvitation` ORM model with DB check constraints forbidding `'owner'` invitations (`role IN ('admin', 'recruiter', 'ml_engineer', 'viewer')`) and constraining `status`. |
| `backend/alembic/versions/0002_f01_f02_security_controls.py` | Narrowly scoped, reversible Alembic migration adding `users.is_platform_admin` and `organization_invitations` (with inspector guards for compatibility with `0001_initial_schema`). |
| `backend/app/schemas/auth.py` | Exposed server-derived `is_platform_admin` and `platform_permissions` on `CurrentUserResponse`; added `ConfigDict(extra="forbid")` on `RegisterRequest`. |
| `backend/app/schemas/ml.py` | Added `ConfigDict(extra="forbid")` on `ModelPromoteRequest` so extra privilege fields are rejected at schema validation. |
| `backend/app/schemas/common.py` | Upgraded `MemberInviteRequest.email` to `EmailStr`, disallowed `"owner"` in role patterns, added `ConfigDict(extra="forbid")`, and added typed invitation, role-update, and ownership-transfer schemas (`InvitationCreateRequest`, `InvitationCreatedResponse`, `InvitationAcceptRequest`, `InvitationRegisterAcceptRequest`, `MemberRoleUpdateRequest`, `OwnershipTransferRequest`, `OwnershipTransferResponse`). |
| `backend/app/api/deps.py` | Derived `is_platform_admin` and `platform_permissions` live from DB in `get_current_auth()` into frozen `AuthContext`; added `require_platform_permission()` dependency auditing `platform.permission_denied` before returning `403`. |
| `backend/app/api/v1/auth.py` | Returned `is_platform_admin` and `platform_permissions` on `GET /api/v1/auth/me`. |
| `backend/app/api/v1/ml_ops.py` | Replaced `require_permission(Permission.ML_MANAGE)` on `POST /api/v1/ml/models/promote` with `require_platform_permission(PlatformPermission.PLATFORM_MODEL_PROMOTE)` and passed full `AuthContext` into `MLOpsService.promote_model()`. |
| `backend/app/services/mlops_service.py` | Enforced live DB re-verification of `User.is_active` and `User.is_platform_admin` inside `MLOpsService.promote_model()` prior to calling `ModelRegistry.promote_to_production()`. Audited `ml.model_promote_denied`, `ml.model_promote_failed`, and `ml.model_promoted` with `previous_version`, `requested_version`, `platform_authorization_context`, `request_id`, and zero internal artifact paths. |
| `backend/app/services/organization_service.py` | New dedicated service enforcing API -> Service -> Repository -> ORM separation for org settings, member listing, blocking legacy direct member creation, privacy-preserving invitation creation/listing/revocation/acceptance/registration, hierarchy-enforced role updates, tenant-scoped member removal, and atomic ownership transfer. |
| `backend/app/api/v1/organizations.py` | Refactored to thin router delegating to `OrganizationService`; disabled `POST /organizations/members` (`403`); added `/invitations`, `/invitations/{id}`, `/invitations/accept`, `/invitations/register`, `/members/{id}/role`, `/members/{id}`, and `/ownership/transfer`. |
| `scripts/bootstrap_platform_admin.py` | Out-of-band operator CLI to grant or revoke `User.is_platform_admin` with mandatory `--reason` and `platform.admin_granted` / `platform.admin_revoked` audit events; zero hardcoded credentials. |
| `backend/tests/test_auth_and_rbac.py` | Updated viewer creation setup in `test_rbac_enforcement_for_viewer_and_recruiter` from legacy disabled endpoint to consent-based `/organizations/invitations` -> `/organizations/invitations/register` without weakening any RBAC assertions. |
| `backend/tests/test_f01_global_model_promotion.py` | New comprehensive F-01 regression suite (API + service + CLI bootstrap + revocation + zero-mutation verification). |
| `backend/tests/test_f02_rbac_invitations_ownership.py` | New comprehensive F-02 regression suite (role hierarchy, enumeration prevention, production token omission, consent acceptance, replay/expiry/revocation, org switching, concurrent ownership transfer, audit trail). |

### Authorization Policies

1. **Platform vs. Tenant Scope Separation (F-01):**
   - Tenant RBAC roles (`owner`, `admin`, `recruiter`, `ml_engineer`, `viewer`) never grant `PlatformPermission` capabilities.
   - `User.is_platform_admin` is read live from PostgreSQL/SQLite on every request (`get_current_auth`) and re-verified from DB inside `MLOpsService.promote_model()`. Revoking the flag takes effect immediately, even for an unexpired JWT.
   - `POST /api/v1/ml/models/promote` fails with `403` before touching `ModelRegistry`, causing zero filesystem or metadata side effects.

2. **Centralized Role Assignment Hierarchy (F-02):**
   - `ROLE_HIERARCHY_RANK`: `viewer(10) < recruiter(20) = ml_engineer(20) < admin(30) < owner(40)`.
   - `ASSIGNABLE_ROLES_BY_ACTOR`:
     - `owner`: `admin`, `recruiter`, `ml_engineer`, `viewer` (never `owner` via invitation/update — ownership changes exclusively via `POST /api/v1/organizations/ownership/transfer`).
     - `admin`: `recruiter`, `ml_engineer`, `viewer` (cannot invite/assign `admin` or `owner`, cannot modify/remove other `admin`s or `owner`s, cannot revoke `owner`-issued `admin` invitations).
     - `recruiter`, `ml_engineer`, `viewer`: no assignable roles.
   - Users cannot modify their own role or remove their own active membership.
   - All request schemas use `ConfigDict(extra="forbid")` to reject unexpected fields (`is_platform_admin`, `organization_id`, etc.).

3. **Consent-Based Invitation & Anti-Enumeration Lifecycle (F-02):**
   - Legacy `POST /api/v1/organizations/members` returns `403` and logs `organization.direct_member_add_blocked`.
   - `POST /api/v1/organizations/invitations` **never queries the `users` table**, returning identical HTTP `201` status, schema keys, and message regardless of whether the target email exists in another tenant.
   - Raw 256-bit invitation tokens are stored strictly as SHA-256 hashes (`token_hash`, unique indexed) with configurable expiration (`1..336` hours, default `72h`).
   - **Production Token Omission (Hardening from Stage 6 Self-Review):** `invitation_token` is populated in the creator's API response **only** when `app_env in ("development", "test")` and is `None` in `staging`/`production` (where tokens must be delivered out-of-band to the recipient's inbox), preventing an inviting admin from probing `/invitations/register` with the raw token to enumerate or hijack accounts.
   - Existing users explicitly consent via authenticated `POST /api/v1/organizations/invitations/accept`, which verifies `authenticated_user.email == invitation.invited_email` and attaches membership strictly to `invitation.organization_id` with `invitation.role` without altering memberships in any other organization.
   - New users self-register via `POST /api/v1/organizations/invitations/register`.

4. **Transactional & Concurrency Protections (F-02):**
   - **Single-use invitation claim:** Atomic conditional `UPDATE organization_invitations SET status='accepted', ... WHERE id=:id AND status='pending'` checking `rowcount == 1` inside the transaction before creating `Membership` (with rollback on `IntegrityError`).
   - **Atomic ownership transfer:** Only an active DB-verified `owner` may transfer ownership to an existing active member of the same organization. Uses conditional `UPDATE memberships SET role=:new_role WHERE id=:actor_id AND organization_id=:org_id AND role='owner' AND is_active=true` (`rowcount == 1`) followed by conditional promotion of target (`rowcount == 1`) and a post-update active-owner count invariant check (`owner_count >= 1`), rolling back on any conflict (`409 Conflict`).

---

## D. Regression Test Matrix

Executed commands:
- `d:\talent-intelligence-platform\.venv\Scripts\ruff.exe check backend ml scripts` -> `All checks passed!`
- `d:\talent-intelligence-platform\.venv\Scripts\mypy.exe backend/app ml` -> `Success: no issues found in 73 source files`
- `$env:CELERY_TASK_ALWAYS_EAGER='true'; d:\talent-intelligence-platform\.venv\Scripts\pytest.exe ml/tests backend/tests -v` -> **`26 passed, 1 skipped in 32.31s`** (`ml/tests/test_models.py:149` skipped due to local CPU-only PyTorch wheel).

| Test | Expected Result | Actual Result | Status |
|---|---|---|---|
| F-01: Anonymous `POST /api/v1/ml/models/promote` | `401 Unauthorized`, zero registry mutation | `401`, `registry_index.json` byte-identical | PASS |
| F-01: Viewer, Recruiter, ML Engineer (`ML_MANAGE`), Tenant Admin, Tenant Owner A, Tenant Owner B promote global model | `403 Forbidden`, zero registry mutation, `platform.permission_denied` audited (>= 6 events) | All 6 denied (`403`), zero registry change, >= 6 audit events verified | PASS |
| F-01: Payload tampering (`is_platform_admin: true`, `platform_permissions`) on `/promote` & `/auth/register` | Rejected (`403`/`422`), zero mutation | `/promote` rejected (`422`), `/register` rejected (`422`) | PASS |
| F-01: Service-level bypass (`MLOpsService.promote_model` called directly with forged in-memory `AuthContext(is_platform_admin=True)`) | `AuthorizationError` via live DB check, `ml.model_promote_denied` audited, zero mutation | `AuthorizationError` raised, audit logged, registry unchanged | PASS |
| F-01: Authorized platform admin bootstrapped via `scripts/bootstrap_platform_admin.py` promotes `matching:v2` | `200 OK`, `v2 -> production`, `v1 -> archived`, `ml.model_promoted` audited without internal paths | `200 OK`, stage transitioned, audit verified path-free | PASS |
| F-01: Platform admin revoked via CLI while holding valid JWT | Immediate `403 Forbidden` on next promote call, zero mutation | `403 Forbidden`, `v2` remained `production` | PASS |
| F-02: Legacy `POST /api/v1/organizations/members` | `403 Forbidden`, `organization.direct_member_add_blocked` audited | `403 Forbidden` | PASS |
| F-02: Admin invites `owner`, `OWNER`, `admin`, `platform_admin`, `superadmin` | Rejected (`403`/`422`) | All rejected (`403`/`422`) | PASS |
| F-02: Owner invites `owner` directly | Rejected (`403`/`422`); must use ownership transfer | Rejected (`422`) | PASS |
| F-02: Admin self-role update, owner demotion, recruiter -> admin promotion, or revoking owner's `admin` invitation | `403 Forbidden`, roles unchanged | All returned `403`, DB roles unchanged | PASS |
| F-02: Admin legitimately updates recruiter -> `ml_engineer` | `200 OK` | `200 OK`, role updated | PASS |
| F-02: Viewer & Recruiter attempt invitation or role update | `403 Forbidden` | All returned `403` | PASS |
| F-02: Extra payload field `is_platform_admin: true` on invitation creation | `422 Unprocessable Entity` | `422` | PASS |
| F-02: Cross-tenant invitation creation (`bob@orgb.ai` vs `nobody@unknown.ai`) | Identical `201` status/keys/message, no Bob PII leaked, Bob NOT attached to Org A | Identical responses, zero PII, Bob absent from Org A members | PASS |
| F-02: Production mode (`app_env="production"`) invitation creation | `invitation_token` is `None` (anti-enumeration/anti-hijack) | `prod_inv.invitation_token is None` | PASS |
| F-02: Unrelated authenticated account (Charlie) accepts Bob's invitation | `403 Forbidden` | `403 Forbidden` | PASS |
| F-02: Tampered invitation token or extra `organization_id` redirect field | `422 Unprocessable Entity` | `422` for both | PASS |
| F-02: Bob consents & accepts Org A invitation, switches to Org A via `organization_slug`, replays token | `200 OK` (single `recruiter` membership); Org A login has `recruiter` role only; replay returns `422` | Verified `recruiter` role in Org A (`403` on invite), replay `422` | PASS |
| F-02: Removing Bob from Org A + cross-tenant membership PATCH/DELETE probing | Org A removal `200` leaves Org B `owner` intact; probing Org B membership ID returns `404` | Bob remained `owner` in Org B; cross-tenant PATCH/DELETE returned `404` | PASS |
| F-02: Revoked & expired invitation acceptance | `422 Unprocessable Entity` | Both returned `422` | PASS |
| F-02: Ownership transfer (non-owner denied `403`, outsider denied `404`, owner deletion denied `403`) | All denied with zero mutation | All denied (`403`/`404`/`403`) | PASS |
| F-02: Concurrent ownership transfer race (2 threads transferring Founder -> Admin1 & Admin2 on SQLite) | Exactly 1 succeeds (`200`), 1 conflicts/denied (`403`/`409`), exactly 1 active owner in DB, audited | Verified 1x `200`, 1x `403`/`409`, exactly 1 active owner, audit events present | PASS |
| Regression: Existing auth/refresh rotation/reuse/RBAC (`test_auth_and_rbac.py`) | 3/3 pass | 3/3 passed | PASS |
| Regression: Tenant isolation & resume security (`test_tenant_isolation_and_security.py`) | 2/2 pass | 2/2 passed | PASS |
| Regression: Full ML flows, idempotency, Alembic `upgrade head` -> `downgrade base` -> `upgrade head` (`test_talent_ml_concurrency_idempotency.py`) | 2/2 pass | 2/2 passed | PASS |
| Regression: ML model, pipeline, metric, training & inference suites (`ml/tests/`) | 15 passed, 1 skipped (CUDA) | 15 passed, 1 skipped (CUDA) | PASS |

---

## E. Database and Migration Impact

- **Schema Changes Required:** Yes, narrowly scoped to F-01 and F-02 via `backend/alembic/versions/0002_f01_f02_security_controls.py` (`down_revision = "0001_initial_schema"`):
  1. Adds `users.is_platform_admin` (`BOOLEAN NOT NULL DEFAULT false`).
  2. Creates `organization_invitations` table with unique `token_hash`, composite index `(organization_id, invited_email, status)`, foreign keys to `organizations(id)` (`ON DELETE CASCADE`) and `users(id)` (`ON DELETE SET NULL`), and DB check constraints enforcing non-owner roles and valid lifecycle states.
- **Reversibility:** Fully reversible (`downgrade()` drops `organization_invitations` and drops `users.is_platform_admin` using `op.batch_alter_table`). Verified via `test_alembic_upgrade_and_downgrade_migrations` (`upgrade head` -> `downgrade base` -> `upgrade head`) on SQLite.
- **Backward Compatibility / Breaking Security Change:**
  - `POST /api/v1/organizations/members` is intentionally **disabled (`403`)** because its prior contract directly enabled cross-tenant user co-option and account enumeration. Clients must migrate to `POST /api/v1/organizations/invitations` + recipient acceptance (`/invitations/accept` or `/invitations/register`).
  - `POST /api/v1/ml/models/promote` now requires `User.is_platform_admin = true`; existing tenant owners/admins/ML engineers will receive `403` until explicitly bootstrapped out-of-band.
- **Deployment Considerations:** Run `alembic -c backend/alembic.ini upgrade head` before starting updated API replicas. Because `users.is_platform_admin` has `server_default=false`, existing user rows default safely to non-platform-admin with zero elevated defaults.

---

## F. Remaining Risks

1. **PostgreSQL 16 Live Concurrency Verification (Mandatory Before Staging/Prod):**
   - All F-01/F-02 tests and the concurrent ownership-transfer test ran against local **SQLite**, not **PostgreSQL 16**. SQLite serializes writes at the file-lock level and does not fully exercise PostgreSQL `READ COMMITTED` MVCC concurrent `UPDATE` interleavings, `alembic upgrade head` against an existing PostgreSQL schema, or concurrent invitation acceptance under multiple API workers.
   - **Action Required:** Run the F-01/F-02 suites and a multi-connection PostgreSQL concurrency test against live PostgreSQL 16 before staging promotion.
2. **Production Out-of-Band Email Delivery for Invitations:**
   - In `staging`/`production`, `POST /api/v1/organizations/invitations` deliberately omits `invitation_token` (`None`) so the inviting admin cannot probe `/invitations/register`. An outbound transactional email provider (SMTP/SES/Postmark) must be wired to deliver the raw token solely to `invited_email` before enabling user invitations in production.
3. **Frontend UI Alignment (Out of Scope for Backend Remediation):**
   - `frontend/src/pages/ModelVersionsPage.tsx` still gates the "Promote" button on tenant `ml:manage` rather than `platform_permissions` (`platform:model:promote`), and `frontend/src/pages/SettingsPage.tsx` still posts to legacy `POST /api/v1/organizations/members`. Backend security controls strictly enforce authorization regardless of frontend state, so unauthorized clicks safely return `403`, but frontend screens should be updated in a dedicated UI follow-up.
4. **Other Independent Audit Findings Remain Open:**
   - **F-03 [P0]** (ML data leakage & synthetic production promotion) and **F-04..F-12 [P1]** (Docker build fixes, refresh/idempotency/optimistic-lock DB races, Redis/Celery failover, frontend refresh stampede, Model B feature skew, MLflow Windows URI bug, unauthenticated `:8001` inference server, AV scanner / DOCX ZIP-bomb / PDF parsing / PII anonymization, `CrossAttentionMatcher` gradients) were strictly excluded from this task and remain open deployment blockers.

---

## G. Deployment Guidance

Do **not** deploy to production until the remaining out-of-scope audit blockers (F-03..F-12) and PostgreSQL 16 verification are completed. When rolling out F-01 & F-02 into a controlled staging/production environment:

1. **Apply Database Migration:**
   ```bash
   alembic -c backend/alembic.ini upgrade head
   ```
2. **Bootstrap Initial Platform Administrator Out-of-Band:**
   - First register or identify an existing active operator account (`ops@your-org.com`).
   - Run from a restricted operator shell with database access (never hardcode in migrations or `.env`):
     ```bash
     python scripts/bootstrap_platform_admin.py \
       --email ops@your-org.com \
       --action grant \
       --reason "Initial platform administrator provisioning"
     ```
   - To offboard/revoke immediately:
     ```bash
     python scripts/bootstrap_platform_admin.py \
       --email ops@your-org.com \
       --action revoke \
       --reason "Operator role offboarding"
     ```
3. **Verify Audit Logging & Monitoring Alerts:**
   - Monitor `audit_events` for `platform.permission_denied`, `ml.model_promote_denied`, `ml.model_promoted`, `platform.admin_granted`, `platform.admin_revoked`, `organization.direct_member_add_blocked`, `organization.ownership_transfer_denied`, and `organization.ownership_transferred`.
4. **Wire Email Delivery Before Enabling Production Invitations:**
   - Ensure `APP_ENV=production` (or `staging`) so raw invitation tokens are never returned to the inviting admin, and connect an asynchronous email dispatch worker to deliver acceptance links strictly to `invited_email`.
