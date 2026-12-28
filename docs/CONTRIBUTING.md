# Contributing Guidelines

## Engineering Standards
1. **Type Safety**: All Python modules use strict type hints checked by `mypy`; all frontend code uses TypeScript strict mode (`npm run lint`).
2. **Formatting & Linting**: Run `ruff check backend ml scripts` before committing.
3. **Testing**: Every feature or bug fix requires automated tests (`pytest ml/tests backend/tests` and `cd frontend && npm test`). Never weaken assertions or delete failing tests.
4. **ML Reproducibility**: Any model or preprocessing change must be config-driven, seeded, logged to MLflow, and registered under a new immutable version tag.
5. **Security & Privacy**: Never log candidate PII, never trust client-supplied `organization_id` values, and treat all uploaded documents as untrusted input.
6. **Documentation**: Update `docs/DECISIONS.md` for architectural changes and `docs/IMPLEMENTATION_STATUS.md` when completing milestones.
