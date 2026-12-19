# Releasing

Maintainers only. A version tag publishes all seven crates to crates.io from GitHub Actions, using
crates.io Trusted Publishing. No API token is stored in the repository.

## One-time setup

### 1. The GitHub environment

Create an environment named `release` (Settings, Environments). Add required reviewers so a
publish waits for a person to approve it. Restrict it to tags matching `v*` if you want.

### 2. A trusted publisher on each crate

Each crate needs the setting below on crates.io (the crate's page, Settings, Trusted Publishing,
then Add). You must be an owner of the crate. The crate must already exist, so a crate's very
first release is published once by hand with a short-lived API token; afterwards revoke the
token and use the workflow.

Set it for all seven crates: `connectllm-core`, `connectllm-engine`, `connectllm`,
`connectllm-gateway`, `connectllm-provider-kit`, `connectllm-conformance` and `connectllm-cli`.

| Field | Value |
| --- | --- |
| Repository owner | `Epistates` |
| Repository name | `connectllm` |
| Workflow filename | `release.yml` |
| Environment | `release` |

The values must match exactly, including the case of the file name. Once they work, you can
also turn on "Require trusted publishing" for the crate, which refuses API tokens.

## Releasing a version

1. Bump `version` in the root `Cargo.toml` and every internal `=x.y.z` pin in
   `crates/*/Cargo.toml`, update `Cargo.lock`, and turn the CHANGELOG's `## [Unreleased]`
   heading into `## [x.y.z] - date`. Merge to `main`.
2. Tag the merge commit and push the tag:

   ```sh
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

3. The `Release` workflow runs. It refuses the tag unless it equals `v` plus the workspace
   version, all internal pins match it, the CHANGELOG has a section for it and the commit is on
   `main`. It then runs the same checks as `ci.yml`, waits for approval of the `release`
   environment, and publishes in dependency order: `connectllm-core`, `connectllm-engine`,
   `connectllm`, `connectllm-gateway`, `connectllm-provider-kit`, `connectllm-conformance`, `connectllm-cli`.

If a publish fails part-way, fix the cause and re-run the failed job. Crates already on
crates.io at that version are skipped.
