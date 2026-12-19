# Releasing

Maintainers only. A version tag publishes all seven crates to crates.io from GitHub Actions, using
crates.io Trusted Publishing. After publication the workflow creates a GitHub **draft** for review. No API token is stored in the repository.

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

## Prepare a release

Use Python 3.11 or later for the release checks. Update the root Cargo.toml version, all exact internal pins, Cargo.lock, README examples and the dated CHANGELOG entry. Keep the Unreleased heading. If the release date changes, update it before tagging.

Run the following from a clean checkout. Substitute the intended version for 0.3.0.

```sh
python3 scripts/release.py --tag v0.3.0
cargo fmt --all -- --check
cargo clippy --workspace --locked --all-targets --all-features -- -D warnings
cargo test --workspace --all-features --locked
cargo package --workspace --locked
cargo publish --workspace --locked --dry-run
```

The Python check validates dependency order, exact pins and the changelog. Its output is the GitHub release body. Review it, merge the release commit to main and confirm CI passed for that commit.

## Tag and publish

**Pushing a version tag starts publication.** Use the reviewed main commit. Check that the release environment requires reviewers before tagging 0.3.0.

```sh
git tag -a v0.3.0 -m "ConnectLLM 0.3.0"
git push origin v0.3.0
```

The workflow validates the tag and ancestry, reruns CI and requests approval for **Publish core and engine**. After those versions are available on crates.io it requests a second approval for **Publish remaining crates**. The release environment and Trusted Publishing settings apply to both jobs.

### First publication of the helper crates in 0.3.0

The new crates depend on the matching core and engine versions. Wait for the first job to succeed. **Before approving the second job**, a maintainer must publish both from a clean checkout of the exact tag using a short-lived crates.io token. Use the local Cargo credential provider and keep tokens out of the shell history and repository.

```sh
git checkout --detach v0.3.0
git status --short
cargo publish --locked -p connectllm-provider-kit
cargo publish --locked -p connectllm-conformance
```

Confirm ownership and version on both crate pages. Configure the trusted publisher above for each and revoke the temporary token. See the [crates.io Trusted Publishing instructions](https://crates.io/docs/trusted-publishing). This step applies only to first publication. Subsequent versions use Trusted Publishing for all seven crates.

### Finish and verify

Approve **Publish remaining crates**. It checks the two helper releases, then publishes the facade, gateway and CLI. An unexpected registry status stops publication. If a job stops partway, verify the existing versions and rerun the failed job from the same tag. Already published versions are skipped. Never move the tag to change a published package.

After all seven versions are available, review the GitHub draft, confirm the upgrade instructions and test the registry packages from outside the workspace.

```sh
cargo install --locked connectllm-cli --version 0.3.0
connectllm --version
connectllm provider init smoke
connectllm provider check smoke --test
```

Publish the reviewed draft on GitHub. Reruns preserve existing release notes.
