# Releases and support

This is a release policy for future software. No version has been published, and there will be no release before the [first-version spec](discovery/first-version-spec.md) is accepted.

## First release gate

From [PLAN.md](../PLAN.md): do not announce a release until the tool has:

- [ ] a documented input format,
- [ ] repeatable checks on real fixtures,
- [ ] clear pass/fail output,
- [ ] tests,
- [ ] installation instructions,
- [ ] a support statement.

The release schedule is set after discovery.

## Versioning

Use [Semantic Versioning](https://semver.org/spec/v2.0.0.html) for published packages and command-line releases. Before `1.0.0`, incompatible changes may occur in a new minor version and are called out in release notes. After `1.0.0`, incompatible public behaviour requires a major version unless a documented deprecation path applies. Use `-rc.N` prereleases to test a candidate.

A public contract includes command-line commands and JSON output, documented configuration, stored result schemas and supported backend versions. Define and test those contracts before the first release.

## Changelog

[CHANGELOG.md](../CHANGELOG.md) follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Every user-visible change adds a line under Unreleased in the same pull request. At release, Unreleased becomes the version heading with the date.

## Release steps

1. Freeze scope and review open bugs, dependencies, licences and security reports.
2. Run the documented test and build checks on supported platforms.
3. Update the changelog, compatibility notes, migration steps and support matrix.
4. Publish a release candidate when compatibility or data formats changed.
5. Tag the reviewed commit `vX.Y.Z`.
6. Publish to PyPI from the tag using trusted publishing from GitHub Actions, with no long-lived tokens. This workflow is added with the spec.
7. Verify installation and a representative end-to-end check from the published package.
8. Publish release notes with changes, contributors, known issues and supported versions.
9. Keep the release commit and artefacts immutable. Use a new patch version for corrections.

No automation or artefact is claimed until it is implemented and verified.

## Support and long-term maintenance

The latest stable release is the normal support target. Older lines receive fixes only when the release notes name a support end date and the maintainer has capacity. A long-term support label requires a written support window, supported platforms and a backport policy before release. No version is long-term support by default.

Security fixes are handled privately first, then disclosed with a fixed release or advisory where possible. A patch for an older supported line gets its own verification and tag. Unsupported lines may receive guidance to upgrade.

Before archiving, follow [GOVERNANCE.md](../GOVERNANCE.md#archiving).
