# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/).

## [Unreleased]

### Added
- Gazebo Harmonic adapter (gz-sim 8 Python API, DART, no ROS in the loop) and CI job.
- Simulator-independent URDF dynamics (RNEA), validated against MuJoCo to 1e-9.
- Simulator-only stepping time in experiment summaries.

### Changed
- Model equivalence is tested per simulator against the URDF reference instead of pairwise.

## [0.1.0] - 2026-12-04

### Added
- Shared UR5 model from ur_description 3.6.1; MuJoCo and PyBullet adapters; joint-tracking validation; CI.

### Added
- Repository skeleton: common/, simulators/, tasks/ (six task stubs), experiments/, reports/, docs/, tests/.
- MIT license, `.gitignore`, `.gitattributes`.
