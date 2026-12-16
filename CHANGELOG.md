# Changelog

## [0.4.0](https://github.com/rbudhrani/quentangled/compare/quentangled-v0.3.1...quentangled-v0.4.0) (2026-12-16)


### Features

* Implemented readout errors per qubit. ([#24](https://github.com/rbudhrani/quentangled/issues/24)) ([44cadf1](https://github.com/rbudhrani/quentangled/commit/44cadf1b8fbbecb8118d4b4ed08f8f057290f7bb))

## [0.3.1](https://github.com/rbudhrani/quentangled/compare/quentangled-v0.3.0...quentangled-v0.3.1) (2026-12-11)


### Bug Fixes

* Added checks to ensure that all the memory needed to execute a circuit can be allocated before execution begins. ([#20](https://github.com/rbudhrani/quentangled/issues/20)) ([10f0060](https://github.com/rbudhrani/quentangled/commit/10f00608d05de343d5202c7b03136b5504bad0e4))
* Instead of adding the phase angle with its rotation error angle and then computing the unitary, the rotations are multiplied to avoid an overflow. ([#21](https://github.com/rbudhrani/quentangled/issues/21)) ([b63762a](https://github.com/rbudhrani/quentangled/commit/b63762adbf646aff1a9b87e707b5cb07a09af599))
* Reject unknown TOML fields instead of silently falling back to defaults. ([#18](https://github.com/rbudhrani/quentangled/issues/18)) ([c46ebab](https://github.com/rbudhrani/quentangled/commit/c46ebab53b75f3670a591200015273f1a555ba33))


### Performance Improvements

* Combined error matrix and ideal matrix to reduce vector passes by half. ([#22](https://github.com/rbudhrani/quentangled/issues/22)) ([ae8b156](https://github.com/rbudhrani/quentangled/commit/ae8b15613cc412c6387d7ec3da671736ebb4e50f))

## [0.3.0](https://github.com/rbudhrani/quentangled/compare/quentangled-v0.2.0...quentangled-v0.3.0) (2026-12-02)


### Features

* Added individual state preparation error per qubit ([#13](https://github.com/rbudhrani/quentangled/issues/13)) ([3b44d02](https://github.com/rbudhrani/quentangled/commit/3b44d02278e298bd146fd86a86553a3baa108b85))


### Bug Fixes

* Release pipeline uses Trusted Publishing to publish crate to crates.io ([#10](https://github.com/rbudhrani/quentangled/issues/10)) ([a34cb2e](https://github.com/rbudhrani/quentangled/commit/a34cb2e79062a384eb880fefebe79658915c98ba))

## [0.2.0](https://github.com/rbudhrani/quentangled/compare/quentangled-v0.1.0...quentangled-v0.2.0) (2026-12-02)


### Features

* Added option to provide state preparation errors to each qubit. The allowed error is the bit flip (X) and phase flip (Z) error ([#8](https://github.com/rbudhrani/quentangled/issues/8)) ([00bf711](https://github.com/rbudhrani/quentangled/commit/00bf7117877b19b14a873ddeacd2ff2ea567f2d7))
* Custom input states can be provided to the simulator, by passing the probability amplitudes of each qubit to `Simulator.execute`([#6](https://github.com/rbudhrani/quentangled/issues/6)) ([97859b2](https://github.com/rbudhrani/quentangled/commit/97859b2324d3b9f7f18cd4ceabe8500e1f5af5e9))

## [0.1.0](https://github.com/rbudhrani/quentangled/compare/quentangled-v0.0.1...quentangled-v0.1.0) (2026-11-08)


### Features

* initial release ([7c08073](https://github.com/rbudhrani/quentangled/commit/7c08073da306219c4d8d3827fd3d1f06135b264a))
