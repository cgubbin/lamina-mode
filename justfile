set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

# -----------------------
# Version (read-only)
# -----------------------

version:
    cargo metadata --format-version 1 \
        | jq -r '.packages[] | select(.name=="confi") | .version'

# -----------------------
# Core workflow
# -----------------------

default:
    @just --list

preflight:
    git diff --quiet || (echo "Working tree not clean" && exit 1)
    git diff --cached --quiet || (echo "Staged changes exist" && exit 1)

    just flake-check
    cargo check
    cargo build --release
    cargo publish --dry-run

test:
    cargo test --all

# Crate-surface gates: a crate depending only on lamina-mode, and the build
# without the default materials feature.
downstream:
    cargo run --quiet --manifest-path tests/downstream/Cargo.toml
    cargo test --no-default-features --profile release-test

lint:
    cargo fmt --all -- --check
    cargo clippy --all-targets --all-features -- -D warnings

ci:
    just lint
    just test
    just downstream
    just docs
    just flake-check

# -----------------------
# Docs
# -----------------------

readme:
    cargo readme > README.md
    git diff --exit-code README.md

docs:
    cargo doc --no-deps

# -----------------------
# Coverage (llvm-cov)
# -----------------------

coverage:
    cargo llvm-cov \
        --workspace \
        --all-features \
        --doc \
        --no-report

coverage-ci:
    cargo llvm-cov \
        --workspace \
        --all-features \
        --doc \
        --lcov \
        --output-path lcov.info

# -----------------------
# Dev
# -----------------------

run *args:
    cargo run -- {{args}}

watch:
    cargo watch -x check -x test

check:
    cargo watch -x check 

bench:
    cargo bench

nix-build:
    nix build

flake-check:
    nix flake check

clean:
    cargo clean

# -----------------------
# Release
# -----------------------

release version:
    just preflight
    just test
    just docs
    just lint

    bash .scripts/release.sh {{version}}

# Publish Python only through its separate tag-triggered workflow.
release-python version:
    bash .scripts/release.sh {{version}} python
