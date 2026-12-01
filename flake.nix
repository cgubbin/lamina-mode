{
  description = "lamina-mode: modes of planar multilayers, with its Python bindings";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

    fenix = {
      url = "github:nix-community/fenix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    crane = {
      url = "github:ipetkov/crane";
    };

    # Sibling crates that the workspace depends on by path (../lamina-core and
    # so on). They are pinned to the commits in release-dependencies.json, so
    # the Nix checks build against the same sources a release is verified
    # against. Update both files together.
    lamina-core = {
      url = "github:cgubbin/lamina-core/31d8f0fae5075d2ee08d789f5e93556fc0976e60";
      flake = false;
    };
    lamina-units = {
      url = "github:cgubbin/lamina-units/8caef3a00d36866cfb05d9aad452f5f7bd4fb91d";
      flake = false;
    };
    lamina-materials = {
      url = "github:cgubbin/lamina-materials/0169f8ff1ca4d9cd106c9e4e9a02170ca717bc68";
      flake = false;
    };
    argloc = {
      url = "github:cgubbin/argloc/2489039e49056b89163bf2f31d76e8ede6ce3278";
      flake = false;
    };
  };

  outputs = {
    self,
    nixpkgs,
    fenix,
    crane,
    lamina-core,
    lamina-units,
    lamina-materials,
    argloc,
  }: let
    lib = nixpkgs.lib;
    systems = ["x86_64-linux" "aarch64-linux"];
    forAllSystems = lib.genAttrs systems;

    # Per-system toolchain, crane and the assembled workspace source.
    setup = system: let
      pkgs = import nixpkgs {
        inherit system;
        overlays = [fenix.overlays.default];
      };
      rustToolchain = pkgs.fenix.fromToolchainFile {
        file = ./rust-toolchain.toml;
        sha256 = "MFHoWVcPZKjFrLnQnodCXbUsfZcofGfo9tV9fTTvklg=";
      };
      craneLib = (crane.mkLib pkgs).overrideToolchain rustToolchain;
      # lamina-mode beside its siblings, as in a checkout, so the relative
      # path dependencies resolve inside the sandbox. The whole tracked tree
      # is kept: docs are included by the crate and tests read fixtures.
      src = pkgs.runCommand "lamina-workspace" {} ''
        mkdir -p $out
        cp -r ${lib.cleanSource ./.} $out/lamina-mode
        cp -r ${lamina-core} $out/lamina-core
        cp -r ${lamina-units} $out/lamina-units
        cp -r ${lamina-materials} $out/lamina-materials
        cp -r ${argloc} $out/argloc
        chmod -R u+w $out
      '';
      commonArgs = {
        inherit src;
        pname = "lamina-mode";
        strictDeps = true;
        # pyo3's build script (lamina-py, a workspace member) needs Python.
        nativeBuildInputs = [pkgs.python3];
        cargoLock = ./Cargo.lock;
        cargoToml = ./Cargo.toml;
        # Build and check from the lamina-mode directory of the assembled tree.
        postUnpack = ''
          cd $sourceRoot/lamina-mode
          sourceRoot="."
        '';
      };
      cargoArtifacts = craneLib.buildDepsOnly commonArgs;
    in {
      inherit pkgs rustToolchain craneLib commonArgs cargoArtifacts;
    };
  in {
    devShells = forAllSystems (system: let
      inherit (setup system) pkgs rustToolchain;
    in {
      default = pkgs.mkShell {
        packages = with pkgs; [
          rustToolchain
          fenix.packages.${system}.rust-analyzer

          cargo-nextest
          cargo-edit
          cargo-llvm-cov
          cargo-readme
          cargo-release
          release-plz
          cargo-watch
          git-cliff
          cargo-deny
          cargo-semver-checks
          just

          # Python bindings (lamina-py): wheels via maturin, portable manylinux via zig
          maturin
          zig
          python3

          pkg-config
          openssl
          gcc
          gdb
          lldb
        ];

        shellHook = ''
          echo "Rust environment ready"
          echo
          echo "Common commands:"
          echo "  just run"
          echo "  just test"
          echo "  just nextest"
          echo "  just coverage"
          echo "  just lint"
          echo "  just fmt"
          echo "  nix build"
          echo "  nix flake check"
        '';
      };
    });

    packages = forAllSystems (system: let
      inherit (setup system) craneLib commonArgs cargoArtifacts;
    in {
      default = craneLib.buildPackage (commonArgs // {inherit cargoArtifacts;});
    });

    checks = forAllSystems (system: let
      inherit (setup system) craneLib commonArgs cargoArtifacts;
    in {
      rust-build = craneLib.buildPackage (commonArgs // {inherit cargoArtifacts;});

      rust-clippy = craneLib.cargoClippy (commonArgs
        // {
          inherit cargoArtifacts;
          cargoClippyExtraArgs = "--all-targets --all-features -- -D warnings";
        });

      rust-doc = craneLib.cargoDoc (commonArgs // {inherit cargoArtifacts;});

      rust-fmt = craneLib.cargoFmt commonArgs;

      rust-test = craneLib.cargoTest (commonArgs
        // {
          inherit cargoArtifacts;
          # The suite's own optimised profile (crane passes it as --profile).
          CARGO_PROFILE = "release-test";
          cargoTestExtraArgs = "--workspace";
        });
    });
  };
}
